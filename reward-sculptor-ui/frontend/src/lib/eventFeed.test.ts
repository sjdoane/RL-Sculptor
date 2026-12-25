import { expect, test } from "vitest";

import { appendEvents, type EventFeed } from "@/lib/eventFeed";
import { history, isLeftOut, THINNED_TYPES } from "@/test/eventHistory";

type Ev = { type: string; [key: string]: unknown };
const EMPTY: EventFeed<Ev> = { events: [], omitted: 0 };
const vitals = (n: number): Ev => ({ type: "learning_vitals", rl_iter: n, action_std: 1, mean_reward: n });

test("over the cap, rare events and the updates in use outlast the bulk", () => {
  const events: Ev[] = [{ type: "run_started" }, { type: "metric_generated" }];
  for (let iter = 0; iter < 4; iter++) {
    events.push({ type: "iter_started", iter });
    for (let n = 0; n < 200; n++) events.push(vitals(iter * 200 + n), { type: "log_line" });
    events.push({ type: "iter_progress", iter, pct: 50 }, { type: "iter_progress", iter, pct: 100 });
  }

  const feed = appendEvents(EMPTY, events, 10, 300);

  expect(feed.events).toHaveLength(300);
  const kept = (type: string) => feed.events.filter((e) => e.type === type);
  expect(kept("run_started")).toHaveLength(1);
  expect(kept("metric_generated")).toHaveLength(1);
  expect(kept("iter_started").map((e) => e.iter)).toEqual([0, 1, 2, 3]);
  for (const iter of [0, 1, 2, 3]) {
    expect(kept("iter_progress")).toContainEqual({ type: "iter_progress", iter, pct: 100 });
  }
  // First update (the noise at the start), then the newest ones in order.
  expect(kept("learning_vitals")[0].rl_iter).toBe(0);
  expect(kept("learning_vitals").slice(-120).map((e) => e.rl_iter)).toEqual(Array.from({ length: 120 }, (_, i) => 680 + i));
  const updates = kept("learning_vitals").length + kept("iter_progress").length;
  expect(feed.omitted).toBe(10 + 808 - updates);
});

test("under the cap nothing is dropped", () => {
  const feed = appendEvents({ events: [vitals(0)], omitted: 3 }, [vitals(1)], 2, 2);
  expect(feed).toEqual({ events: [vitals(0), vitals(1)], omitted: 5 });
});

test("with only rare events left, the oldest go", () => {
  const events = Array.from({ length: 5 }, (_, iter) => ({ type: "iter_started", iter }));
  expect(appendEvents(EMPTY, events, 0, 3)).toEqual({ events: events.slice(2), omitted: 0 });
});

test("the memory cap leaves out the same training updates as the server", () => {
  const rest = history.filter((ev) => ev.type !== "log_line" && !isLeftOut(ev));
  // One less than the rule keeps would cut into the rest.
  const feed = appendEvents(EMPTY, history, 0, rest.length);
  expect(feed.events).toEqual(rest);
  const gone = new Set(history.filter(isLeftOut).map((ev) => ev.type));
  expect([...gone].sort()).toEqual(THINNED_TYPES);
});
