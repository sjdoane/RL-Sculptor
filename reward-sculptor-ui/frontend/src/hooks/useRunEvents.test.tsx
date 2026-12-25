import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { useRunEvents } from "@/hooks/useRunEvents";
import { FLUSH_MS } from "@/lib/eventFeed";
import { batch, FakeSocket } from "@/test/fakeSocket";

let client: QueryClient;
let renders: number;

beforeEach(() => {
  vi.useFakeTimers();
  FakeSocket.install();
  client = new QueryClient();
  renders = 0;
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

function open(run = "r1") {
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  );
  const hook = renderHook(({ id }) => {
    renders++;
    return useRunEvents("p", id);
  }, { wrapper, initialProps: { id: run } });
  FakeSocket.last.open();
  return hook;
}

const line = (seq: number) => ({ type: "log_line", seq, ts: "", text: `line ${seq}` });
const wait = (ms: number) => act(() => { vi.advanceTimersByTime(ms); });
const seqs = (hook: ReturnType<typeof open>) => hook.result.current.events.map((e) => e.seq);

test("asks for batches and renders a burst of messages once", () => {
  const hook = open();
  expect(FakeSocket.last.url).toMatch(/\/runs\/r1\/events\?batch=1&thin=1&since=0$/);
  const before = renders;

  for (let seq = 1; seq <= 50; seq++) FakeSocket.last.send(line(seq));
  expect(hook.result.current.events).toEqual([]);
  wait(FLUSH_MS);

  expect(seqs(hook)).toEqual(Array.from({ length: 50 }, (_, i) => i + 1));
  expect(renders - before).toBe(1);
});

test("resumes after a cut, from the last event the server covered", () => {
  const hook = open();
  FakeSocket.last.send(batch([line(1), line(4)], 9, 7));
  FakeSocket.last.drop();
  // What had arrived is shown at once, not lost with the connection.
  expect(seqs(hook)).toEqual([1, 4]);
  expect(hook.result.current.connected).toBe(false);

  wait(250);
  FakeSocket.last.open();
  expect(FakeSocket.all).toHaveLength(2);
  expect(FakeSocket.last.url).toMatch(/since=9$/);

  FakeSocket.last.send(batch([line(9), line(10)], 12, 2));
  wait(FLUSH_MS);
  expect(seqs(hook)).toEqual([1, 4, 10]);
  expect(hook.result.current.omitted).toBe(9);
});

test("starts over when the server says its numbering is new", () => {
  const hook = open();
  FakeSocket.last.send(batch([line(1), line(2)], 2, 5));
  FakeSocket.last.drop();
  wait(250);
  FakeSocket.last.open();
  FakeSocket.last.send({ type: "connected", reset: true });
  // The old list stays until the new one is there.
  expect(seqs(hook)).toEqual([1, 2]);

  FakeSocket.last.send(batch([line(1)], 1));
  wait(FLUSH_MS);
  expect(hook.result.current.events.map((e) => e.type)).toEqual(["connected", "log_line"]);
  expect(hook.result.current.omitted).toBe(0);
});

test("a finished run is shown at once and its queries are refreshed", () => {
  const invalidate = vi.spyOn(client, "invalidateQueries");
  const hook = open();
  FakeSocket.last.send(batch([line(1), { type: "run_completed", seq: 2, ts: "" }], 2));
  expect(seqs(hook)).toEqual([1, 2]);
  expect(invalidate).toHaveBeenCalledTimes(2);

  FakeSocket.last.send({ type: "terminal", status: "completed" });
  expect(hook.result.current.terminal).toBe(true);
  FakeSocket.last.drop(1000);
  wait(60_000);
  expect(FakeSocket.all).toHaveLength(1);
});

const notFound = () => {
  FakeSocket.last.open();
  FakeSocket.last.send({ type: "error", error: "run 'r1' not found" });
  FakeSocket.last.drop(4404);
};

test("does not keep asking for a run the server does not know", () => {
  const hook = open();
  for (let i = 1; i <= 5; i++) {
    expect(FakeSocket.all).toHaveLength(i);
    notFound();
    wait(8000);
  }
  wait(60_000);
  expect(FakeSocket.all).toHaveLength(5);
  // The log says it once, not once per try.
  expect(hook.result.current.events).toHaveLength(1);
});

test("a run that is not found for a moment is picked up again", () => {
  // The server says so too when it reads the project while saving it.
  const hook = open();
  FakeSocket.last.send(batch([line(1)], 1));
  FakeSocket.last.drop();
  for (let round = 0; round < 3; round++) {
    for (let i = 0; i < 4; i++) {
      wait(8000);
      notFound();
    }
    wait(8000);
    expect(FakeSocket.all).toHaveLength(1 + 5 * (round + 1));
    // Still in batches: this server can send them.
    expect(FakeSocket.last.url).toMatch(batchedUrl(round + 1));
    FakeSocket.last.open();
    FakeSocket.last.send({ type: "connected", status: "running" }, batch([line(round + 2)], round + 2));
    FakeSocket.last.drop();
  }
  expect(seqs(hook).filter((seq) => seq !== undefined)).toEqual([1, 2, 3, 4]);
});

test("an unreadable message is skipped", () => {
  const hook = open();
  act(() => FakeSocket.last.onmessage?.({ data: '{"type":"learning_vitals","seq":1,"mean_reward":NaN}' }));
  FakeSocket.last.send(line(2));
  wait(FLUSH_MS);
  expect(seqs(hook)).toEqual([2]);
});

test("leaving a run clears its timers and ignores its late messages", () => {
  const hook = open();
  const old = FakeSocket.last;
  old.send(line(1));
  hook.rerender({ id: "r2" });
  old.send(line(2));
  old.drop();
  wait(60_000);
  expect(hook.result.current.events).toEqual([]);
  expect(FakeSocket.all).toHaveLength(2);

  FakeSocket.last.send(line(1));
  hook.unmount();
  expect(vi.getTimerCount()).toBe(0);
  expect(FakeSocket.last.closed).toBe(true);
});

const plainUrl = (since: number) => new RegExp(`/runs/r1/events\\?since=${since}$`);
const batchedUrl = (since: number) => new RegExp(`/events\\?batch=1&thin=1&since=${since}$`);

test.each([
  ["events is not a list", JSON.stringify({ ...batch([], 9), events: {} })],
  ["an event has no type", JSON.stringify(batch([line(3), { seq: 4 }], 9))],
  ["no seq", JSON.stringify({ type: "batch", events: [line(3)], omitted: 0 })],
  ["a seq that is no number", JSON.stringify({ ...batch([line(3)], 9), seq: "9" })],
  ["no count of what is missing", JSON.stringify({ type: "batch", events: [line(3)], seq: 9 })],
  ["it is cut short", '{"type":"batch","seq":9,"events":[{"type":"log_line"'],
])("asks for the plain history when a batch cannot be used: %s", (_, data) => {
  const hook = open();
  FakeSocket.last.send(batch([line(1)], 2, 1));
  wait(FLUSH_MS);
  act(() => FakeSocket.last.onmessage?.({ data }));
  expect(FakeSocket.last.closed).toBe(true);
  FakeSocket.last.drop(1005);
  // The list stays until the new one is there.
  expect(seqs(hook)).toEqual([1]);

  wait(250);
  expect(FakeSocket.last.url).toMatch(plainUrl(0));
  FakeSocket.last.open();
  FakeSocket.last.send(line(1), line(2), line(3));
  wait(FLUSH_MS);
  expect(seqs(hook)).toEqual([1, 2, 3]);
  expect(hook.result.current.omitted).toBe(0);

  // Such a server is not asked for batches again.
  FakeSocket.last.drop();
  wait(250);
  expect(FakeSocket.last.url).toMatch(plainUrl(3));
});

test("asks for the plain history when the server refuses batches", () => {
  const hook = open();
  FakeSocket.last.send({ type: "connected", status: "running" });
  FakeSocket.last.drop(1011);
  wait(250);
  expect(FakeSocket.last.url).toMatch(plainUrl(0));
  FakeSocket.last.open();
  FakeSocket.last.send(line(1), line(2));
  wait(FLUSH_MS);
  expect(seqs(hook).filter((seq) => seq !== undefined)).toEqual([1, 2]);
});

test("while the server is away, tries both formats in turn and loses no event", () => {
  const hook = open();
  FakeSocket.last.send(batch([line(1)], 1));
  FakeSocket.last.drop();
  for (const url of [batchedUrl(1), plainUrl(1), batchedUrl(1), plainUrl(1)]) {
    wait(8000);
    expect(FakeSocket.last.url).toMatch(url);
    if (FakeSocket.all.length < 5) FakeSocket.last.drop();
  }
  FakeSocket.last.open();
  FakeSocket.last.send(line(2));
  FakeSocket.last.drop();
  wait(8000);
  expect(FakeSocket.last.url).toMatch(batchedUrl(2));
  FakeSocket.last.open();
  FakeSocket.last.send(batch([line(3)], 3));
  wait(FLUSH_MS);
  expect(seqs(hook)).toEqual([1, 2, 3]);
});

test("works with a server that knows none of the parameters", () => {
  const hook = open();
  const all = [{ type: "learning_vitals", seq: 1, ts: "" }, line(2), line(3)];
  FakeSocket.last.send({ type: "connected", status: "running" }, ...all.slice(0, 2));
  FakeSocket.last.drop();
  wait(250);
  FakeSocket.last.open();
  // It replays from the start each time.
  FakeSocket.last.send(...all);
  wait(FLUSH_MS);
  expect(seqs(hook).filter((seq) => seq !== undefined)).toEqual([1, 2, 3]);
  expect(hook.result.current.omitted).toBe(0);
});
