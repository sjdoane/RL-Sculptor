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

test("does not keep asking for a run the server does not know", () => {
  const hook = open();
  FakeSocket.last.send({ type: "error", error: "run 'r1' not found" });
  FakeSocket.last.drop(4404);
  wait(60_000);
  expect(FakeSocket.all).toHaveLength(1);
  expect(hook.result.current.events).toHaveLength(1);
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
