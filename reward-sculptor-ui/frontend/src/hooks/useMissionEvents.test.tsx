import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { useMissionEvents } from "@/hooks/useMissionEvents";
import { FLUSH_MS } from "@/lib/eventFeed";
import { batch, FakeSocket } from "@/test/fakeSocket";

beforeEach(() => {
  vi.useFakeTimers();
  FakeSocket.install();
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

function open() {
  const client = new QueryClient();
  const invalidate = vi.spyOn(client, "invalidateQueries");
  const hook = renderHook(() => useMissionEvents("p", "m", true), {
    wrapper: ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    ),
  });
  FakeSocket.last.open();
  return { ...hook, invalidate };
}
const flush = () => act(() => { vi.advanceTimersByTime(FLUSH_MS); });

test("splits a batch into log lines and structured events", () => {
  const { result, unmount, invalidate } = open();
  expect(FakeSocket.last.url).toMatch(/\/missions\/m\/events\?batch=1&thin=1$/);

  const lines = Array.from({ length: 250 }, (_, i) => ({ type: "log_line", text: String(i) }));
  FakeSocket.last.send(
    { type: "connected", status: "running" },
    batch([{ type: "stage_started", stage_name: "a" }, { type: "stage_started", stage_name: "b" }, ...lines], 300, 48),
    { type: "iter_started", iter: 0 },
  );
  expect(invalidate).toHaveBeenCalledTimes(1);
  expect(result.current.structuredEvents).toEqual([]);
  flush();

  expect(result.current.structuredEvents.map((e) => e.type)).toEqual(["stage_started", "stage_started", "iter_started"]);
  expect(result.current.logLines).toHaveLength(200);
  expect(result.current.logLines[199].text).toBe("249");
  expect(result.current.omitted).toBe(48);

  FakeSocket.last.send({ type: "mission_completed" }, { type: "terminal" });
  expect(result.current.terminal).toBe(true);
  expect(result.current.structuredEvents).toHaveLength(4);

  unmount();
  expect(vi.getTimerCount()).toBe(0);
});

const CONNECTED = { type: "connected", status: "running" };
const HISTORY = [{ type: "stage_started", stage_name: "a" }, { type: "log_line", text: "x" }, { type: "iter_started", iter: 0 }];

test.each([
  ["a batch that cannot be used", [CONNECTED, batch([HISTORY[0]], 1, 5), { type: "batch", events: null }]],
  ["no batch, because the server failed", [CONNECTED]],
  ["no message at all", []],
])("opens the plain stream once after %s", (_, messages) => {
  const { result } = open();
  FakeSocket.last.send(...messages);
  FakeSocket.last.drop();
  expect(result.current.disconnected).toBe(false);
  expect(FakeSocket.all).toHaveLength(2);
  expect(FakeSocket.last.url).toMatch(/\/missions\/m\/events$/);

  FakeSocket.last.open();
  FakeSocket.last.send(CONNECTED, ...HISTORY);
  flush();
  expect(result.current.structuredEvents).toEqual([HISTORY[0], HISTORY[2]]);
  expect(result.current.logLines).toEqual([HISTORY[1]]);
  expect(result.current.omitted).toBe(0);
  expect(result.current.connected).toBe(true);

  FakeSocket.last.drop();
  expect(result.current.disconnected).toBe(true);
  expect(FakeSocket.all).toHaveLength(2);
});

test("a server that knows no batches is shown once, and a cut says so", () => {
  const { result } = open();
  FakeSocket.last.send(CONNECTED, ...HISTORY);
  FakeSocket.last.drop();
  expect(result.current.structuredEvents).toHaveLength(2);
  expect(result.current.disconnected).toBe(true);
  expect(FakeSocket.all).toHaveLength(1);
});
