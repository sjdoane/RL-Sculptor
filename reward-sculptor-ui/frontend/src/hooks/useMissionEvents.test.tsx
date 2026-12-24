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

test("splits a batch into log lines and structured events", () => {
  const client = new QueryClient();
  const invalidate = vi.spyOn(client, "invalidateQueries");
  const { result, unmount } = renderHook(() => useMissionEvents("p", "m", true), {
    wrapper: ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    ),
  });
  expect(FakeSocket.last.url).toMatch(/\/missions\/m\/events\?batch=1&thin=1$/);

  const lines = Array.from({ length: 250 }, (_, i) => ({ type: "log_line", text: String(i) }));
  FakeSocket.last.send(
    { type: "connected", status: "running" },
    batch([{ type: "stage_started", stage_name: "a" }, { type: "stage_started", stage_name: "b" }, ...lines], 300, 48),
    { type: "iter_started", iter: 0 },
  );
  expect(invalidate).toHaveBeenCalledTimes(1);
  expect(result.current.structuredEvents).toEqual([]);
  act(() => { vi.advanceTimersByTime(FLUSH_MS); });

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
