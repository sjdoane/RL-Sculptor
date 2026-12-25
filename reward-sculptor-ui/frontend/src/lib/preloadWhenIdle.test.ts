import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { preloadWhenIdle } from "@/lib/preloadWhenIdle";

const idle = () => false;

beforeEach(() => {
  vi.useFakeTimers();
  // jsdom has no requestIdleCallback either, so this is Safari's path.
  expect(window.requestIdleCallback).toBeUndefined();
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

test("waits until the page has stopped loading", async () => {
  const part = vi.fn(async () => undefined);
  let busy = true;
  preloadWhenIdle([part], () => busy);
  await vi.advanceTimersByTimeAsync(10_000);
  expect(part).not.toHaveBeenCalled();

  // A short gap between two requests does not count.
  busy = false;
  await vi.advanceTimersByTimeAsync(300);
  busy = true;
  await vi.advanceTimersByTimeAsync(10_000);
  expect(part).not.toHaveBeenCalled();

  busy = false;
  await vi.advanceTimersByTimeAsync(1_000);
  expect(part).toHaveBeenCalledTimes(1);
});

test("loads one part at a time, including parts that a part brings", async () => {
  let finishFirst = () => {};
  const last = vi.fn(async () => undefined);
  const parts = [
    vi.fn(() => new Promise<void>((resolve) => { finishFirst = resolve; })),
    vi.fn(async () => { parts.push(last); }),
  ];
  const [first, second] = parts;
  preloadWhenIdle(parts, idle);
  await vi.advanceTimersByTimeAsync(10_000);
  expect(first).toHaveBeenCalledTimes(1);
  expect(second).not.toHaveBeenCalled();

  finishFirst();
  await vi.advanceTimersByTimeAsync(1_000);
  expect(second).toHaveBeenCalledTimes(1);
  expect(last).toHaveBeenCalledTimes(1);
});

test("a failure is silent and stops the queue", async () => {
  // Vitest fails the run on an unhandled rejection.
  const failing = vi.fn(() => Promise.reject(new TypeError("Failed to fetch")));
  const next = vi.fn(async () => undefined);
  const log = vi.spyOn(console, "error");
  preloadWhenIdle([failing, next], idle);
  await vi.advanceTimersByTimeAsync(60_000);
  expect(failing).toHaveBeenCalledTimes(1);
  expect(next).not.toHaveBeenCalled();
  expect(log).not.toHaveBeenCalled();
});

test("loads nothing when the browser asks to save data", async () => {
  vi.stubGlobal("navigator", { connection: { saveData: true } });
  const part = vi.fn(async () => undefined);
  preloadWhenIdle([part], idle);
  await vi.advanceTimersByTimeAsync(60_000);
  expect(part).not.toHaveBeenCalled();
});

test("uses the browser's idle signal when there is one", async () => {
  const waiting: Array<() => void> = [];
  vi.stubGlobal("requestIdleCallback", (run: () => void) => waiting.push(run));
  const part = vi.fn(async () => undefined);
  preloadWhenIdle([part], idle);
  await vi.advanceTimersByTimeAsync(60_000);
  expect(part).not.toHaveBeenCalled();
  for (let turn = 0; turn < 3; turn += 1) {
    waiting.shift()?.();
    await vi.advanceTimersByTimeAsync(1_000);
  }
  expect(part).toHaveBeenCalledTimes(1);
});
