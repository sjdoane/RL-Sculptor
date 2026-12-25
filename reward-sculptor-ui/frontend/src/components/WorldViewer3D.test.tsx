import { act, render } from "@testing-library/react";
import type { PerspectiveCamera } from "three";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import WorldViewer3D from "@/components/WorldViewer3D";
import type { WorldScene } from "@/lib/types";

/** Camera azimuth and height angle of every frame drawn so far. */
const drawn = vi.hoisted(() => [] as { azimuth: number; tilt: number }[]);

vi.mock("three", async (importOriginal) => ({
  ...(await importOriginal<typeof import("three")>()),
  WebGLRenderer: class {
    domElement = document.createElement("canvas");
    setPixelRatio() {}
    setSize() {}
    dispose() {}
    forceContextLoss() {}
    render(_world: unknown, camera: PerspectiveCamera) {
      camera.updateMatrixWorld(); // as the real renderer does
      const back = camera.matrixWorld.elements.slice(8, 11);
      drawn.push({
        azimuth: Math.atan2(back[1], back[0]), tilt: Math.asin(back[2]),
      });
    }
  },
}));

const SCENE = {
  geoms: [{
    type: "box", group: 0, entity_id: "box", size: [1, 1, 0.5],
    pos: [0, 0, 0.5], quat: [1, 0, 0, 0], rgba: [1, 1, 1, 1],
  }],
  sites: [], entities: [], meshes: {}, hfields: {},
} as unknown as WorldScene;

const HEIGHT = 420; // a drag of this many pixels turns the view once
let frames: Map<number, () => void>;
let resized: () => void;

/** Run at most `limit` animation frames; returns how many were drawn. */
function runFrames(limit = 1000): number {
  const before = drawn.length;
  for (let i = 0; i < limit && frames.size > 0; i++) {
    const due = [...frames.values()];
    frames.clear();
    due.forEach((callback) => callback());
  }
  return drawn.length - before;
}

function pointer(type: string, clientX: number, clientY: number) {
  // jsdom has no PointerEvent.
  canvas().dispatchEvent(Object.assign(
    new MouseEvent(type, { bubbles: true, button: 0, clientX, clientY }),
    { pointerId: 1, pointerType: "mouse" }));
}

const canvas = () => document.querySelector("canvas")!;
const view = (selectedEntity: string | null, scene = SCENE) => (
  <WorldViewer3D scene={scene} selectedEntity={selectedEntity}
    onSelectEntity={() => {}} height={HEIGHT} />
);

beforeEach(() => {
  drawn.length = 0;
  frames = new Map();
  let id = 0;
  vi.stubGlobal("requestAnimationFrame", (callback: () => void) => {
    frames.set(++id, callback);
    return id;
  });
  vi.stubGlobal("cancelAnimationFrame", (key: number) => frames.delete(key));
  vi.stubGlobal("ResizeObserver", class {
    constructor(callback: () => void) { resized = callback; }
    observe() {}
    disconnect() {}
  });
  vi.spyOn(HTMLElement.prototype, "clientHeight", "get")
    .mockReturnValue(HEIGHT);
  Object.assign(HTMLElement.prototype, {
    setPointerCapture: () => {}, releasePointerCapture: () => {},
  });
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

it("stops drawing once nothing changes", () => {
  render(view(null));
  expect(drawn.length).toBeGreaterThan(0); // at once, not a frame later
  expect(runFrames()).toBeLessThan(5);
  expect(frames.size).toBe(0);
});

it("draws again for everything that changes the picture", () => {
  const { rerender } = render(view(null));
  runFrames();

  rerender(view("box"));
  expect(runFrames()).toBe(1);
  rerender(view(null));
  expect(runFrames()).toBe(1);
  act(() => resized());
  expect(runFrames()).toBe(1);
  document.dispatchEvent(new Event("visibilitychange"));
  expect(runFrames()).toBe(1);
  canvas().dispatchEvent(new Event("webglcontextrestored"));
  expect(runFrames()).toBe(1);
  canvas().dispatchEvent(new WheelEvent("wheel", { deltaY: -100 }));
  expect(runFrames()).toBeGreaterThan(0);

  rerender(view(null, { ...SCENE }));
  expect(runFrames()).toBeGreaterThan(0);
  expect(frames.size).toBe(0);
});

it("draws the whole drag and the glide after it, then stops", () => {
  render(view(null));
  runFrames();
  const start = drawn.at(-1)!.azimuth;

  pointer("pointerdown", 100, 100);
  pointer("pointermove", 110, 100);
  expect(runFrames(300)).toBe(300); // still held: keeps drawing
  pointer("pointermove", 142, 100);
  pointer("pointerup", 142, 100);
  expect(runFrames()).toBeGreaterThan(30);
  expect(frames.size).toBe(0);
  expect(start - drawn.at(-1)!.azimuth)
    .toBeCloseTo((42 / HEIGHT) * 2 * Math.PI, 6);
});

it("does not carry a drag that ran into the top over to the next one", () => {
  render(view(null));
  runFrames();
  pointer("pointerdown", 100, 0);
  pointer("pointermove", 100, 400);
  pointer("pointerup", 100, 400);
  runFrames();
  expect(drawn.at(-1)!.tilt).toBeCloseTo(Math.PI / 2, 3); // straight down

  pointer("pointerdown", 100, 100);
  pointer("pointermove", 100, 58);
  pointer("pointerup", 100, 58);
  runFrames();
  expect(Math.PI / 2 - drawn.at(-1)!.tilt)
    .toBeCloseTo((42 / HEIGHT) * 2 * Math.PI, 3);
});

it("asks for no frame after it is gone", () => {
  const { unmount } = render(view(null));
  unmount();
  document.dispatchEvent(new Event("visibilitychange"));
  expect(frames.size).toBe(0);
});
