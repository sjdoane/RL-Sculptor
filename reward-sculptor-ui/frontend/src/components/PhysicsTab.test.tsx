import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { PhysicsTab } from "@/components/PhysicsTab";
import type { ProjectDetail } from "@/lib/types";

vi.mock("@/components/MonacoLazy", () => ({ MonacoLazy: () => null, MonacoDiffLazy: () => null }));

const PHYSICS = {
  xml_source: "<mujoco/>", mjcf_source_kind: "library", mjcf_path: null, materialized: false,
  summary: {
    timestep: 0.002, gravity: [0, 0, -9.81], integrator: "euler", solver: "newton", joint_defaults: {},
    joints: [{ name: "left_knee", damping: 1, armature: 0, frictionloss: 0, stiffness: 0, range: null }],
    actuators: [], geoms: [], parse_error: null,
  },
};
const TIMING = {
  physics_dt: 0.005, physics_hz: 200, decimation: 4, control_dt: 0.02, control_hz: 50,
  task_id: "Some-Task", mjcf_timestep: 0.002, mjcf_overridden: true, findings: [],
};

let answerTiming: (r: Response) => void;
let failTiming: (e: Error) => void;

beforeEach(() => {
  const timing = new Promise<Response>((resolve, reject) => { answerTiming = resolve; failTiming = reject; });
  vi.stubGlobal("fetch", vi.fn((url: string) =>
    url.endsWith("/physics/timing?mjcf_timestep=0.002") ? timing : Promise.resolve(Response.json(PHYSICS))));
  render(
    <QueryClientProvider client={new QueryClient()}>
      <PhysicsTab slug="p" project={{} as ProjectDetail} />
    </QueryClientProvider>,
  );
});
afterEach(() => vi.unstubAllGlobals());

test("shows the robot while mjlab is still being asked for the rates", async () => {
  expect((await screen.findAllByText("left_knee")).length).toBeGreaterThan(0);
  // The MJCF's own timestep must not pass for the one training uses.
  expect(screen.getByText("(checking what the task sets)")).toBeInTheDocument();
  expect(screen.getByText(/Reading the task's rates/)).toBeInTheDocument();
  expect(screen.queryByText(/^Unknown/)).toBeNull();

  answerTiming(Response.json({ timing: TIMING }));
  expect(await screen.findByText("200 Hz")).toBeInTheDocument();
  expect(screen.getByText("(overridden — see Timing)")).toBeInTheDocument();
});

test("a lost request is reported, not shown as unknown", async () => {
  await screen.findAllByText("left_knee");
  failTiming(new Error("connection lost"));
  expect(await screen.findByText(/Could not load the task's rates: connection lost/)).toBeInTheDocument();
  expect(screen.queryByText(/^Unknown/)).toBeNull();
});

test("says unknown when the task has no rates", async () => {
  await screen.findAllByText("left_knee");
  answerTiming(Response.json({ timing: null }));
  await waitFor(() => expect(screen.getByText(/^Unknown/)).toBeInTheDocument());
  expect(screen.queryByText("(checking what the task sets)")).toBeNull();
});
