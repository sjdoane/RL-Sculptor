/// <reference types="vite/client" />
/** Opening a run, the server leaves out older training updates
 *  (backend/services/event_stream.py). These tests hold every panel to that:
 *  each has to render the same from what is sent as from the full history.
 *
 *  When one fails for a panel that needs more: keep the updates it reads in
 *  `select_replay` and in `updatesInUse`, and take them out of `left_out` in
 *  eventThinning.json; or read them over REST. Only the event logs are exempt,
 *  since they say how many updates they do not show. Not compared: a canvas,
 *  and what only a click on something other than the first card or stage shows.
 */
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render } from "@testing-library/react";
import type { ReactElement } from "react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { MissionDetailDialog } from "@/components/MissionDetailDialog";
import { RobotViewer } from "@/components/RobotViewer";
import RunsTab from "@/components/RunsTab";
import type { MissionSummary, ProjectDetail } from "@/lib/types";
import { history, thinned } from "@/test/eventHistory";
import { batch, FakeSocket } from "@/test/fakeSocket";

const mission = {
  mission_slug: "m", project_slug: "p", goal: "walk", n_stages: 1, current_stage_idx: 0,
  decomposition_model: "", created_at: "2026-01-01T00:00:00Z", lifecycle: "training",
  active_job_id: "j", active_job_kind: "mission_execute", schema_version: 1, decomposition_rationale: "",
  stages: [{
    name: "walk", goal_text: "walk", success_criterion: "", max_iterations: 5, parent_stage: null,
    reward_seed_prompt: "", kg_seed_papers: [], status: "training", iterations_used: 0,
    redecomposition_attempts: 0, effective_max_iterations: null, display_label: "1",
  }],
};
const run = {
  run_id: "r", project_slug: "p", status: "running", behavior_goal: "walk", iterations_requested: 3,
  iterations_completed: 0, current_iter_index: null, primary_metric_history: [], started_at: "2026-01-01T00:00:00Z",
  ended_at: null, error: null, kind: "sculpt_run", mode: "auto", params: {}, iterations: [], stdout_tail: [],
  total_event_count: history.length,
};
const stageRun = { ...run, kind: "mission_stage_run", mission_slug: "m", stage_name: "walk", stage_index: 0 };

let replies: Record<string, unknown>;

beforeEach(() => {
  vi.useFakeTimers({ now: Date.UTC(2026, 0, 1, 1) });
  FakeSocket.install();
  vi.stubGlobal("fetch", async (url: string) => {
    const found = replies[url.replace(/^\/api\/projects\/p/, "")];
    return Response.json(found ?? { title: "not found" }, { status: found ? 200 : 404 });
  });
  // Charts measure their box, and draw nothing in one of no size.
  vi.stubGlobal("ResizeObserver", class {
    constructor(private readonly report: (entries: object[]) => void) {}
    observe() { this.report([{ contentRect: { width: 800, height: 400 } }]); }
    unobserve() {}
    disconnect() {}
  });
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 0, 800, 400));
  vi.spyOn(HTMLMediaElement.prototype, "load").mockReturnValue();
  vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue();
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

const project = {} as ProjectDetail;
const training = <RunsTab slug="p" project={project} />;

/** Every use of the two event hooks, and how to put it on the screen. */
const CONSUMERS: { file: string; name: string; ui: ReactElement; run?: object; shows: string }[] = [
  { file: "components/RunsTab.tsx", name: "Training tab", ui: training, shows: "Exploration noise is still climbing" },
  { file: "components/RunsTab.tsx", name: "Training tab, run ended", ui: training, run: { status: "completed" }, shows: "0.52" },
  { file: "components/RobotViewer.tsx", name: "stage video", ui: <RobotViewer slug="p" />, run: stageRun, shows: "iter 0" },
  {
    file: "components/MissionDetailDialog.tsx", name: "mission dialog", shows: "iter 2",
    ui: <MissionDetailDialog slug="p" missionSlug="m" summary={mission as unknown as MissionSummary} open onOpenChange={() => {}} />,
  },
];

const settle = () => act(async () => { await vi.advanceTimersByTimeAsync(500); });

/** The page once `messages` have arrived, without its event logs. */
async function page({ ui, run: fields }: { ui: ReactElement; run?: object }, messages: object[]): Promise<string> {
  const shown = { ...run, ...fields };
  replies = { "/runs": [shown], "/runs/r": shown, "/missions": [mission], "/missions/m": mission, "/policies": [] };
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  FakeSocket.all = [];
  render(
    <QueryClientProvider client={client}><MemoryRouter>{ui}</MemoryRouter></QueryClientProvider>,
  );
  await settle();
  const sockets = FakeSocket.all.filter(({ url }) => url.includes("/events?"));
  expect(sockets).toHaveLength(1);
  sockets[0].open();
  sockets[0].send({ type: "connected", status: "running" }, ...messages);
  await settle();
  // Opens an iteration's card, or a stage's panel.
  const item = document.querySelector(".rs-itercard, [aria-expanded]");
  if (item) fireEvent.click(item);
  await settle();
  const body = document.body.cloneNode(true) as HTMLElement;
  body.querySelectorAll(".rs-log-bar, .rs-log, [role=note]").forEach((el) => el.remove());
  cleanup();
  return body.innerHTML;
}

test.each(CONSUMERS)("$name shows the same without the updates that are left out", async (consumer) => {
  const full = await page(consumer, history);
  const sent = await page(consumer, [batch(thinned, history.length, history.length - thinned.length)]);

  expect(full).toContain(consumer.shows);
  expect(sent).toBe(full);
}, 30_000);

test("no other file reads the event stream", () => {
  const sources = import.meta.glob<string>("/src/**/*.{ts,tsx}", { query: "?raw", import: "default", eager: true });
  const readers = Object.entries(sources)
    .filter(([path, code]) => !/\.test\.|\/test\//.test(path) && /\b(use(Run|Mission)Events\(|IN_BATCHES\b)/.test(code))
    .map(([path]) => path.replace("/src/", ""));
  // A new one belongs in CONSUMERS.
  const known = ["hooks/useMissionEvents.ts", "hooks/useRunEvents.ts", "lib/eventFeed.ts", ...CONSUMERS.map(({ file }) => file)];
  expect(new Set(readers)).toEqual(new Set(known));
});
