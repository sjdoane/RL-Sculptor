import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";

import RunsTab from "@/components/RunsTab";
import type { ProjectDetail } from "@/lib/types";

afterEach(() => vi.unstubAllGlobals());

test("a failed plan says so, and planning again under its name shows the new plan", async () => {
  let planning = false;
  const mission = () => ({
    mission_slug: "hop",
    project_slug: "p",
    goal: planning ? "(decomposing)" : "(planning did not finish)",
    n_stages: 0,
    current_stage_idx: 0,
    created_at: new Date().toISOString(),
    lifecycle: planning ? "running" : "errored",
    active_job_id: planning ? "job_2" : null,
    active_job_kind: planning ? "mission_decompose" : null,
    stages: [],
  });
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    if (init?.method === "POST") planning = true;
    const body =
      init?.method === "POST" ? { job_id: "job_2", params: { mission_slug: "hop" } }
      : url.endsWith("/missions") ? [mission()]
      : url.endsWith("/missions/hop") ? mission()
      : [];
    return Response.json(body);
  }));
  const sockets: string[] = [];
  vi.stubGlobal("WebSocket", class {
    constructor(url: string) { sockets.push(url); }
    close() {}
  });

  const user = userEvent.setup();
  render(
    // The app's own cache time: a reused name must not wait for it.
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { staleTime: 30_000 } } })}>
      <MemoryRouter>
        <RunsTab slug="p" project={{ slug: "p" } as ProjectDetail} />
      </MemoryRouter>
    </QueryClientProvider>,
  );

  expect(await screen.findByText("No plan")).toBeInTheDocument();
  expect(screen.queryByText("Planning…")).not.toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: /Open mission curriculum/i }));
  expect(await screen.findByText("Planning did not finish")).toBeInTheDocument();
  await user.click(screen.getAllByRole("button", { name: "Close" })[0]);

  await user.click(screen.getByRole("button", { name: /New mission/i }));
  await user.type(screen.getByLabelText(/goal/i), "Squat, then jump up");
  await user.click(screen.getByRole("button", { name: "Plan mission" }));

  expect(await screen.findByText("Planning…")).toBeInTheDocument();
  await vi.waitFor(() => expect(sockets.some((u) => u.includes("/missions/hop/"))).toBe(true));
  expect(screen.queryByText("Planning did not finish")).not.toBeInTheDocument();
});
