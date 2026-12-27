import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, expect, test, vi } from "vitest";

import { RewardsExplainer, RewardsTab } from "@/components/RewardsTab";
import type { ProjectDetail } from "@/lib/types";

vi.mock("@/components/ModeRewardPanel", () => ({ ModeRewardPanel: () => null }));
vi.mock("@/components/MonacoLazy", () => ({
  MonacoDiffLazy: () => null,
  MonacoLazy: ({ value, onChange }: { value: string; onChange?: (v: string) => void }) => (
    <textarea aria-label="code" value={value} onChange={(e) => onChange?.(e.target.value)} />
  ),
}));


beforeEach(() => localStorage.clear());


test("a saved edit carries the text it was opened from", async () => {
  const version = {
    version: 0, file_name: "v0.py", author: "sculptor", parent_hash: "", parent_version: null,
    description: "", iter_introduced: null, n_references: 0, primary_metric: null,
    metric_delta: null, created_at: "2026-01-01T00:00:00Z",
  };
  const detail = {
    ...version, source: "WEIGHT = 1.0\n",
    spec: { version: "v0", parent_hash: "", hyperparameters: {}, references: [], grounding: {} },
    components_probe: { ok: true, components: {}, total: 0, error: null },
  };
  const sent: unknown[] = [];
  vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
    if (init?.method === "PUT") sent.push(JSON.parse(String(init.body)));
    const body = url.endsWith("/rewards/0") ? detail : url.endsWith("/rewards") ? [version] : [];
    return Response.json(body);
  });
  render(
    <QueryClientProvider client={new QueryClient()}>
      <RewardsTab slug="demo" project={{ slug: "demo" } as ProjectDetail} />
    </QueryClientProvider>,
  );

  fireEvent.click(await screen.findByRole("button", { name: /New human edit/ }));
  fireEvent.change(screen.getByLabelText("code"), { target: { value: "WEIGHT = 2.0\n" } });
  fireEvent.click(screen.getByRole("button", { name: "Save" }));

  await waitFor(() => expect(sent).toEqual([{
    source: "WEIGHT = 2.0\n",
    parent_source: "WEIGHT = 1.0\n",
    expected_parent_version: 0,
    note: "",
  }]));
  vi.unstubAllGlobals();
});


test("describes steer, observe-only, and blind reward-selection authority", () => {
  render(<RewardsExplainer />);

  const explainer = screen.getByText("How reward evolution works.").parentElement;
  expect(explainer).toHaveTextContent(/steered objective may keep or revert/i);
  expect(explainer).toHaveTextContent(
    /observe-only objective records evidence without choosing the reward/i,
  );
  expect(explainer).toHaveTextContent(/blind ablation.*no objective-success claim/i);
  expect(explainer).not.toHaveTextContent(
    /Versions that improve the tracked metric are kept/i,
  );
});
