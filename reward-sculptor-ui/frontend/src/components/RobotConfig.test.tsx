import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { Toaster } from "sonner";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { LibraryBrowser } from "@/components/RobotConfig";
import LibraryPage from "@/pages/LibraryPage";
import type { LibraryListResponse, LibraryRobot } from "@/lib/types";

const G1_TASK = { task_id: "Mjlab-Velocity-Flat-Unitree-G1", display_name: "Velocity flat", recommended_num_envs: 1024 };

function robot(patch: Partial<LibraryRobot>): LibraryRobot {
  return {
    slug: "unitree_g1", reference_robot: "g1", display_name: "Unitree G1", category: "Humanoid",
    description: "", source: "menagerie", menagerie_package: null, training_support: "preview_only",
    is_smoke_test_target: false, preconfigured_tasks: [], references: [], thumbnail_path: "robots/x.webp",
    ...patch,
  };
}
const hopper = robot({ slug: "hopper", display_name: "Hopper", training_support: "gymnasium_compatible" });
const list = (g1: Partial<LibraryRobot>): LibraryListResponse => ({
  robots: [robot(g1), hopper], total: 2, categories: [], mjlab_check: g1.mjlab_check ?? null,
});
const CHECKING = list({ mjlab_check: "running", demote_note: "still being checked" });
const FAILED = list({ mjlab_check: "failed", demote_note: "libfoo is broken" });
const READY = list({ training_support: "mjlab_ready", preconfigured_tasks: [G1_TASK] });
const DEMOTED = list({ demote_note: "not registered" });

let answer: LibraryListResponse | "down";
let listRequests: number;
let recheck: () => Response;

beforeEach(() => {
  vi.useFakeTimers();
  listRequests = 0;
  recheck = () => { throw new Error("nobody asked for another check"); };
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    if (url === "/api/library/mjlab-check" && init?.method === "POST") return recheck();
    if (url !== "/api/library/robots") return Response.json(url.endsWith("adapters") ? [] : { devices: [] });
    listRequests++;
    return answer === "down"
      ? Response.json({ title: "backend is down", status: 502 }, { status: 502 })
      : Response.json(answer);
  }));
});
afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); });

const pass = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms));

async function show(ui: React.ReactNode, first: LibraryListResponse) {
  answer = first;
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(<QueryClientProvider client={client}><MemoryRouter>{ui}</MemoryRouter><Toaster /></QueryClientProvider>);
  await pass(10);
  return client;
}
const card = (name: string) => screen.getByRole("button", { name: `Open ${name}` });

test("a robot being checked is listed as checking, never as ready, and cannot be created", async () => {
  await show(<LibraryPage />, CHECKING);
  expect(within(card("Unitree G1")).getByText("Checking")).toBeInTheDocument();
  expect(screen.getByText("Checking mjlab robots")).toBeInTheDocument();
  expect(screen.queryByText(/ready to train/i)).not.toBeInTheDocument();

  fireEvent.click(card("Unitree G1"));
  expect(screen.getByRole("status")).toHaveTextContent("Checking whether this robot can be trained");
  expect(screen.getByRole("button", { name: "Checking mjlab…" })).toBeDisabled();
});

test("a failed check shows the reason, offers no project and is not polled", async () => {
  await show(<LibraryPage />, FAILED);
  expect(screen.getByRole("alert")).toHaveTextContent("libfoo is broken");
  expect(card("Unitree G1")).toHaveTextContent("Not checked"); // listed, although not trainable
  // In the card grid: next to it, the message would push the cards under the filters.
  expect(screen.getByRole("alert").parentElement).toContainElement(card("Unitree G1"));
  expect(screen.queryByText(/checking/i)).not.toBeInTheDocument();
  expect(screen.getByText("0 ready to train")).toBeInTheDocument();
  await pass(60_000);
  expect(listRequests).toBe(1);

  fireEvent.click(card("Unitree G1"));
  const dialog = screen.getByRole("dialog");
  expect(dialog).toHaveTextContent("libfoo is broken");
  expect(dialog).not.toHaveTextContent(/preview.only/i); // that would be a finding
  expect(within(dialog).getByRole("button", { name: "Create project with this robot" })).toBeDisabled();
});

test("Check again starts a new check and the page follows it", async () => {
  await show(<LibraryBrowser />, FAILED);
  recheck = () => { answer = CHECKING; return Response.json(null, { status: 202 }); };
  fireEvent.click(screen.getByRole("button", { name: "Check again" }));
  await pass(10);
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  expect(card("Unitree G1")).toHaveTextContent("Checking");
  answer = READY;
  await pass(2_100);
  expect(card("Unitree G1")).toHaveTextContent("Ready to train");
});

test("Check again says so if the request fails, and stays usable", async () => {
  await show(<LibraryBrowser />, FAILED);
  recheck = () => Response.json({ title: "backend is down", status: 502 }, { status: 502 });
  fireEvent.click(screen.getByRole("button", { name: "Check again" }));
  await pass(100);
  expect(screen.getByText("Could not check again")).toBeInTheDocument();
  expect(screen.getByRole("alert")).toHaveTextContent("libfoo is broken");
  expect(screen.getByRole("button", { name: "Check again" })).toBeEnabled();
});

test("an open dialog follows the answer by itself, then the polling stops", async () => {
  await show(<LibraryPage />, CHECKING);
  fireEvent.click(card("Unitree G1"));
  answer = READY;
  await pass(2_100);
  const dialog = screen.getByRole("dialog");
  expect(within(dialog).getByText("Ready to train")).toBeInTheDocument();
  expect(within(dialog).getByText(G1_TASK.task_id)).toBeInTheDocument();
  expect(within(dialog).getByRole("button", { name: "Create project with this robot" })).toBeEnabled();
  expect(screen.getByText("1 ready to train")).toBeInTheDocument();

  const settled = listRequests;
  await pass(60_000);
  expect(listRequests).toBe(settled);
});

test("a robot that turns out to be unsupported becomes preview only", async () => {
  await show(<LibraryBrowser />, CHECKING);
  fireEvent.click(card("Unitree G1"));
  answer = DEMOTED;
  await pass(2_100);
  expect(within(screen.getByRole("dialog")).getByText("Preview only")).toBeInTheDocument();
  expect(screen.getByText("not registered")).toBeInTheDocument();
});

test("polling keeps a half-filled create form, also through a backend restart", async () => {
  await show(<LibraryBrowser />, CHECKING);
  fireEvent.click(card("Hopper"));
  fireEvent.click(screen.getByRole("button", { name: "Create project with this robot" }));
  fireEvent.change(screen.getByLabelText("Project name"), { target: { value: "My hopper" } });
  answer = "down";
  await pass(4_100);
  expect(screen.getByLabelText("Project name")).toHaveValue("My hopper");
  answer = READY;
  await pass(2_100);
  expect(screen.getByLabelText("Project name")).toHaveValue("My hopper");
  expect(card("Unitree G1")).toHaveTextContent("Ready to train");
});

test("an open G1 form is not reset or switched to another adapter by a new check", async () => {
  const client = await show(<LibraryBrowser />, READY);
  fireEvent.click(card("Unitree G1"));
  fireEvent.click(screen.getByRole("button", { name: "Create project with this robot" }));
  fireEvent.change(screen.getByLabelText("Project name"), { target: { value: "My G1" } });
  answer = CHECKING; // the backend was restarted and the list was read again
  await act(() => client.invalidateQueries());
  await pass(10);
  expect(card("Unitree G1")).toHaveTextContent("Checking");
  expect(screen.getByLabelText("Project name")).toHaveValue("My G1");
  expect(screen.getByText("CUDA device")).toBeInTheDocument(); // still the mjlab form
});
