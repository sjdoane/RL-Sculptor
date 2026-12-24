import { Component, Suspense, type ReactNode } from "react";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { lazyWithReload } from "@/components/lazyWithReload";
import WorldViewer3D from "@/components/WorldViewer3DLazy";
import type { WorldScene } from "@/lib/types";

// The file with the 3D viewer is gone, as after a new deploy.
vi.mock("@/components/WorldViewer3D", () => {
  throw new TypeError("Failed to fetch dynamically imported module");
});

class Boundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    return this.state.failed ? <p>whole page replaced</p> : this.props.children;
  }
}

function renderPage(part: ReactNode) {
  return render(
    <Boundary>
      <p>rest of the page</p>
      <Suspense fallback={<p>Loading…</p>}>{part}</Suspense>
    </Boundary>,
  );
}

beforeEach(() => {
  vi.spyOn(console, "error").mockImplementation(() => undefined);
});
afterEach(() => {
  vi.unstubAllGlobals();
});

test("shows the loading state, then the component with its props", async () => {
  const Part = lazyWithReload("chart", async () => ({
    default: ({ name }: { name: string }) => <p>chart of {name}</p>,
  }));
  renderPage(<Part name="torque" />);

  expect(screen.getByText("Loading…")).toBeInTheDocument();
  expect(await screen.findByText("chart of torque")).toBeInTheDocument();
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
});

test("a file that cannot be fetched offers a reload and keeps the page", async () => {
  const reload = vi.fn();
  vi.stubGlobal("location", { ...window.location, reload });
  const Part = lazyWithReload("chart", () =>
    Promise.reject<{ default: () => null }>(
      new TypeError("Failed to fetch dynamically imported module")));
  renderPage(<Part />);

  expect(await screen.findByRole("alert")).toHaveTextContent(
    "Could not load the chart");
  expect(screen.getByText("rest of the page")).toBeInTheDocument();
  await userEvent.click(screen.getByRole("button", { name: "Reload page" }));
  expect(reload).toHaveBeenCalledOnce();
});

test("an error inside the loaded component still reaches the error boundary", async () => {
  const Part = lazyWithReload("chart", async () => ({
    default: (): ReactNode => {
      throw new Error("bad data");
    },
  }));
  renderPage(<Part />);

  expect(await screen.findByText("whole page replaced")).toBeInTheDocument();
});

test("the 3D viewer holds its height while loading and reports a missing file", async () => {
  const scene: WorldScene = {
    meshes: {}, hfields: {}, geoms: [], sites: [], entities: [],
  };
  renderPage(
    <WorldViewer3D
      scene={scene} selectedEntity={null} onSelectEntity={() => undefined}
      height={340}
    />,
  );

  expect(screen.getByText("Loading 3D viewer…")).toHaveStyle({ height: "340px" });
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "Could not load the 3D viewer");
  expect(screen.getByText("rest of the page")).toBeInTheDocument();
});
