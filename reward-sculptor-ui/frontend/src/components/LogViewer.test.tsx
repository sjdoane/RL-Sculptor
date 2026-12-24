import { act, fireEvent, render, screen } from "@testing-library/react";
import { flushSync } from "react-dom";
import { expect, test } from "vitest";

import { LogViewer } from "@/components/LogViewer";
import type { RunEvent } from "@/lib/types";

const VIEW = 420; // the height before ResizeObserver reports, as in jsdom
const ROW = 18;

function log(count: number): RunEvent[] {
  return Array.from({ length: count }, (_, i) => ({
    type: "log_line", seq: i + 1, ts: "2026-01-02T03:04:05.678Z", text: `line ${i + 1}`,
  }));
}

/** The element react-window scrolls. */
function pane(container: HTMLElement): HTMLElement {
  return container.querySelector<HTMLElement>(".rs-log > div")!;
}

/** jsdom does not lay out, so clamp and report the scroll position here. */
function scroll(el: HTMLElement, rows: number, top: number) {
  Object.defineProperty(el, "clientHeight", { configurable: true, value: VIEW });
  Object.defineProperty(el, "scrollHeight", { configurable: true, value: rows * ROW });
  fireEvent.scroll(el, { target: { scrollTop: top } });
}

test("opens at the end of a log that is already long", () => {
  const { container } = render(<LogViewer events={log(100)} />);
  expect(pane(container).scrollTop).toBe(100 * ROW - VIEW);
  expect(screen.getByText("line 100")).toBeInTheDocument();
});

test("keeps following when rows arrive before the browser reports the scroll", () => {
  const { container, rerender } = render(<LogViewer events={log(5)} />);
  rerender(<LogViewer events={log(100)} />);
  const el = pane(container);
  expect(el.scrollTop).toBe(100 * ROW - VIEW);
  const rounded = el.scrollTop - 0.5;
  act(() => {
    // The new rows ask for the new end, and before that is carried out the
    // browser reports where the previous request ended up.
    flushSync(() => rerender(<LogViewer events={log(200)} />));
    scroll(el, 200, rounded);
  });
  expect(el.scrollTop).toBe(200 * ROW - VIEW);

  rerender(<LogViewer events={log(300)} />);
  expect(el.scrollTop).toBe(300 * ROW - VIEW);
});

test("stops following when the reader scrolls up, and resumes at the end", () => {
  const { container, rerender } = render(<LogViewer events={log(100)} />);
  const el = pane(container);
  scroll(el, 100, 200);
  rerender(<LogViewer events={log(150)} />);
  expect(el.scrollTop).toBe(200);

  scroll(el, 150, 900); // down again, but not to the end
  rerender(<LogViewer events={log(160)} />);
  expect(el.scrollTop).toBe(900);

  scroll(el, 160, 160 * ROW - VIEW);
  rerender(<LogViewer events={log(170)} />);
  expect(el.scrollTop).toBe(170 * ROW - VIEW);
});

test("says how many training updates are missing from the full log", () => {
  const { rerender } = render(<LogViewer events={log(3)} omitted={30436} />);
  expect(screen.getByRole("note")).toHaveTextContent(
    `${(30436).toLocaleString()} older training updates are not shown.`,
  );
  // The other filters never list training updates.
  fireEvent.change(screen.getByLabelText("Log filter"), { target: { value: "logs" } });
  expect(screen.queryByRole("note")).toBeNull();

  rerender(<LogViewer events={log(3)} />);
  fireEvent.change(screen.getByLabelText("Log filter"), { target: { value: "all" } });
  expect(screen.queryByRole("note")).toBeNull();
});

test("shows the same time as before", () => {
  const event = { type: "log_line", seq: 1, text: "x", ts: "2026-01-02T03:04:05.678Z" };
  render(<LogViewer events={[event, { ...event, seq: 2, ts: "bad time 1234567890" }]} />);
  expect(screen.getByText(new Date(event.ts).toLocaleTimeString([], { hour12: false }))).toBeInTheDocument();
  expect(screen.getByText("34567890")).toBeInTheDocument();
});
