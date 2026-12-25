import contract from "@/test/eventThinning.json";

export interface HistoryEvent {
  type: string;
  seq: number;
  ts: string;
  [key: string]: unknown;
}

export const THINNED_TYPES = contract.thinned_types;
/** The run in eventThinning.json, event by event. */
export const history: HistoryEvent[] = [];
for (const { count = 1, ...row } of contract.history as { type: string; count?: number }[]) {
  for (let n = 0; n < count; n++) {
    const values = Object.entries(row).map(([key, value]: [string, unknown]) => {
      const ramp = value as { from?: number; step: number } | null;
      return [key, typeof ramp?.from === "number" ? ramp.from + ramp.step * n : value];
    });
    history.push({
      ...Object.fromEntries(values),
      seq: history.length + 1,
      ts: new Date(Date.UTC(2026, 0, 1, 0, 0, history.length)).toISOString(),
    });
  }
}

export const isLeftOut = ({ seq }: HistoryEvent): boolean =>
  contract.left_out.some(([first, last]) => seq >= first && seq <= last);
/** What the server sends of it. */
export const thinned = history.filter((ev) => !isLeftOut(ev));
