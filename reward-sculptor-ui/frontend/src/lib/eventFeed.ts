/** Shared by the run and mission event hooks: the batched wire format, a
 *  buffer that renders many events at once, and the in-memory cap. The
 *  server side is backend/services/event_stream.py. */

/** Longest time a live event waits before it is rendered. */
export const FLUSH_MS = 100;

interface FeedEvent {
  type: string;
  [key: string]: unknown;
}

/** Many events in one message. `seq` is the last one it covers. `omitted`
 *  counts the older training updates the server left out of that range. */
export interface EventBatch<T> {
  type: "batch";
  seq: number;
  events: T[];
  omitted: number;
}

export function isBatch<T extends FeedEvent>(
  message: T | EventBatch<T>,
): message is EventBatch<T> {
  return message.type === "batch" && Array.isArray(message.events);
}

export class EventBuffer<T> {
  private events: T[] = [];
  private omitted = 0;
  private timer: ReturnType<typeof setTimeout> | null = null;

  constructor(private readonly render: (events: T[], omitted: number) => void) {}

  add(events: T[], omitted = 0): void {
    this.events.push(...events);
    this.omitted += omitted;
    this.timer ??= setTimeout(() => this.flush(), FLUSH_MS);
  }

  flush(): void {
    const { events, omitted } = this;
    this.clear();
    if (events.length > 0 || omitted > 0) this.render(events, omitted);
  }

  clear(): void {
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
    this.events = [];
    this.omitted = 0;
  }
}

export interface EventFeed<T> {
  events: T[];
  /** Training updates that exist but are not in `events`. */
  omitted: number;
}

/** Append, then bound memory. Over the cap the oldest log lines and training
 *  updates go first, because one update per PPO iteration would otherwise
 *  push out the few events that the timeline and the cards are built from. */
export function appendEvents<T extends FeedEvent>(
  feed: EventFeed<T>, added: T[], omitted: number, cap: number,
): EventFeed<T> {
  let events = [...feed.events, ...added];
  let total = feed.omitted + omitted;
  let excess = events.length - cap;
  if (excess > 0) {
    const inUse = updatesInUse(events);
    events = events.filter((ev) => {
      const update = ev.type === "learning_vitals" || ev.type === "iter_progress";
      if (excess <= 0 || !(update || ev.type === "log_line") || inUse.has(ev)) return true;
      excess--;
      if (update) total++;
      return false;
    });
    if (excess > 0) events = events.slice(excess);
  }
  return { events, omitted: total };
}

/** The training updates RunsTab still reads: where the exploration noise
 *  started, the newest update, the window of isRatcheting, and the newest
 *  progress of each iteration. Same rule as `select_replay` on the server. */
function updatesInUse<T extends FeedEvent>(events: T[]): Set<T> {
  const inUse = new Set<T>();
  const iterations = new Set<unknown>();
  let newest: T | undefined;
  let firstStd: T | undefined;
  let window = 0;
  for (let i = events.length - 1; i >= 0; i--) {
    const ev = events[i];
    if (ev.type === "learning_vitals") {
      newest ??= ev;
      if (typeof ev.action_std !== "number") continue;
      firstStd = ev;
      if (window < 120 && typeof ev.mean_reward === "number") {
        window++;
        inUse.add(ev);
      }
    } else if (ev.type === "iter_progress" && !iterations.has(ev.iter)) {
      iterations.add(ev.iter);
      inUse.add(ev);
    }
  }
  if (newest) inUse.add(newest);
  if (firstStd) inUse.add(firstStd);
  return inUse;
}
