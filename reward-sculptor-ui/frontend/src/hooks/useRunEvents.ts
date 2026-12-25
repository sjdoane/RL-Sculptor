import { useEffect, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";

import { runEventsWsUrl } from "@/lib/api";
import { appendEvents, EventBuffer, IN_BATCHES, isBatch, parseMessage, type EventFeed } from "@/lib/eventFeed";
import { qk } from "@/lib/queryKeys";
import type { RunEvent } from "@/lib/types";

/** In-memory cap for very long runs. The server's log file is still the
 *  source of truth. */
const MAX_EVENTS = 20_000;
/** The server's close code for a run it does not know. It also sends this
 *  when it reads the project's file while that is being saved, so one such
 *  answer is not the last word. */
const NOT_FOUND = 4404;
const NOT_FOUND_TRIES = 5;
const EMPTY: EventFeed<RunEvent> = { events: [], omitted: 0 };

/** Subscribe to a run's live event stream.
 *
 *  The WS endpoint replays the last 200 log lines + all typed events on
 *  connect, then streams new events, in batches. It leaves out older
 *  training updates that no panel reads and says how many. On disconnect
 *  we reconnect with exponential backoff up to ~8s, passing the last `seq`
 *  so that the server sends only what is new. When batches fail, the full
 *  history comes in the plain format.
 */
export interface UseRunEventsState {
  events: RunEvent[];
  /** Training updates of this run that are not in `events`. */
  omitted: number;
  connected: boolean;
  terminal: boolean;
}

export function useRunEvents(
  slug: string | undefined,
  runId: string | undefined,
): UseRunEventsState {
  const [feed, setFeed] = useState(EMPTY);
  const [connected, setConnected] = useState(false);
  const [terminal, setTerminal] = useState(false);
  const seqRef = useRef<number>(0);
  // Mirror `terminal` into a ref so the `onclose` handler below reads
  // the CURRENT value instead of the stale closure value captured at
  // WS-registration time. Without this, killing a run while the tab
  // is open triggers an infinite reconnect loop: server closes the
  // WS when the job ends, onclose still sees `terminal=false`, so it
  // schedules a reconnect, which replays the last N events, which
  // triggers another close, etc. (visible as repeated
  // "connected (replay_count=N)" log lines in the UI + server).
  const terminalRef = useRef(false);
  const qc = useQueryClient();

  useEffect(() => {
    setFeed(EMPTY);
    seqRef.current = 0;
    setConnected(false);
    setTerminal(false);
    terminalRef.current = false;
    if (!slug || !runId) return;

    let cancelled = false;
    let ws: WebSocket | null = null;
    let retry = 0;
    let notFound = 0; // In a row.
    // §Ship 21e: capture the reconnect timer so cleanup clears it.
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
    let startOver = false;
    let plain = false;
    let unreadable = false;
    let batchSeen = false; // On this connection.
    const buffer = new EventBuffer<RunEvent>((added, omitted) => {
      const replace = startOver;
      startOver = false;
      setFeed((prev) => appendEvents(replace ? EMPTY : prev, added, omitted, MAX_EVENTS));
    });

    const connect = () => {
      if (cancelled || terminalRef.current) return;
      batchSeen = false;
      ws = new WebSocket(
        `${runEventsWsUrl(slug, runId)}${plain ? "?" : `${IN_BATCHES}&`}since=${seqRef.current}`,
      );

      ws.onopen = () => setConnected(true);

      ws.onmessage = (msg) => {
        if (cancelled) return;
        const message = parseMessage<RunEvent>(msg.data);
        if (message === null) return;
        if (message.type !== "error") {
          // Only now is the connection good: a run that is not found gets
          // an open socket as well, then the error and the close.
          retry = 0;
          notFound = 0;
        } else if (notFound > 0) {
          return; // The log has it from the first try.
        }
        if (message.type === "terminal") {
          terminalRef.current = true;
          buffer.flush();
          setTerminal(true);
          return;
        }
        if (message.type === "connected" && message.reset === true) {
          // The server has fewer events than we saw, so ours are not its.
          buffer.clear();
          seqRef.current = 0;
          startOver = true;
        }
        const batch = isBatch(message) ? message : null;
        if (message.type === "batch" && !plain) {
          batchSeen = true;
          if (batch === null) {
            unreadable = true;
            buffer.clear();
            seqRef.current = 0;
            startOver = true;
            ws?.close(); // `onclose` opens the plain one.
            return;
          }
        }
        const added = (batch?.events ?? [message as RunEvent]).filter((ev) => {
          if (typeof ev.seq !== "number") return true;
          if (ev.seq <= seqRef.current) return false; // dedupe replay
          seqRef.current = ev.seq;
          return true;
        });
        // The batch can end on an update that was left out.
        if (batch) seqRef.current = Math.max(seqRef.current, batch.seq);
        buffer.add(added, batch?.omitted);
        if (added.some((ev) => ev.type === "run_completed" || ev.type === "run_errored" || ev.type === "run_stopped")) {
          buffer.flush();
          // Invalidate REST queries so the detail view refreshes with
          // the final summary.
          qc.invalidateQueries({ queryKey: qk.run(slug, runId) });
          qc.invalidateQueries({ queryKey: qk.runs(slug) });
        }
      };

      ws.onclose = (close) => {
        if (cancelled) return;
        buffer.flush();
        setConnected(false);
        if (terminalRef.current) return;
        if (close.code === NOT_FOUND) {
          // Run ids do not survive a server restart, so asking for ever is
          // no use. The format was not the reason, so that stays.
          if (++notFound >= NOT_FOUND_TRIES) return;
        } else {
          // Without a batch the server was away, or it cannot send them. Those
          // look the same from here, so every second try is in the plain format.
          plain = unreadable || !(plain || batchSeen);
        }
        const delay = Math.min(8000, 250 * Math.pow(2, retry));
        retry++;
        reconnectTimer = setTimeout(connect, delay);
      };

      ws.onerror = () => {
        // Handled by onclose — nothing extra to do here.
      };
    };

    connect();

    return () => {
      cancelled = true;
      buffer.clear();
      if (reconnectTimer !== null) clearTimeout(reconnectTimer);
      try {
        ws?.close();
      } catch {
        // ignore
      }
    };
  }, [slug, runId, qc]);

  return { events: feed.events, omitted: feed.omitted, connected, terminal };
}
