import { useEffect, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";

import { missionEventsWsUrl } from "@/lib/api";
import { appendEvents, EventBuffer, IN_BATCHES, isBatch, parseMessage, type EventFeed } from "@/lib/eventFeed";
import { qk } from "@/lib/queryKeys";
import type { MissionEvent } from "@/lib/types";

/** Subscribe to a mission's live event stream.
 *
 *  Per Ship 18a audit-deferred finding A + Ship 18b handoff §6: the
 *  caller MUST gate `enabled` on either (a) a runMission mutation
 *  having just succeeded, OR (b) the mission's `active_job_id` being
 *  set on the latest summary/detail. Pre-mounting the WS would attach
 *  to a no-active-job server response and close immediately, leaving
 *  the user with a confusing empty stream.
 *
 *  v1 does NOT auto-reconnect on transient disconnect (Ship 18b
 *  handoff §6 explicit decision). Instead, when onclose fires before
 *  the terminal event, `disconnected` is set and the UI should show a
 *  "WebSocket disconnected — refresh to retry" banner. Auto-reconnect
 *  with replay-from-seq is a Ship 18c follow-up. The one exception: when
 *  no batch came, or one that cannot be read, the hook opens a second
 *  socket in the plain format, which has the full history.
 */
export interface UseMissionEventsState {
  logLines: MissionEvent[];
  structuredEvents: MissionEvent[];
  /** Training updates that are not in `structuredEvents`. */
  omitted: number;
  connected: boolean;
  terminal: boolean;
  disconnected: boolean;
  noActiveJob: boolean;
}

const LOG_LINE_CAP = 200;
const STRUCTURED_EVENT_CAP = 5000;
const EMPTY: EventFeed<MissionEvent> = { events: [], omitted: 0 };

const TERMINAL_EVENT_TYPES = new Set<string>([
  "mission_decompose_completed",
  "mission_decompose_errored",
  "mission_execute_completed",
  "mission_execute_errored",
  "mission_completed",
  "mission_halted_terminal",
]);

const STAGE_OR_MISSION_REFRESH_PREFIXES = [
  "stage_",
  "mission_",
  "redecomposition_",
];

export function useMissionEvents(
  slug: string | undefined,
  missionSlug: string | undefined,
  enabled: boolean,
): UseMissionEventsState {
  const [logLines, setLogLines] = useState<MissionEvent[]>([]);
  const [structured, setStructured] = useState(EMPTY);
  const [connected, setConnected] = useState(false);
  const [terminal, setTerminal] = useState(false);
  const [disconnected, setDisconnected] = useState(false);
  const [noActiveJob, setNoActiveJob] = useState(false);

  // Mirror terminal / no_active_job into refs so the `onclose` handler
  // reads the current value, not the stale closure capture from when
  // the WS was opened. Without this, `disconnected` would flip to true
  // immediately after a clean terminal close. Pattern from
  // useRunEvents.ts:38.
  const terminalRef = useRef(false);
  const noActiveJobRef = useRef(false);

  const qc = useQueryClient();

  useEffect(() => {
    setLogLines([]);
    setStructured(EMPTY);
    setConnected(false);
    setTerminal(false);
    setDisconnected(false);
    setNoActiveJob(false);
    terminalRef.current = false;
    noActiveJobRef.current = false;

    if (!enabled || !slug || !missionSlug) return;

    let cancelled = false;
    let ws: WebSocket | null = null;
    let plain = false;
    let received = false;
    const buffer = new EventBuffer<MissionEvent>((added, omitted) => {
      const lines = added.filter((ev) => ev.type === "log_line");
      if (lines.length > 0) {
        setLogLines((xs) => [...xs, ...lines].slice(-LOG_LINE_CAP));
      }
      // Cap at STRUCTURED_EVENT_CAP so a long-running mission with many
      // re-decompositions doesn't grow without bound (plan-audit
      // CRITICAL #3).
      const rest = added.filter((ev) => ev.type !== "log_line");
      if (rest.length > 0 || omitted > 0) {
        setStructured((prev) => appendEvents(prev, rest, omitted, STRUCTURED_EVENT_CAP));
      }
    });

    const connect = () => {
      ws = new WebSocket(missionEventsWsUrl(slug, missionSlug) + (plain ? "" : IN_BATCHES));
      ws.onopen = onOpen;
      ws.onmessage = onMessage;
      ws.onclose = onClose; // An error ends here as well.
    };

    const onOpen = () => {
      if (!cancelled) setConnected(true);
    };

    const onMessage = (msg: MessageEvent<string>) => {
      // Audit fix (Ship 18b): if cleanup already ran, drop in-flight
      // messages so a re-subscription (slug/missionSlug/enabled change)
      // doesn't append events from the previous WS into the new state.
      if (cancelled) return;
      const message = parseMessage<MissionEvent>(msg.data);
      if (message === null) return;

      if (message.type === "connected") {
        const status = (message as { status?: string }).status;
        if (status === "no_active_job") {
          noActiveJobRef.current = true;
          setNoActiveJob(true);
        }
        return;
      }

      if (message.type === "terminal") {
        terminalRef.current = true;
        buffer.flush();
        setTerminal(true);
        if (slug && missionSlug) {
          qc.invalidateQueries({
            queryKey: qk.mission(slug, missionSlug),
          });
          qc.invalidateQueries({ queryKey: qk.missions(slug) });
        }
        return;
      }

      const batch = isBatch(message) ? message : null;
      if (message.type === "batch" && batch === null && !plain) {
        received = false;
        buffer.clear();
        setLogLines([]);
        setStructured(EMPTY);
        ws?.close(); // `onClose` opens the plain one.
        return;
      }
      received = true;
      const added = batch?.events ?? [message as MissionEvent];
      buffer.add(added, batch?.omitted);

      // Stage / mission lifecycle events change on-disk state; nudge
      // React Query to refetch the detail so the stage list reflects
      // the new status without waiting for terminal.
      if (
        slug &&
        missionSlug &&
        added.some(({ type }) =>
          STAGE_OR_MISSION_REFRESH_PREFIXES.some((p) => type.startsWith(p)) &&
          TERMINAL_EVENT_TYPES.has(type) === false)
      ) {
        qc.invalidateQueries({
          queryKey: qk.mission(slug, missionSlug),
        });
      }
    };

    const onClose = () => {
      if (cancelled) return;
      buffer.flush();
      setConnected(false);
      if (terminalRef.current || noActiveJobRef.current) return;
      if (!received && !plain) {
        plain = true;
        connect();
        return;
      }
      // No reconnect (Ship 18b handoff §6); surface a banner instead.
      setDisconnected(true);
    };

    connect();

    return () => {
      cancelled = true;
      buffer.clear();
      try {
        ws?.close();
      } catch {
        // ignore
      }
    };
  }, [slug, missionSlug, enabled, qc]);

  return {
    logLines,
    structuredEvents: structured.events,
    omitted: structured.omitted,
    connected,
    terminal,
    disconnected,
    noActiveJob,
  };
}
