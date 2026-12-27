import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  createMission,
  deleteMission,
  getMission,
  getStageEnvSpec,
  getStageIterations,
  getStageSelection,
  listMissions,
  postBackfillFitness,
  regenerateStageMetric,
  runMission,
  type RunMissionRequestBody,
} from "@/lib/api";
import { qk } from "@/lib/queryKeys";
import type {
  BackfillFitnessResponse,
  CreateMissionRequest,
  DeleteMissionResponse,
  JobDetail,
  JobSummary,
  MissionDetail,
  MissionJobKind,
  MissionLifecycleStatus,
  MissionSummary,
  StageEnvSpec,
  StageIteration,
  StageSelectionReport,
} from "@/lib/types";

const MISSION_LIST_POLL_MS = 5000;

/** Poll the list while ANY mission has an active job (decompose or
 *  execute). Mirrors useRuns. Note: a decomposing mission has
 *  `lifecycle="ready"` until the job finishes — so we gate on
 *  `active_job_id`, not `lifecycle`. (Plan-audit CRITICAL #1.) */
export function useMissions(slug: string | undefined) {
  return useQuery<MissionSummary[]>({
    queryKey: slug ? qk.missions(slug) : ["missions", "_none"],
    queryFn: () => listMissions(slug!),
    enabled: !!slug,
    refetchInterval: (q) => {
      const data = q.state.data as MissionSummary[] | undefined;
      if (!data) return MISSION_LIST_POLL_MS;
      const hasActive = data.some((m) => m.active_job_id != null);
      return hasActive ? MISSION_LIST_POLL_MS : false;
    },
  });
}

export function useMission(
  slug: string | undefined,
  missionSlug: string | undefined,
  opts?: { enabled?: boolean },
) {
  const enabled = !!slug && !!missionSlug && (opts?.enabled ?? true);
  return useQuery<MissionDetail>({
    queryKey:
      slug && missionSlug
        ? qk.mission(slug, missionSlug)
        : ["mission", "_none"],
    queryFn: () => getMission(slug!, missionSlug!),
    enabled,
  });
}

/** §Ship 20 (de-siloing): disk-truth iterations for ANY stage — not
 *  just the live/current one. Optionally polls while the stage is
 *  actively training so new iters surface. */
export function useStageIterations(
  slug: string | undefined,
  missionSlug: string | undefined,
  stageName: string | undefined,
  opts?: { enabled?: boolean; refetchIntervalMs?: number | null },
) {
  const enabled =
    !!slug && !!missionSlug && !!stageName && (opts?.enabled ?? true);
  return useQuery<StageIteration[]>({
    queryKey:
      slug && missionSlug && stageName
        ? qk.stageIters(slug, missionSlug, stageName)
        : ["stageIters", "_none"],
    queryFn: () => getStageIterations(slug!, missionSlug!, stageName!),
    enabled,
    refetchInterval:
      typeof opts?.refetchIntervalMs === "number" && opts.refetchIntervalMs > 0
        ? opts.refetchIntervalMs
        : false,
  });
}

/** §Ship 20 (de-siloing): the stage's applied env curriculum. Used to
 *  detect reference-RSI (`current.meta.source` startsWith "reference:"). */
export function useStageEnvSpec(
  slug: string | undefined,
  missionSlug: string | undefined,
  stageName: string | undefined,
  opts?: { enabled?: boolean },
) {
  const enabled =
    !!slug && !!missionSlug && !!stageName && (opts?.enabled ?? true);
  return useQuery<StageEnvSpec>({
    queryKey:
      slug && missionSlug && stageName
        ? qk.stageEnvSpec(slug, missionSlug, stageName)
        : ["stageEnvSpec", "_none"],
    queryFn: () => getStageEnvSpec(slug!, missionSlug!, stageName!),
    enabled,
    staleTime: 30_000,
    retry: false,
  });
}

/** §selection-report UI: the stage's keep-best decision report — why
 *  this iteration (or none) got kept, and the per-candidate ranking
 *  that led there. Cheap disk read; staleTime matches useStageEnvSpec. */
export function useStageSelection(
  slug: string | undefined,
  missionSlug: string | undefined,
  stageName: string | undefined,
  opts?: { enabled?: boolean },
) {
  const enabled =
    !!slug && !!missionSlug && !!stageName && (opts?.enabled ?? true);
  return useQuery<StageSelectionReport>({
    queryKey:
      slug && missionSlug && stageName
        ? qk.stageSelection(slug, missionSlug, stageName)
        : ["stageSelection", "_none"],
    queryFn: () => getStageSelection(slug!, missionSlug!, stageName!),
    enabled,
    staleTime: 30_000,
    retry: false,
  });
}

/** §selection-report UI: recover fitness from run logs for every
 *  iteration on disk missing it (a stage that finished before objective
 *  fitness was recorded live). 409s while a mission job is running —
 *  callers should catch `ApiError` and check `.status === 409`.
 *  Invalidates every stage's iterations + selection report for this
 *  mission on success, since backfill can touch more than one stage. */
export function useBackfillFitness(slug: string) {
  const qc = useQueryClient();
  return useMutation<BackfillFitnessResponse, Error, string>({
    mutationFn: (missionSlug) => postBackfillFitness(slug, missionSlug),
    onSuccess: (_result, missionSlug) => {
      qc.invalidateQueries({ queryKey: ["stageIters", slug, missionSlug] });
      qc.invalidateQueries({ queryKey: ["stageSelection", slug, missionSlug] });
      qc.invalidateQueries({ queryKey: qk.projectIters(slug) });
    },
  });
}

export function useCreateMission(slug: string) {
  const qc = useQueryClient();
  return useMutation<JobSummary, Error, CreateMissionRequest>({
    mutationFn: (body) => createMission(slug, body),
    onSuccess: (job, body) => {
      // §Ship-19c: optimistic-insert the new mission row with the
      // decompose job_id already attached, so the auto-opened detail
      // dialog's WS hook sees `active_job_id` immediately on the next
      // render and subscribes to the live decompose stream — no
      // 5 s polling lag staring at a "no job" placeholder. The list
      // refetch follows up and reconciles any divergence.
      const missionSlug = (
        job as unknown as { params?: { mission_slug?: string } }
      ).params?.mission_slug;
      if (missionSlug) {
        qc.setQueryData<MissionSummary[] | undefined>(
          qk.missions(slug),
          (old) => {
            const placeholder: MissionSummary = {
              mission_slug: missionSlug,
              project_slug: slug,
              goal: body.goal,
              n_stages: 0,
              current_stage_idx: 0,
              decomposition_model: "",
              created_at: new Date().toISOString(),
              lifecycle: "running" as MissionLifecycleStatus,
              active_job_id: job.job_id,
              active_job_kind: "mission_decompose" as MissionJobKind,
            };
            if (!old) return [placeholder];
            // Don't double-insert if a refetch already landed it.
            if (old.some((m) => m.mission_slug === missionSlug)) return old;
            return [placeholder, ...old];
          },
        );
        // A retry after failed planning reuses the name: drop the old state.
        qc.invalidateQueries({ queryKey: qk.mission(slug, missionSlug) });
      }
      qc.invalidateQueries({ queryKey: qk.missions(slug) });
    },
  });
}

/** Optimistically set `active_job_id` + `active_job_kind` on the
 *  mission detail so the WS subscription opens immediately on the
 *  next render — without waiting for the next list/detail refetch.
 *  This addresses Ship 18a audit-deferred finding A: open the WS only
 *  when an active job is known to exist. The optimistic write makes
 *  that signal available the moment the mutation resolves.
 *
 *  Order matters: setQueryData runs synchronously and writes to the
 *  cache BEFORE invalidateQueries schedules a refetch. While the
 *  refetch is in flight, the cache returns the optimistic value, so
 *  the WS hook's `enabled` flag flips true immediately and stays
 *  true through the refetch (the backend has already persisted
 *  active_job_id by the time runMission's POST resolves). */
/** §Ship-19d: the `variables` parameter is now an object so the
 *  mutation can carry an optional body (iteration overrides + Goal
 *  A/B flags). `string` would also work via overload but a single
 *  shape keeps useMutation's TypeScript happy. */
export interface RunMissionVariables {
  missionSlug: string;
  body?: RunMissionRequestBody;
}

export function useRunMission(slug: string) {
  const qc = useQueryClient();
  return useMutation<JobSummary, Error, RunMissionVariables>({
    mutationFn: ({ missionSlug, body }) =>
      runMission(slug, missionSlug, body),
    onSuccess: (job, { missionSlug }) => {
      qc.setQueryData<MissionDetail | undefined>(
        qk.mission(slug, missionSlug),
        (old) =>
          old
            ? {
                ...old,
                active_job_id: job.job_id,
                active_job_kind: "mission_execute" as MissionJobKind,
                lifecycle: "running" as MissionLifecycleStatus,
              }
            : old,
      );
      qc.setQueryData<MissionSummary[] | undefined>(
        qk.missions(slug),
        (old) =>
          old
            ? old.map((m) =>
                m.mission_slug === missionSlug
                  ? {
                      ...m,
                      active_job_id: job.job_id,
                      active_job_kind:
                        "mission_execute" as MissionJobKind,
                      lifecycle: "running" as MissionLifecycleStatus,
                    }
                  : m,
              )
            : old,
      );
      qc.invalidateQueries({ queryKey: qk.missions(slug) });
      qc.invalidateQueries({ queryKey: qk.mission(slug, missionSlug) });
    },
  });
}

export function useDeleteMission(slug: string) {
  const qc = useQueryClient();
  return useMutation<DeleteMissionResponse, Error, string>({
    mutationFn: (missionSlug) => deleteMission(slug, missionSlug),
    onSuccess: (_r, missionSlug) => {
      qc.invalidateQueries({ queryKey: qk.missions(slug) });
      qc.removeQueries({ queryKey: qk.mission(slug, missionSlug) });
    },
  });
}

/** §mission-persistence increment 2: user-triggered regen of one
 *  stage's steering metric. Note `active_job_kind` on the mission
 *  summary/detail is strictly "mission_decompose" | "mission_execute"
 *  on the backend — a `mission_stage_metric_regen` job never appears
 *  there, so (unlike useCreateMission/useRunMission) this mutation
 *  does NOT optimistically flip active_job_id to open the mission WS.
 *  Callers should poll the returned job_id via useJob and invalidate
 *  the mission query on terminal (see StageCard). */
export interface RegenerateStageMetricVariables {
  missionSlug: string;
  stageName: string;
  nCandidates?: number;
}

export function useRegenerateStageMetric(slug: string) {
  return useMutation<JobDetail, Error, RegenerateStageMetricVariables>({
    mutationFn: ({ missionSlug, stageName, nCandidates }) =>
      regenerateStageMetric(slug, missionSlug, stageName, { nCandidates }),
  });
}
