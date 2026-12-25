import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  getLibraryCategories,
  getLibraryRobot,
  getRemoteSettings,
  getSystemGpu,
  getSystemKgStats,
  listLibraryAdapters,
  listLibraryRobots,
  recheckMjlab,
} from "@/lib/api";
import type {
  AdapterInfo,
  LibraryListResponse,
  LibraryRobot,
  RemoteSettings,
  SystemGpuResponse,
  SystemKgStatsResponse,
} from "@/lib/types";

/** How often to ask again while the backend still checks the installed mjlab. */
const CHECKING_POLL_MS = 2_000;

export function useLibraryCategories() {
  return useQuery<string[]>({
    queryKey: ["library", "categories"],
    queryFn: getLibraryCategories,
    staleTime: Infinity, // static enum
  });
}

export function useLibraryRobots(params?: {
  category?: string;
  training_support?: string;
  search?: string;
}) {
  return useQuery<LibraryListResponse>({
    queryKey: ["library", "robots", params ?? {}],
    queryFn: () => listLibraryRobots(params),
    refetchInterval: (q) => q.state.data?.mjlab_check === "running" ? CHECKING_POLL_MS : false,
    staleTime: 60_000,
  });
}

export function useLibraryRobot(slug: string | undefined) {
  return useQuery<LibraryRobot>({
    queryKey: ["library", "robot", slug],
    queryFn: () => getLibraryRobot(slug!),
    enabled: !!slug,
    refetchInterval: (q) =>
      q.state.data?.mjlab_check === "running" ? CHECKING_POLL_MS : false,
    staleTime: 60_000,
  });
}

export function useRecheckMjlab() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: recheckMjlab,
    onSuccess: () => qc.invalidateQueries({ queryKey: ["library"] }),
  });
}

export function useLibraryAdapters() {
  return useQuery<AdapterInfo[]>({
    queryKey: ["library", "adapters"],
    queryFn: listLibraryAdapters,
    staleTime: Infinity, // static across a backend lifetime
  });
}

export function useSystemGpu(opts?: { refetchIntervalMs?: number | false }) {
  return useQuery<SystemGpuResponse>({
    queryKey: ["system", "gpu"],
    queryFn: getSystemGpu,
    refetchInterval: opts?.refetchIntervalMs ?? false,
    staleTime: 2_000,
  });
}

/** Persisted remote-GPU dispatch settings (§Ship 23d). The Settings
 * card writes the PUT response back via setQueryData(["system","remote"]). */
export function useRemoteSettings() {
  return useQuery<RemoteSettings>({
    queryKey: ["system", "remote"],
    queryFn: getRemoteSettings,
    staleTime: 5_000,
  });
}

/** User-wide shared KG stats. Refreshes on focus; invalidate via the
 * query key after a bulk-seed / research / extract job completes. */
export function useSharedKgStats(opts?: { refetchIntervalMs?: number | false }) {
  return useQuery<SystemKgStatsResponse>({
    queryKey: ["system", "kg", "stats"],
    queryFn: getSystemKgStats,
    refetchInterval: opts?.refetchIntervalMs ?? false,
    staleTime: 30_000,
  });
}
