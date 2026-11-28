"use client";
import { useEffect, useRef, useState } from "react";

export const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export class ApiError extends Error {
  constructor(public status: number, public detail: any) {
    super(typeof detail === "string" ? detail : detail?.message || JSON.stringify(detail));
  }
}

export const token = {
  get: () => (typeof window === "undefined" ? null : localStorage.getItem("openlab_token")),
  set: (t: string) => localStorage.setItem("openlab_token", t),
  clear: () => localStorage.removeItem("openlab_token"),
};

export async function api<T = any>(path: string, opts: { method?: string; body?: any; form?: FormData } = {}): Promise<T> {
  const headers: Record<string, string> = {};
  const t = token.get();
  if (t) headers.Authorization = `Bearer ${t}`;
  if (opts.body) headers["Content-Type"] = "application/json";
  const r = await fetch(`${API_URL}${path}`, {
    method: opts.method || (opts.body || opts.form ? "POST" : "GET"),
    headers,
    body: opts.form ?? (opts.body ? JSON.stringify(opts.body) : undefined),
  });
  if (r.status === 401 && typeof window !== "undefined" && !path.includes("/auth/")) {
    token.clear();
    window.location.href = "/login";
  }
  if (!r.ok) {
    let d: any = r.statusText;
    try { d = (await r.json()).detail ?? d; } catch {}
    throw new ApiError(r.status, d);
  }
  return r.status === 204 ? (undefined as T) : r.json();
}

/** Re-runs `fn` every `ms` and on `deps` change. Returns [data, error, reload]. */
export function usePoll<T>(fn: () => Promise<T>, ms: number, deps: any[] = []): [T | null, string | null, () => void] {
  const [data, setData] = useState<T | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const fnRef = useRef(fn);
  fnRef.current = fn;
  const load = () => fnRef.current().then((d) => { setData(d); setErr(null); }).catch((e) => setErr(e.message));
  useEffect(() => {
    load();
    const id = setInterval(load, ms);
    return () => clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return [data, err, load];
}

export type Project = { id: string; org_id: string; name: string; pinned_suite: string };
export type Model = { id: string; name: string; status: string; params_b: number; is_adapter: boolean; license: string; base_id: string | null; error: string | null };
export type Dataset = { id: string; name: string; version: number; format: string; rows: number; avg_tokens: number; content_hash: string };
export type Run = { id: string; project_id: string; type: string; name: string; status: string; status_detail: string | null; gpu_type: string; gpu_count: number; output_model_id: string | null; parent_run_id: string | null; created_at: string; started_at: string | null; finished_at: string | null; manifest?: any; spec?: any };
export type Deployment = { id: string; name: string; model_id: string; status: string; gpu_type: string; min_replicas: number; max_replicas: number };
export type Meta = { gpus: Record<string, { vram: number; usd_hr: number }>; suites: Record<string, { tasks: string[] }>; methods: string[]; presets: Record<string, any>; dataset_formats: string[]; runner_mode: string; executor: string };
