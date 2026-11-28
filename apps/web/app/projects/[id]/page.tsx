"use client";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useState } from "react";
import { api, usePoll, Meta, Project } from "@/lib/api";
import { ErrorNote, Shell } from "@/components/ui";
import { DatasetsTab, LeaderboardTab, ModelsTab } from "@/components/assets-tabs";
import { RunsTab } from "@/components/runs-tab";
import { DeploymentsTab } from "@/components/deployments-tab";

const TABS = ["Models", "Datasets", "Runs", "Leaderboard", "Deployments"] as const;

export default function ProjectPage() {
  const { id } = useParams<{ id: string }>();
  const [tab, setTab] = useState<(typeof TABS)[number]>("Models");
  const [project, err] = usePoll<Project>(() => api(`/api/v1/projects/${id}`), 60000, [id]);
  const [meta] = usePoll<Meta>(() => api("/api/v1/meta"), 60000);
  const [usage] = usePoll<any>(() => (project ? api(`/api/v1/orgs/${project.org_id}/usage`) : Promise.resolve(null)), 5000, [project?.org_id]);

  return (
    <Shell>
      <Link href="/" className="text-sm text-slate-500 hover:text-slate-800">← Projects</Link>
      <div className="mb-5 mt-1 flex flex-wrap items-end justify-between gap-3">
        <h1 className="text-2xl font-semibold">{project?.name ?? "…"}</h1>
        {usage && (
          <div className="card px-3 py-2 text-xs text-slate-600">
            GPUs in use <b>{usage.gpus_in_use}/{usage.gpu_quota}</b> · {usage.month_gpu_hours.toFixed(2)} GPU-h this month
            {usage.monthly_gpu_hours_budget > 0 && <> of {usage.monthly_gpu_hours_budget}</>}
          </div>
        )}
      </div>
      <ErrorNote msg={err} />
      <nav className="mb-5 flex gap-1 border-b border-slate-200">
        {TABS.map((t) => (
          <button key={t} onClick={() => setTab(t)}
            className={`-mb-px border-b-2 px-3 py-2 text-sm font-medium ${tab === t ? "border-brand-600 text-brand-700" : "border-transparent text-slate-500 hover:text-slate-800"}`}>{t}</button>
        ))}
      </nav>
      {project && meta && (
        <>
          {tab === "Models" && <ModelsTab pid={id} />}
          {tab === "Datasets" && <DatasetsTab pid={id} formats={meta.dataset_formats} />}
          {tab === "Runs" && <RunsTab pid={id} meta={meta} />}
          {tab === "Leaderboard" && <LeaderboardTab pid={id} suites={Object.keys(meta.suites)} pinned={project.pinned_suite} />}
          {tab === "Deployments" && <DeploymentsTab pid={id} meta={meta} />}
        </>
      )}
    </Shell>
  );
}
