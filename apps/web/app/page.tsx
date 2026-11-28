"use client";
import Link from "next/link";
import { FormEvent, useState } from "react";
import { api, usePoll, Project } from "@/lib/api";
import { Empty, ErrorNote, Shell } from "@/components/ui";

export default function Home() {
  const [projects, err, reload] = usePoll<Project[]>(() => api("/api/v1/projects"), 10000);
  const [name, setName] = useState("");
  const [cErr, setCErr] = useState<string | null>(null);

  async function create(e: FormEvent) {
    e.preventDefault();
    setCErr(null);
    try { await api("/api/v1/projects", { body: { name } }); setName(""); reload(); } catch (e: any) { setCErr(e.message); }
  }

  return (
    <Shell>
      <div className="mb-6 flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold">Projects</h1>
          <p className="text-sm text-slate-500">Each project holds models, datasets, runs and endpoints.</p>
        </div>
        <form onSubmit={create} className="flex gap-2">
          <input className="input w-56" placeholder="New project name" required value={name} onChange={(e) => setName(e.target.value)} />
          <button className="btn">Create</button>
        </form>
      </div>
      <ErrorNote msg={err || cErr} />
      <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {projects?.map((p) => (
          <Link key={p.id} href={`/projects/${p.id}`} className="card p-4 transition hover:border-brand-500">
            <div className="font-medium">{p.name}</div>
            <div className="mt-1 text-xs text-slate-500">Pinned suite: {p.pinned_suite}</div>
          </Link>
        ))}
      </div>
      {projects?.length === 0 && <div className="card"><Empty>No projects yet. Create one to import your first model.</Empty></div>}
    </Shell>
  );
}
