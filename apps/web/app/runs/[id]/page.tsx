"use client";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, usePoll, Run } from "@/lib/api";
import { Badge, ErrorNote, Shell } from "@/components/ui";

const DONE = ["SUCCEEDED", "FAILED", "CANCELLED"];

export default function RunPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const [run, err, reload] = usePoll<Run>(() => api(`/api/v1/runs/${id}`), 2000, [id]);
  const active = !!run && !DONE.includes(run.status);
  const [metrics] = usePoll<any[]>(() => api(`/api/v1/runs/${id}/metrics`), active ? 1500 : 60000, [id, active]);
  const [results] = usePoll<any[]>(() => api(`/api/v1/runs/${id}/results`), active ? 3000 : 60000, [id, active]);
  const [log, setLog] = useState("");
  const offset = useRef(0);
  const logEl = useRef<HTMLPreElement>(null);

  useEffect(() => { offset.current = 0; setLog(""); }, [id]);
  useEffect(() => {
    let stop = false;
    const pull = async () => {
      try {
        const r = await api(`/api/v1/runs/${id}/logs?offset=${offset.current}`);
        if (stop) return;
        if (r.text) { offset.current = r.offset; setLog((l) => (l + r.text).slice(-100000)); }
      } catch {}
    };
    pull();
    const t = setInterval(pull, 1500);
    return () => { stop = true; clearInterval(t); };
  }, [id]);
  useEffect(() => { logEl.current?.scrollTo(0, logEl.current.scrollHeight); }, [log]);

  async function act(path: string) {
    const r = await api(`/api/v1/runs/${id}/${path}`, { method: "POST" });
    if (path === "rerun") router.push(`/runs/${r.id}`); else reload();
  }

  const last = metrics?.[metrics.length - 1];
  const models: Record<string, any[]> = {};
  results?.forEach((r) => (models[r.model_id] ??= []).push(r));
  const m = run?.manifest;

  return (
    <Shell>
      <Link href={run ? `/projects/${run.project_id}` : "/"} className="text-sm text-slate-500 hover:text-slate-800">← Project</Link>
      <ErrorNote msg={err} />
      {run && (
        <>
          <div className="mb-5 mt-1 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h1 className="flex items-center gap-3 text-2xl font-semibold">{run.name || run.id} <Badge status={run.status} /></h1>
              <div className="font-mono text-xs text-slate-400">{run.id} · {run.gpu_count}× {run.gpu_type}</div>
              {run.status_detail && <div className="mt-1 text-sm text-slate-600">{run.status_detail}</div>}
            </div>
            <div className="flex gap-2">
              {active && <button className="btn-ghost" onClick={() => act("cancel")}>Cancel</button>}
              <button className="btn-ghost" onClick={() => act("rerun")}>Re-run</button>
            </div>
          </div>

          {run.type === "finetune" && (
            <div className="card mb-5 p-4">
              <div className="mb-2 flex items-baseline justify-between">
                <h2 className="font-medium">Training loss</h2>
                {last && <span className="text-xs text-slate-500">step {last.step} · loss {last.loss}{last.gpu_util != null && <> · GPU util {(last.gpu_util * 100).toFixed(0)}%</>}</span>}
              </div>
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={metrics ?? []}>
                    <CartesianGrid stroke="#e2e8f0" strokeDasharray="3 3" />
                    <XAxis dataKey="step" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} domain={["auto", "auto"]} />
                    <Tooltip />
                    <Line type="monotone" dataKey="loss" stroke="#4f46e5" dot={false} strokeWidth={2} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              {run.output_model_id && <div className="mt-2 text-sm">Output model: <span className="font-mono text-xs">{run.output_model_id}</span> · see the Leaderboard tab for its scores vs. the base model.</div>}
            </div>
          )}

          {run.type === "eval" && Object.keys(models).length > 0 && (
            <div className="card mb-5 overflow-x-auto">
              <table className="w-full">
                <thead><tr><th>Model</th><th>Task</th><th>Metric</th><th>Score</th><th>± stderr</th></tr></thead>
                <tbody className="divide-y divide-slate-100">
                  {Object.entries(models).flatMap(([mid, rs]) => rs.map((r, i) => (
                    <tr key={mid + r.task + r.metric + i}>
                      <td className="font-mono text-xs">{i === 0 ? mid : ""}</td><td>{r.task}</td><td>{r.metric}</td>
                      <td className="font-medium">{r.value.toFixed(4)}</td><td className="text-slate-500">{r.stderr?.toFixed(4) ?? "–"}</td>
                    </tr>)))}
                </tbody>
              </table>
            </div>
          )}

          <div className="mb-5">
            <h2 className="mb-2 font-medium">Logs</h2>
            <pre ref={logEl} className="h-64 overflow-auto rounded-xl bg-slate-900 p-3 text-xs leading-5 text-slate-100">{log || "Waiting for output…"}</pre>
          </div>

          {m && (
            <div className="card p-4">
              <h2 className="mb-2 font-medium">Reproducibility manifest</h2>
              <pre className="max-h-80 overflow-auto rounded-lg bg-slate-50 p-3 text-xs">{JSON.stringify(m, null, 2)}</pre>
            </div>
          )}
        </>
      )}
    </Shell>
  );
}
