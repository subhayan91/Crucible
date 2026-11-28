"use client";
import { FormEvent, useState } from "react";
import { api, ApiError, usePoll, Model, Dataset } from "@/lib/api";
import { Badge, Empty, ErrorNote, Modal } from "@/components/ui";

export function ModelsTab({ pid }: { pid: string }) {
  const [models, err, reload] = usePoll<Model[]>(() => api(`/api/v1/projects/${pid}/models`), 3000, [pid]);
  const [open, setOpen] = useState(false);
  const [repo, setRepo] = useState("");
  const [accept, setAccept] = useState(false);
  const [gated, setGated] = useState<string | null>(null);
  const [e, setE] = useState<string | null>(null);

  async function submit(ev: FormEvent) {
    ev.preventDefault(); setE(null);
    try {
      await api(`/api/v1/projects/${pid}/models/import`, { body: { hf_repo: repo, accept_license: accept } });
      setOpen(false); setRepo(""); setAccept(false); setGated(null); reload();
    } catch (x: any) {
      if (x instanceof ApiError && x.status === 451) setGated(x.detail.license);
      else setE(x.message);
    }
  }

  return (
    <div>
      <div className="mb-3 flex items-center justify-between">
        <p className="text-sm text-slate-500">Models are mirrored from Hugging Face into platform storage once, then reused by every job.</p>
        <button className="btn" onClick={() => setOpen(true)}>Import from Hugging Face</button>
      </div>
      <ErrorNote msg={err} />
      <div className="card overflow-x-auto">
        <table className="w-full">
          <thead><tr><th>Name</th><th>Type</th><th>Params</th><th>License</th><th>Status</th></tr></thead>
          <tbody className="divide-y divide-slate-100">
            {models?.map((m) => (
              <tr key={m.id}>
                <td className="font-medium">{m.name}<div className="font-mono text-xs font-normal text-slate-400">{m.id}</div></td>
                <td>{m.is_adapter ? "LoRA adapter" : "Full model"}</td>
                <td>{m.params_b}B</td>
                <td>{m.license}</td>
                <td><Badge status={m.status} />{m.error && <div className="text-xs text-red-600">{m.error}</div>}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {models?.length === 0 && <Empty>No models yet. Import one to get started, e.g. <code>Qwen/Qwen2.5-7B-Instruct</code>.</Empty>}
      </div>
      {open && (
        <Modal title="Import model" onClose={() => setOpen(false)}>
          <form onSubmit={submit} className="space-y-4">
            <div><label className="label">Hugging Face repo</label>
              <input className="input" required placeholder="org/model-name" value={repo} onChange={(e) => { setRepo(e.target.value); setGated(null); }} /></div>
            {gated && (
              <label className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm">
                <input type="checkbox" className="mt-0.5" checked={accept} onChange={(e) => setAccept(e.target.checked)} />
                <span>This model is released under the <b>{gated}</b> community license. I have read and accept its terms. (Recorded in the audit log.)</span>
              </label>
            )}
            <ErrorNote msg={e} />
            <button className="btn" disabled={!!gated && !accept}>Import</button>
          </form>
        </Modal>
      )}
    </div>
  );
}

export function DatasetsTab({ pid, formats }: { pid: string; formats: string[] }) {
  const [rows, err, reload] = usePoll<Dataset[]>(() => api(`/api/v1/projects/${pid}/datasets`), 5000, [pid]);
  const [open, setOpen] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [fmt, setFmt] = useState("alpaca");
  const [e, setE] = useState<string | null>(null);
  const [preview, setPreview] = useState<any[] | null>(null);

  async function submit(ev: FormEvent) {
    ev.preventDefault(); setE(null);
    if (!file) return;
    const fd = new FormData();
    fd.append("name", name || file.name.replace(/\.jsonl?$/, ""));
    fd.append("format", fmt);
    fd.append("file", file);
    try { await api(`/api/v1/projects/${pid}/datasets`, { form: fd }); setOpen(false); setFile(null); setName(""); reload(); }
    catch (x: any) { setE(x.message); }
  }

  return (
    <div>
      <div className="mb-3 flex items-center justify-between">
        <p className="text-sm text-slate-500">Versions are immutable and content-hashed. Uploading changed data creates a new version.</p>
        <button className="btn" onClick={() => setOpen(true)}>Upload dataset</button>
      </div>
      <ErrorNote msg={err} />
      <div className="card overflow-x-auto">
        <table className="w-full">
          <thead><tr><th>Name</th><th>Version</th><th>Format</th><th>Rows</th><th>~Tokens/row</th><th>Hash</th><th></th></tr></thead>
          <tbody className="divide-y divide-slate-100">
            {rows?.map((d) => (
              <tr key={d.id}>
                <td className="font-medium">{d.name}</td><td>v{d.version}</td><td>{d.format}</td>
                <td>{d.rows.toLocaleString()}</td><td>{d.avg_tokens}</td>
                <td className="font-mono text-xs text-slate-400">{d.content_hash.slice(0, 10)}</td>
                <td><button className="btn-ghost" onClick={async () => setPreview((await api(`/api/v1/datasets/${d.id}/preview?n=5`)).rows)}>Preview</button></td>
              </tr>
            ))}
          </tbody>
        </table>
        {rows?.length === 0 && <Empty>No datasets yet. Upload a JSONL file.</Empty>}
      </div>
      {preview && (
        <Modal title="First rows" onClose={() => setPreview(null)}>
          <pre className="max-h-96 overflow-auto rounded-lg bg-slate-900 p-3 text-xs text-slate-100">{preview.map((r) => JSON.stringify(r)).join("\n")}</pre>
        </Modal>
      )}
      {open && (
        <Modal title="Upload dataset" onClose={() => setOpen(false)}>
          <form onSubmit={submit} className="space-y-4">
            <div><label className="label">JSONL file</label><input className="input" type="file" accept=".jsonl,.json" required onChange={(e) => setFile(e.target.files?.[0] || null)} /></div>
            <div><label className="label">Name</label><input className="input" placeholder="defaults to file name" value={name} onChange={(e) => setName(e.target.value)} /></div>
            <div><label className="label">Format</label>
              <select className="input" value={fmt} onChange={(e) => setFmt(e.target.value)}>{formats.map((f) => <option key={f}>{f}</option>)}</select>
              <p className="mt-1 text-xs text-slate-500">
                {{ alpaca: '{"instruction": …, "output": …}', chat: '{"messages": [{"role": "user", "content": …}, …]}', preference: '{"prompt": …, "chosen": …, "rejected": …}', completion: '{"text": …}' }[fmt]}
              </p></div>
            <ErrorNote msg={e} />
            <button className="btn">Upload & validate</button>
          </form>
        </Modal>
      )}
    </div>
  );
}

export function LeaderboardTab({ pid, suites, pinned }: { pid: string; suites: string[]; pinned: string }) {
  const [suite, setSuite] = useState(pinned);
  const [lb, err] = usePoll<any>(() => api(`/api/v1/projects/${pid}/leaderboard?suite=${suite}`), 4000, [pid, suite]);
  const best: Record<string, number> = {};
  lb?.rows.forEach((r: any) => Object.entries(r.scores).forEach(([t, v]: any) => { best[t] = Math.max(best[t] ?? 0, v); }));

  return (
    <div>
      <div className="mb-3 flex items-center justify-between">
        <p className="text-sm text-slate-500">Scores use identical pinned eval settings. Rows with mixed settings are flagged.</p>
        <select className="input w-48" value={suite} onChange={(e) => setSuite(e.target.value)}>{suites.map((s) => <option key={s}>{s}</option>)}</select>
      </div>
      <ErrorNote msg={err} />
      <div className="card overflow-x-auto">
        <table className="w-full">
          <thead><tr><th>Model</th>{lb?.tasks.map((t: string) => <th key={t}>{t}</th>)}<th>Avg</th></tr></thead>
          <tbody className="divide-y divide-slate-100">
            {lb?.rows.map((r: any) => (
              <tr key={r.model_id}>
                <td className="font-medium">{r.name}
                  {r.is_adapter && <span className="ml-2 rounded bg-brand-50 px-1.5 py-0.5 text-xs text-brand-700">fine-tuned</span>}
                  {!r.complete && <span className="ml-2 text-xs text-amber-600" title="Missing some tasks in this suite">incomplete</span>}
                  {!r.comparable && <span className="ml-2 text-xs text-red-600" title="Tasks were scored with different eval settings">mixed settings</span>}
                </td>
                {lb.tasks.map((t: string) => (
                  <td key={t} className={r.scores[t] !== undefined && r.scores[t] === best[t] ? "font-semibold text-emerald-700" : ""}>
                    {r.scores[t] !== undefined ? r.scores[t].toFixed(3) : "–"}
                  </td>
                ))}
                <td className="font-semibold">{r.avg?.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {lb?.rows.length === 0 && <Empty>No results yet. Run a benchmark from the Runs tab.</Empty>}
      </div>
    </div>
  );
}
