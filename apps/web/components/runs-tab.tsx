"use client";
import Link from "next/link";
import { FormEvent, useEffect, useState } from "react";
import { api, usePoll, Run, Model, Dataset, Meta } from "@/lib/api";
import { ago, Badge, Empty, ErrorNote, Modal } from "@/components/ui";

export function RunsTab({ pid, meta }: { pid: string; meta: Meta }) {
  const [runs, err, reload] = usePoll<Run[]>(() => api(`/api/v1/projects/${pid}/runs`), 2000, [pid]);
  const [wizard, setWizard] = useState<"ft" | "eval" | null>(null);
  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <p className="text-sm text-slate-500">Every run records a manifest (model, dataset hash, config, seed) so it can be reproduced.</p>
        <div className="flex gap-2">
          <button className="btn-ghost" onClick={() => setWizard("eval")}>New benchmark</button>
          <button className="btn" onClick={() => setWizard("ft")}>New fine-tune</button>
        </div>
      </div>
      <ErrorNote msg={err} />
      <div className="card overflow-x-auto">
        <table className="w-full">
          <thead><tr><th>Run</th><th>Type</th><th>GPU</th><th>Status</th><th>Created</th></tr></thead>
          <tbody className="divide-y divide-slate-100">
            {runs?.map((r) => (
              <tr key={r.id}>
                <td><Link className="font-medium text-brand-600 hover:underline" href={`/runs/${r.id}`}>{r.name || r.id}</Link>
                  <div className="font-mono text-xs text-slate-400">{r.id}{r.parent_run_id && " · auto"}</div></td>
                <td>{r.type}</td><td>{r.gpu_count}× {r.gpu_type}</td>
                <td><Badge status={r.status} />{r.status_detail && r.status !== "SUCCEEDED" && <div className="text-xs text-slate-500">{r.status_detail}</div>}</td>
                <td className="text-slate-500">{ago(r.created_at)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {runs?.length === 0 && <Empty>No runs yet. Start with a benchmark of your base model, then fine-tune.</Empty>}
      </div>
      {wizard === "ft" && <FineTuneWizard pid={pid} meta={meta} onClose={() => { setWizard(null); reload(); }} />}
      {wizard === "eval" && <EvalWizard pid={pid} meta={meta} onClose={() => { setWizard(null); reload(); }} />}
    </div>
  );
}

function EvalWizard({ pid, meta, onClose }: { pid: string; meta: Meta; onClose: () => void }) {
  const [models] = usePoll<Model[]>(() => api(`/api/v1/projects/${pid}/models`), 5000, [pid]);
  const [sel, setSel] = useState<string[]>([]);
  const [suite, setSuite] = useState("core-v1");
  const [gpu, setGpu] = useState("A100-80GB");
  const [e, setE] = useState<string | null>(null);
  const ready = models?.filter((m) => m.status === "READY") ?? [];

  async function submit(ev: FormEvent) {
    ev.preventDefault(); setE(null);
    try { await api(`/api/v1/projects/${pid}/runs`, { body: { type: "eval", model_ids: sel, suite, gpu_type: gpu } }); onClose(); }
    catch (x: any) { setE(x.message); }
  }
  return (
    <Modal title="New benchmark" onClose={onClose}>
      <form onSubmit={submit} className="space-y-4">
        <div><label className="label">Models to compare</label>
          <div className="space-y-1.5">
            {ready.map((m) => (
              <label key={m.id} className="flex items-center gap-2 text-sm">
                <input type="checkbox" checked={sel.includes(m.id)} onChange={(e) => setSel(e.target.checked ? [...sel, m.id] : sel.filter((x) => x !== m.id))} /> {m.name}
              </label>))}
            {ready.length === 0 && <p className="text-sm text-slate-500">No ready models. Import one first.</p>}
          </div></div>
        <div className="grid grid-cols-2 gap-3">
          <div><label className="label">Suite</label>
            <select className="input" value={suite} onChange={(e) => setSuite(e.target.value)}>{Object.keys(meta.suites).map((s) => <option key={s}>{s}</option>)}</select>
            <p className="mt-1 text-xs text-slate-500">{meta.suites[suite].tasks.join(", ")}</p></div>
          <div><label className="label">GPU</label>
            <select className="input" value={gpu} onChange={(e) => setGpu(e.target.value)}>{Object.keys(meta.gpus).map((g) => <option key={g}>{g}</option>)}</select></div>
        </div>
        <p className="text-xs text-slate-500">Results already computed with identical settings are reused, which costs no GPU time.</p>
        <ErrorNote msg={e} />
        <button className="btn" disabled={sel.length === 0}>Run benchmark</button>
      </form>
    </Modal>
  );
}

function FineTuneWizard({ pid, meta, onClose }: { pid: string; meta: Meta; onClose: () => void }) {
  const [models] = usePoll<Model[]>(() => api(`/api/v1/projects/${pid}/models`), 5000, [pid]);
  const [datasets] = usePoll<Dataset[]>(() => api(`/api/v1/projects/${pid}/datasets`), 5000, [pid]);
  const bases = models?.filter((m) => m.status === "READY" && !m.is_adapter) ?? [];
  const [f, setF] = useState({ base: "", ds: "", method: "qlora", preset: "balanced", gpu: "A100-80GB", gpus: 1, auto: true, epochs: "", lr: "" });
  const [est, setEst] = useState<any>(null);
  const [e, setE] = useState<string | null>(null);

  useEffect(() => { if (!f.base && bases[0]) setF((x) => ({ ...x, base: bases[0].id })); }, [bases, f.base]);
  useEffect(() => { if (!f.ds && datasets?.[0]) setF((x) => ({ ...x, ds: datasets[0].id })); }, [datasets, f.ds]);

  const overrides = () => ({ ...(f.epochs ? { num_epochs: +f.epochs } : {}), ...(f.lr ? { learning_rate: +f.lr } : {}) });

  // Live VRAM-fit and cost estimate: catches impossible jobs before they take a GPU slot.
  useEffect(() => {
    if (!f.base || !f.ds) return;
    const t = setTimeout(() => {
      api(`/api/v1/projects/${pid}/estimate`, { body: { base_model_id: f.base, dataset_id: f.ds, method: f.method, preset: f.preset, gpu_type: f.gpu, gpu_count: f.gpus, overrides: overrides() } })
        .then(setEst).catch(() => setEst(null));
    }, 250);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [f, pid]);

  async function submit(ev: FormEvent) {
    ev.preventDefault(); setE(null);
    try {
      await api(`/api/v1/projects/${pid}/runs`, { body: { type: "finetune", base_model_id: f.base, dataset_id: f.ds, method: f.method, preset: f.preset, gpu_type: f.gpu, gpu_count: f.gpus, auto_eval: f.auto, overrides: overrides() } });
      onClose();
    } catch (x: any) { setE(x.message); }
  }
  const sel = (k: keyof typeof f) => (ev: any) => setF({ ...f, [k]: k === "gpus" ? +ev.target.value : ev.target.value });

  return (
    <Modal title="New fine-tune" onClose={onClose}>
      <form onSubmit={submit} className="space-y-4">
        <div className="grid grid-cols-2 gap-3">
          <div><label className="label">Base model</label>
            <select className="input" value={f.base} onChange={sel("base")}>{bases.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}</select></div>
          <div><label className="label">Dataset</label>
            <select className="input" value={f.ds} onChange={sel("ds")}>{datasets?.map((d) => <option key={d.id} value={d.id}>{d.name} v{d.version} ({d.format})</option>)}</select></div>
          <div><label className="label">Method</label>
            <select className="input" value={f.method} onChange={sel("method")}>{meta.methods.map((m) => <option key={m}>{m}</option>)}</select></div>
          <div><label className="label">Preset</label>
            <select className="input" value={f.preset} onChange={sel("preset")}>{Object.keys(meta.presets).map((p) => <option key={p}>{p}</option>)}</select></div>
          <div><label className="label">GPU</label>
            <select className="input" value={f.gpu} onChange={sel("gpu")}>{Object.entries(meta.gpus).map(([g, v]) => <option key={g} value={g}>{g} ({v.vram} GB)</option>)}</select></div>
          <div><label className="label">GPU count</label>
            <input className="input" type="number" min={1} max={16} value={f.gpus} onChange={sel("gpus")} /></div>
          <div><label className="label">Epochs (optional)</label><input className="input" placeholder={String(meta.presets[f.preset].num_epochs)} value={f.epochs} onChange={sel("epochs")} /></div>
          <div><label className="label">Learning rate (optional)</label><input className="input" placeholder={String(meta.presets[f.preset].learning_rate)} value={f.lr} onChange={sel("lr")} /></div>
        </div>
        <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={f.auto} onChange={(e) => setF({ ...f, auto: e.target.checked })} /> Benchmark the result against the base model when training finishes</label>
        {est && (
          <div className={`rounded-lg border p-3 text-sm ${est.fits ? "border-emerald-200 bg-emerald-50" : "border-red-200 bg-red-50"}`}>
            <div className="font-medium">{est.fits ? "Fits in GPU memory" : "Will not fit"}: ~{est.vram_per_gpu_gb} GB needed of {est.gpu_vram_gb} GB per GPU</div>
            <div className="text-slate-600">Estimated {est.est_hours} h · ~${est.est_cost_usd} at indicative cloud rates (rough heuristic)</div>
            {est.suggestion && <div className="mt-1 text-red-700">{est.suggestion}</div>}
          </div>
        )}
        <ErrorNote msg={e} />
        <button className="btn" disabled={!f.base || !f.ds || (est && !est.fits)}>Start fine-tune</button>
      </form>
    </Modal>
  );
}
