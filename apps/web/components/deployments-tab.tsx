"use client";
import { FormEvent, useRef, useState } from "react";
import { api, API_URL, usePoll, Deployment, Model, Meta } from "@/lib/api";
import { Badge, Empty, ErrorNote, Modal } from "@/components/ui";

export function DeploymentsTab({ pid, meta }: { pid: string; meta: Meta }) {
  const [deps, err, reload] = usePoll<Deployment[]>(() => api(`/api/v1/projects/${pid}/deployments`), 2500, [pid]);
  const [models] = usePoll<Model[]>(() => api(`/api/v1/projects/${pid}/models`), 10000, [pid]);
  const [open, setOpen] = useState(false);
  const [chat, setChat] = useState<Deployment | null>(null);
  const [key, setKey] = useState<string | null>(null);
  const [e, setE] = useState<string | null>(null);
  const [f, setF] = useState({ model: "", name: "", gpu: "L40S", min: 0, max: 1 });
  const ready = models?.filter((m) => m.status === "READY") ?? [];

  async function create(ev: FormEvent) {
    ev.preventDefault(); setE(null);
    try {
      await api(`/api/v1/projects/${pid}/deployments`, { body: { model_id: f.model || ready[0]?.id, name: f.name, gpu_type: f.gpu, min_replicas: f.min, max_replicas: f.max } });
      setOpen(false); reload();
    } catch (x: any) { setE(x.message); }
  }

  return (
    <div>
      <div className="mb-3 flex items-center justify-between">
        <p className="text-sm text-slate-500">OpenAI-compatible endpoints. Set min replicas to 0 to scale to zero when idle.</p>
        <button className="btn" onClick={() => setOpen(true)} disabled={ready.length === 0}>New deployment</button>
      </div>
      <ErrorNote msg={err} />
      <div className="card overflow-x-auto">
        <table className="w-full">
          <thead><tr><th>Name</th><th>Model</th><th>GPU</th><th>Replicas</th><th>Status</th><th></th></tr></thead>
          <tbody className="divide-y divide-slate-100">
            {deps?.map((d) => (
              <tr key={d.id}>
                <td className="font-medium">{d.name}</td>
                <td>{models?.find((m) => m.id === d.model_id)?.name ?? d.model_id}</td>
                <td>{d.gpu_type}</td><td>{d.min_replicas}–{d.max_replicas}</td><td><Badge status={d.status} /></td>
                <td className="space-x-2 whitespace-nowrap text-right">
                  <button className="btn-ghost" disabled={d.status !== "RUNNING"} onClick={() => setChat(d)}>Playground</button>
                  <button className="btn-ghost" onClick={async () => setKey((await api(`/api/v1/deployments/${d.id}/keys`, { method: "POST" })).key)}>API key</button>
                  <button className="btn-ghost" onClick={async () => { await api(`/api/v1/deployments/${d.id}`, { method: "DELETE" }); reload(); }}>Delete</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {deps?.length === 0 && <Empty>Nothing deployed. Deploy a base model or your fine-tuned adapter.</Empty>}
      </div>

      {open && (
        <Modal title="New deployment" onClose={() => setOpen(false)}>
          <form onSubmit={create} className="space-y-4">
            <div><label className="label">Model</label>
              <select className="input" value={f.model} onChange={(e) => setF({ ...f, model: e.target.value })}>{ready.map((m) => <option key={m.id} value={m.id}>{m.name}{m.is_adapter ? " (adapter)" : ""}</option>)}</select></div>
            <div><label className="label">Endpoint name</label>
              <input className="input" required pattern="[a-z0-9][a-z0-9\-]{1,40}" placeholder="my-model" value={f.name} onChange={(e) => setF({ ...f, name: e.target.value })} /></div>
            <div className="grid grid-cols-3 gap-3">
              <div><label className="label">GPU</label>
                <select className="input" value={f.gpu} onChange={(e) => setF({ ...f, gpu: e.target.value })}>{Object.keys(meta.gpus).map((g) => <option key={g}>{g}</option>)}</select></div>
              <div><label className="label">Min replicas</label><input className="input" type="number" min={0} max={8} value={f.min} onChange={(e) => setF({ ...f, min: +e.target.value })} /></div>
              <div><label className="label">Max replicas</label><input className="input" type="number" min={1} max={8} value={f.max} onChange={(e) => setF({ ...f, max: +e.target.value })} /></div>
            </div>
            <ErrorNote msg={e} />
            <button className="btn">Deploy</button>
          </form>
        </Modal>
      )}
      {key && (
        <Modal title="API key" onClose={() => setKey(null)}>
          <p className="mb-2 text-sm text-slate-600">Copy it now. It cannot be shown again.</p>
          <code className="block break-all rounded-lg bg-slate-900 p-3 text-xs text-slate-100">{key}</code>
          <p className="mt-3 text-xs text-slate-500">Use with any OpenAI client: <code>base_url={API_URL}/v1</code></p>
        </Modal>
      )}
      {chat && <Playground dep={chat} onClose={() => setChat(null)} />}
    </div>
  );
}

function Playground({ dep, onClose }: { dep: Deployment; onClose: () => void }) {
  const [msgs, setMsgs] = useState<{ role: string; content: string }[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [e, setE] = useState<string | null>(null);
  const end = useRef<HTMLDivElement>(null);

  async function send(ev: FormEvent) {
    ev.preventDefault();
    if (!input.trim()) return;
    const next = [...msgs, { role: "user", content: input }];
    setMsgs(next); setInput(""); setBusy(true); setE(null);
    try {
      const r = await api(`/api/v1/deployments/${dep.id}/chat`, { body: { messages: next } });
      setMsgs([...next, r.choices[0].message]);
    } catch (x: any) { setE(x.message); } finally { setBusy(false); setTimeout(() => end.current?.scrollIntoView(), 50); }
  }
  return (
    <Modal title={`Playground · ${dep.name}`} onClose={onClose}>
      <div className="mb-3 h-72 space-y-2 overflow-y-auto rounded-lg border border-slate-200 bg-slate-50 p-3">
        {msgs.length === 0 && <p className="text-sm text-slate-400">Say something to the model.</p>}
        {msgs.map((m, i) => (
          <div key={i} className={`max-w-[85%] rounded-lg px-3 py-2 text-sm ${m.role === "user" ? "ml-auto bg-brand-600 text-white" : "bg-white ring-1 ring-slate-200"}`}>{m.content}</div>
        ))}
        <div ref={end} />
      </div>
      <ErrorNote msg={e} />
      <form onSubmit={send} className="mt-2 flex gap-2">
        <input className="input" placeholder="Message…" value={input} onChange={(e) => setInput(e.target.value)} autoFocus />
        <button className="btn" disabled={busy}>{busy ? "…" : "Send"}</button>
      </form>
    </Modal>
  );
}
