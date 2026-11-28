"use client";
import { FormEvent, useState } from "react";
import { useRouter } from "next/navigation";
import { api, token } from "@/lib/api";
import { ErrorNote } from "@/components/ui";

export default function Login() {
  const router = useRouter();
  const [mode, setMode] = useState<"login" | "register">("login");
  const [f, setF] = useState({ email: "", password: "", name: "", plan: "academic" });
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true); setErr(null);
    try {
      const r = await api(`/api/v1/auth/${mode}`, { body: mode === "login" ? { email: f.email, password: f.password } : f });
      token.set(r.token);
      router.push("/");
    } catch (e: any) {
      setErr(e.message);
    } finally { setBusy(false); }
  }

  return (
    <div className="grid min-h-screen place-items-center px-4">
      <form onSubmit={submit} className="card w-full max-w-sm space-y-4 p-6">
        <div>
          <div className="mb-3 grid h-9 w-9 place-items-center rounded-lg bg-brand-600 text-white">O</div>
          <h1 className="text-xl font-semibold">{mode === "login" ? "Sign in to OpenLab" : "Create your lab"}</h1>
          <p className="text-sm text-slate-500">Benchmark, fine-tune and serve open-source models.</p>
        </div>
        {mode === "register" && (
          <>
            <div><label className="label">Name</label><input className="input" value={f.name} onChange={(e) => setF({ ...f, name: e.target.value })} /></div>
            <div>
              <label className="label">I am a</label>
              <select className="input" value={f.plan} onChange={(e) => setF({ ...f, plan: e.target.value })}>
                <option value="academic">College / academic researcher</option>
                <option value="enterprise">Enterprise ML team</option>
              </select>
            </div>
          </>
        )}
        <div><label className="label">Email</label><input className="input" type="email" required value={f.email} onChange={(e) => setF({ ...f, email: e.target.value })} /></div>
        <div><label className="label">Password</label><input className="input" type="password" minLength={8} required value={f.password} onChange={(e) => setF({ ...f, password: e.target.value })} /></div>
        <ErrorNote msg={err} />
        <button className="btn w-full" disabled={busy}>{busy ? "…" : mode === "login" ? "Sign in" : "Create account"}</button>
        <button type="button" className="w-full text-center text-sm text-brand-600 hover:underline" onClick={() => setMode(mode === "login" ? "register" : "login")}>
          {mode === "login" ? "New here? Create an account" : "Have an account? Sign in"}
        </button>
      </form>
    </div>
  );
}
