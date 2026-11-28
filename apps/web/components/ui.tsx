"use client";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { ReactNode, useEffect } from "react";
import { token, usePoll, api, Meta } from "@/lib/api";

const COLORS: Record<string, string> = {
  SUCCEEDED: "bg-emerald-50 text-emerald-700 ring-emerald-200",
  READY: "bg-emerald-50 text-emerald-700 ring-emerald-200",
  RUNNING: "bg-blue-50 text-blue-700 ring-blue-200",
  QUEUED: "bg-amber-50 text-amber-700 ring-amber-200",
  PENDING: "bg-amber-50 text-amber-700 ring-amber-200",
  FAILED: "bg-red-50 text-red-700 ring-red-200",
  CANCELLED: "bg-slate-100 text-slate-600 ring-slate-200",
};

export function Badge({ status }: { status: string }) {
  const live = status === "RUNNING";
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-xs font-medium ring-1 ring-inset ${COLORS[status] || COLORS.CANCELLED}`}>
      {live && <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-blue-500" />}
      {status}
    </span>
  );
}

export function useAuthGuard() {
  const router = useRouter();
  useEffect(() => { if (!token.get()) router.replace("/login"); }, [router]);
}

export function Shell({ children }: { children: ReactNode }) {
  useAuthGuard();
  const router = useRouter();
  const [meta] = usePoll<Meta>(() => api("/api/v1/meta"), 60000);
  return (
    <div className="min-h-screen">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-5 py-3">
          <Link href="/" className="flex items-center gap-2 font-semibold">
            <span className="grid h-7 w-7 place-items-center rounded-lg bg-brand-600 text-sm text-white">O</span> OpenLab
          </Link>
          <div className="flex items-center gap-3">
            {meta?.runner_mode === "mock" && (
              <span title="Training and evals are simulated; no GPU is used. Set OPENLAB_RUNNER_MODE=real on a GPU cluster."
                className="rounded-full bg-amber-50 px-2.5 py-1 text-xs font-medium text-amber-800 ring-1 ring-amber-200">
                Demo mode: simulated runs
              </span>
            )}
            <button className="btn-ghost" onClick={() => { token.clear(); router.push("/login"); }}>Sign out</button>
          </div>
        </div>
      </header>
      <main className="mx-auto max-w-6xl px-5 py-6">{children}</main>
    </div>
  );
}

export function ErrorNote({ msg }: { msg: string | null }) {
  if (!msg) return null;
  return <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700">{msg}</div>;
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="px-4 py-10 text-center text-sm text-slate-500">{children}</div>;
}

export function Modal({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  useEffect(() => {
    const h = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, [onClose]);
  return (
    <div className="fixed inset-0 z-50 grid place-items-center bg-slate-900/40 p-4" onClick={onClose}>
      <div className="card max-h-[90vh] w-full max-w-xl overflow-y-auto p-5" onClick={(e) => e.stopPropagation()}>
        <div className="mb-4 flex items-center justify-between">
          <h2 className="text-lg font-semibold">{title}</h2>
          <button className="text-slate-400 hover:text-slate-700" onClick={onClose} aria-label="Close">✕</button>
        </div>
        {children}
      </div>
    </div>
  );
}

export const ago = (iso: string | null) => {
  if (!iso) return "-";
  const s = (Date.now() - new Date(iso + "Z").getTime()) / 1000;
  if (s < 60) return `${Math.max(0, Math.round(s))}s ago`;
  if (s < 3600) return `${Math.round(s / 60)}m ago`;
  if (s < 86400) return `${Math.round(s / 3600)}h ago`;
  return `${Math.round(s / 86400)}d ago`;
};
