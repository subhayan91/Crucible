"""`openlab` command line. Mirrors the SDK; every command is one REST call."""

import argparse
import getpass
import json
import sys

from . import client as c


def _proj(args):
    return c.project(args.project)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="openlab")
    ap.add_argument("--url", help="API base URL (default: saved login, $OPENLAB_URL, or http://localhost:8000)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("login"); s.add_argument("email"); s.add_argument("--register", action="store_true")
    sub.add_parser("projects")
    s = sub.add_parser("project-create"); s.add_argument("name")

    def p_arg(sp):
        sp.add_argument("-p", "--project", required=True, help="project name or id")
        return sp

    s = p_arg(sub.add_parser("model-import")); s.add_argument("repo"); s.add_argument("--accept-license", action="store_true")
    p_arg(sub.add_parser("models"))
    s = p_arg(sub.add_parser("dataset-upload")); s.add_argument("path"); s.add_argument("--name"); s.add_argument("--format", default="alpaca")
    p_arg(sub.add_parser("datasets"))
    s = p_arg(sub.add_parser("eval")); s.add_argument("models", nargs="+"); s.add_argument("--suite"); s.add_argument("--gpu", default="A100-80GB")
    s = p_arg(sub.add_parser("finetune"))
    s.add_argument("--base", required=True); s.add_argument("--dataset", required=True)
    s.add_argument("--method", default="qlora"); s.add_argument("--gpu", default="A100-80GB"); s.add_argument("--gpus", type=int, default=1)
    s.add_argument("--preset", default="balanced"); s.add_argument("--no-auto-eval", action="store_true")
    s.add_argument("--set", action="append", default=[], metavar="KEY=VAL", help="hyperparameter override, e.g. num_epochs=2")
    p_arg(sub.add_parser("runs"))
    s = sub.add_parser("logs"); s.add_argument("run_id"); s.add_argument("-f", "--follow", action="store_true")
    s = sub.add_parser("cancel"); s.add_argument("run_id")
    s = p_arg(sub.add_parser("leaderboard")); s.add_argument("--suite")
    s = p_arg(sub.add_parser("deploy")); s.add_argument("model"); s.add_argument("--name", required=True); s.add_argument("--gpu", default="L40S")

    args = ap.parse_args(argv)
    try:
        return _run(args)
    except c.OpenLabError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


def _resolve_model(p: c.Project, ref: str) -> str:
    for m in p.models.list():
        if ref in (m.id, m.name):
            return m.id
    raise c.OpenLabError(f"model {ref!r} not found")


def _resolve_dataset(p: c.Project, ref: str) -> str:
    cands = [d for d in p.datasets.list() if ref in (d.id, d.data["name"])]
    if not cands:
        raise c.OpenLabError(f"dataset {ref!r} not found")
    return max(cands, key=lambda d: d.data["version"]).id  # by name => latest version


def _run(a) -> int:
    if a.url:
        c._client = c.Client(url=a.url)
    if a.cmd == "login":
        pw = getpass.getpass("Password: ")
        cl = c._default()
        u = cl.register(a.email, pw) if a.register else cl.login(a.email, pw)
        print(f"Logged in as {u['email']} ({cl.url})")
    elif a.cmd == "projects":
        for p in c._default().request("GET", "/api/v1/projects"):
            print(f"{p['id']}  {p['name']}")
    elif a.cmd == "project-create":
        print(c.project(a.name, create=True).id)
    elif a.cmd == "model-import":
        print(_proj(a).models.import_hf(a.repo, accept_license=a.accept_license))
    elif a.cmd == "models":
        for m in _proj(a).models.list():
            print(f"{m.id}  {m.status:<8} {'adapter' if m.data['is_adapter'] else 'full   '}  {m.name}")
    elif a.cmd == "dataset-upload":
        print(_proj(a).datasets.upload(a.path, a.name, a.format))
    elif a.cmd == "datasets":
        for d in _proj(a).datasets.list():
            print(d.id, d)
    elif a.cmd == "eval":
        p = _proj(a)
        r = p.eval([_resolve_model(p, m) for m in a.models], suite=a.suite, gpu=a.gpu)
        print(r)
    elif a.cmd == "finetune":
        p = _proj(a)
        ov = {k: json.loads(v) for k, v in (kv.split("=", 1) for kv in a.set)}
        print(p.finetune(_resolve_model(p, a.base), _resolve_dataset(p, a.dataset), a.method, a.gpu, a.gpus,
                         a.preset, ov, auto_eval=not a.no_auto_eval))
    elif a.cmd == "runs":
        for r in _proj(a).runs():
            print(f"{r.id}  {r.data['type']:<8} {r.status:<10} {r.data['name']}")
    elif a.cmd == "logs":
        cl = c._default()
        run = c.Run(c.Project(cl, {"id": ""}), {"id": a.run_id})
        if a.follow:
            run.stream_logs()
        else:
            print(cl.request("GET", f"/api/v1/runs/{a.run_id}/logs")["text"], end="")
    elif a.cmd == "cancel":
        cl = c._default()
        print(cl.request("POST", f"/api/v1/runs/{a.run_id}/cancel")["status"])
    elif a.cmd == "leaderboard":
        print(_proj(a).leaderboard(a.suite))
    elif a.cmd == "deploy":
        p = _proj(a)
        d = p.deploy(_resolve_model(p, a.model), a.name, gpu=a.gpu)
        print(d)
        print("Create an API key with: POST /api/v1/deployments/%s/keys (or Deployment.create_key())" % d.id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
