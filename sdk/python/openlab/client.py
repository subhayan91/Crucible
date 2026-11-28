import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

from . import __version__

CONFIG_PATH = Path(os.environ.get("OPENLAB_CONFIG", Path.home() / ".openlab" / "config.json"))
TERMINAL = {"SUCCEEDED", "FAILED", "CANCELLED"}


class OpenLabError(Exception):
    pass


def _load() -> dict:
    try:
        return json.loads(CONFIG_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _save(cfg: dict) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg))
    CONFIG_PATH.chmod(0o600)  # holds a bearer token


class Client:
    def __init__(self, url: str | None = None, token: str | None = None):
        cfg = _load()
        self.url = (url or os.environ.get("OPENLAB_URL") or cfg.get("url") or "http://localhost:8000").rstrip("/")
        self.token = token or os.environ.get("OPENLAB_TOKEN") or cfg.get("token")
        self._http = httpx.Client(base_url=self.url, timeout=60)

    def request(self, method: str, path: str, **kw):
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        r = self._http.request(method, path, headers=headers, **kw)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise OpenLabError(f"{r.status_code}: {detail if isinstance(detail, str) else json.dumps(detail)}")
        return r.json() if r.content else None

    # ---- auth
    def login(self, email: str, password: str) -> dict:
        r = self.request("POST", "/api/v1/auth/login", json={"email": email, "password": password})
        self.token = r["token"]
        _save({"url": self.url, "token": self.token})
        return r["user"]

    def register(self, email: str, password: str, name: str = "", org_name: str | None = None) -> dict:
        r = self.request("POST", "/api/v1/auth/register",
                         json={"email": email, "password": password, "name": name, "org_name": org_name})
        self.token = r["token"]
        _save({"url": self.url, "token": self.token})
        return r["user"]


def _git_info() -> dict:
    """Best-effort provenance of the code the researcher is running from."""
    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True, timeout=5).stdout.strip()
    try:
        commit = git("rev-parse", "HEAD")
        if not commit:
            return {"sdk": __version__}
        return {"sdk": __version__, "git_commit": commit, "git_dirty": bool(git("status", "--porcelain")),
                "script": Path(sys.argv[0]).name if sys.argv and sys.argv[0] else None}
    except (OSError, subprocess.SubprocessError):
        return {"sdk": __version__}


class Model:
    def __init__(self, p: "Project", data: dict):
        self.p, self.data = p, data

    id = property(lambda s: s.data["id"])
    name = property(lambda s: s.data["name"])
    status = property(lambda s: s.data["status"])

    def refresh(self):
        self.data = self.p.c.request("GET", f"/api/v1/models/{self.id}")
        return self

    def wait_ready(self, timeout: float = 3600, poll: float = 1.0):
        end = time.time() + timeout
        while self.refresh().status == "PENDING":
            if time.time() > end:
                raise OpenLabError("Timed out waiting for model import")
            time.sleep(poll)
        if self.status != "READY":
            raise OpenLabError(f"Model import {self.status}: {self.data.get('error')}")
        return self

    def __repr__(self):
        return f"Model({self.name!r}, {self.status}, id={self.id})"


class Dataset:
    def __init__(self, p: "Project", data: dict):
        self.p, self.data = p, data

    id = property(lambda s: s.data["id"])

    def __repr__(self):
        d = self.data
        return f"Dataset({d['name']!r} v{d['version']}, {d['rows']} rows, {d['format']})"


class Run:
    def __init__(self, p: "Project", data: dict):
        self.p, self.data = p, data

    id = property(lambda s: s.data["id"])
    status = property(lambda s: s.data["status"])

    def refresh(self):
        self.data = self.p.c.request("GET", f"/api/v1/runs/{self.id}")
        return self

    def wait(self, timeout: float = 24 * 3600, poll: float = 2.0, verbose: bool = True):
        end, last = time.time() + timeout, None
        while self.refresh().status not in TERMINAL:
            if verbose and self.status != last:
                print(f"[{self.id}] {self.status} {self.data.get('status_detail') or ''}")
                last = self.status
            if time.time() > end:
                raise OpenLabError("Timed out waiting for run")
            time.sleep(poll)
        if verbose:
            print(f"[{self.id}] {self.status} {self.data.get('status_detail') or ''}")
        if self.status != "SUCCEEDED":
            raise OpenLabError(f"Run {self.id} {self.status}: {self.data.get('status_detail')}")
        return self

    def stream_logs(self, poll: float = 1.0):
        offset = 0
        while True:
            r = self.p.c.request("GET", f"/api/v1/runs/{self.id}/logs", params={"offset": offset})
            if r["text"]:
                print(r["text"], end="", flush=True)
            offset = r["offset"]
            if r["status"] in TERMINAL and not r["text"]:
                return self
            time.sleep(poll)

    def metrics(self) -> list[dict]:
        return self.p.c.request("GET", f"/api/v1/runs/{self.id}/metrics")

    def results(self) -> list[dict]:
        return self.p.c.request("GET", f"/api/v1/runs/{self.id}/results")

    def output_model(self) -> Model:
        self.refresh()
        if not self.data["output_model_id"]:
            raise OpenLabError("Run has no output model (yet)")
        return Model(self.p, self.p.c.request("GET", f"/api/v1/models/{self.data['output_model_id']}"))

    def cancel(self):
        self.data = self.p.c.request("POST", f"/api/v1/runs/{self.id}/cancel")
        return self

    def rerun(self) -> "Run":
        return Run(self.p, self.p.c.request("POST", f"/api/v1/runs/{self.id}/rerun"))

    def __repr__(self):
        return f"Run({self.data['type']}, {self.status}, id={self.id})"


class Leaderboard:
    def __init__(self, data: dict):
        self.suite, self.tasks, self.rows = data["suite"], data["tasks"], data["rows"]

    def to_pandas(self):
        import pandas as pd  # pip install openlab[pandas]

        return pd.DataFrame([{"model": r["name"], **r["scores"], "avg": r["avg"]} for r in self.rows])

    def __str__(self):
        w = max([len(r["name"]) for r in self.rows] + [5])
        head = f"{'model':<{w}}  " + "  ".join(f"{t[:10]:>10}" for t in self.tasks) + "       avg"
        lines = [head]
        for r in self.rows:
            cells = "  ".join(f"{r['scores'][t]:>10.3f}" if t in r["scores"] else f"{'-':>10}" for t in self.tasks)
            lines.append(f"{r['name']:<{w}}  {cells}  {r['avg'] if r['avg'] is not None else 0:>8.3f}")
        return "\n".join(lines)


class Deployment:
    def __init__(self, p: "Project", data: dict):
        self.p, self.data = p, data

    id = property(lambda s: s.data["id"])
    name = property(lambda s: s.data["name"])

    def wait_ready(self, timeout: float = 1800, poll: float = 2.0):
        end = time.time() + timeout
        while True:
            for d in self.p.c.request("GET", f"/api/v1/projects/{self.p.id}/deployments"):
                if d["id"] == self.id:
                    self.data = d
            if self.data["status"] == "RUNNING":
                return self
            if self.data["status"] in ("FAILED", "DELETED") or time.time() > end:
                raise OpenLabError(f"Deployment {self.data['status']}")
            time.sleep(poll)

    def create_key(self) -> str:
        return self.p.c.request("POST", f"/api/v1/deployments/{self.id}/keys")["key"]

    def openai_client(self):
        """An `openai.OpenAI` client pointed at this deployment (pip install openlab[openai])."""
        from openai import OpenAI

        return OpenAI(base_url=f"{self.p.c.url}/v1", api_key=self.create_key())

    def chat(self, prompt: str) -> str:
        r = self.p.c.request("POST", f"/api/v1/deployments/{self.id}/chat",
                             json={"messages": [{"role": "user", "content": prompt}]})
        return r["choices"][0]["message"]["content"]

    def delete(self):
        self.p.c.request("DELETE", f"/api/v1/deployments/{self.id}")

    def __repr__(self):
        return f"Deployment({self.name!r}, {self.data['status']}, id={self.id})"


def _id(x) -> str:
    return x if isinstance(x, str) else x.id


class _Models:
    def __init__(self, p): self.p = p

    def import_hf(self, repo: str, revision: str = "main", accept_license: bool = False, wait: bool = True) -> Model:
        m = Model(self.p, self.p.c.request("POST", f"/api/v1/projects/{self.p.id}/models/import",
                                           json={"hf_repo": repo, "revision": revision, "accept_license": accept_license}))
        return m.wait_ready() if wait else m

    def list(self) -> list[Model]:
        return [Model(self.p, d) for d in self.p.c.request("GET", f"/api/v1/projects/{self.p.id}/models")]


class _Datasets:
    def __init__(self, p): self.p = p

    def upload(self, path: str, name: str | None = None, format: str = "alpaca") -> Dataset:
        path = Path(path)
        with open(path, "rb") as f:
            d = self.p.c.request("POST", f"/api/v1/projects/{self.p.id}/datasets",
                                 data={"name": name or path.stem, "format": format}, files={"file": (path.name, f)})
        return Dataset(self.p, d)

    def list(self) -> list[Dataset]:
        return [Dataset(self.p, d) for d in self.p.c.request("GET", f"/api/v1/projects/{self.p.id}/datasets")]


class Project:
    def __init__(self, c: Client, data: dict):
        self.c, self.data = c, data
        self.models, self.datasets = _Models(self), _Datasets(self)

    id = property(lambda s: s.data["id"])

    def eval(self, models: list, suite: str | None = None, gpu: str = "A100-80GB", gpus: int = 1, **kw) -> Run:
        body = {"type": "eval", "model_ids": [_id(m) for m in models], "suite": suite, "gpu_type": gpu,
                "gpu_count": gpus, "client": _git_info(), **kw}
        return Run(self, self.c.request("POST", f"/api/v1/projects/{self.id}/runs", json=body))

    def finetune(self, base, dataset, method: str = "qlora", gpu: str = "A100-80GB", gpus: int = 1,
                 preset: str = "balanced", overrides: dict | None = None, auto_eval: bool = True, **kw) -> Run:
        body = {"type": "finetune", "base_model_id": _id(base), "dataset_id": _id(dataset), "method": method,
                "gpu_type": gpu, "gpu_count": gpus, "preset": preset, "overrides": overrides or {},
                "auto_eval": auto_eval, "client": _git_info(), **kw}
        return Run(self, self.c.request("POST", f"/api/v1/projects/{self.id}/runs", json=body))

    def estimate(self, base, dataset, method="qlora", gpu="A100-80GB", gpus=1, preset="balanced", overrides=None) -> dict:
        return self.c.request("POST", f"/api/v1/projects/{self.id}/estimate", json={
            "base_model_id": _id(base), "dataset_id": _id(dataset), "method": method, "gpu_type": gpu,
            "gpu_count": gpus, "preset": preset, "overrides": overrides or {}})

    def runs(self, type: str | None = None) -> list[Run]:
        return [Run(self, d) for d in self.c.request("GET", f"/api/v1/projects/{self.id}/runs", params={"type": type} if type else None)]

    def leaderboard(self, suite: str | None = None) -> Leaderboard:
        return Leaderboard(self.c.request("GET", f"/api/v1/projects/{self.id}/leaderboard", params={"suite": suite} if suite else None))

    def deploy(self, model, name: str, gpu: str = "L40S", min_replicas: int = 0, max_replicas: int = 1, wait: bool = True) -> Deployment:
        d = Deployment(self, self.c.request("POST", f"/api/v1/projects/{self.id}/deployments", json={
            "model_id": _id(model), "name": name, "gpu_type": gpu, "min_replicas": min_replicas, "max_replicas": max_replicas}))
        return d.wait_ready() if wait else d


# ---- module-level convenience API
_client: Client | None = None


def _default() -> Client:
    global _client
    if _client is None:
        _client = Client()
    return _client


def login(email: str, password: str, url: str | None = None) -> dict:
    global _client
    _client = Client(url=url)
    return _client.login(email, password)


def project(name_or_id: str, create: bool = False) -> Project:
    c = _default()
    for p in c.request("GET", "/api/v1/projects"):
        if name_or_id in (p["id"], p["name"]):
            return Project(c, p)
    if create:
        return Project(c, c.request("POST", "/api/v1/projects", json={"name": name_or_id}))
    raise OpenLabError(f"Project {name_or_id!r} not found (pass create=True to create it)")
