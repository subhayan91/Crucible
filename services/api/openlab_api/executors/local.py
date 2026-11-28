import json
import os
import subprocess
import sys
from pathlib import Path

from .. import models as m
from ..config import settings


class LocalExecutor:
    """Runs jobs as local subprocesses. Used for development, CI and single-box installs."""

    def __init__(self):
        self._procs: dict[str, subprocess.Popen] = {}
        self._serve: dict[str, subprocess.Popen] = {}
        self._next_port = 8100

    def submit(self, run: m.Run, run_dir: Path, queue: str) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        spec_path = run_dir / "spec.json"
        spec_path.write_text(json.dumps(run.spec))
        log = open(run_dir / "run.log", "ab")
        self._procs[run.id] = subprocess.Popen(
            [sys.executable, "-m", "openlab_runner.main", str(spec_path)],
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ},
        )

    def poll(self, run: m.Run, run_dir: Path) -> tuple[str, str | None]:
        proc = self._procs.get(run.id)
        if proc is None:
            # API restarted while the run was in flight; trust what the runner left on disk.
            if (run_dir / "result.json").exists():
                return "SUCCEEDED", None
            return "FAILED", "Lost track of the process (control plane restarted)"
        rc = proc.poll()
        if rc is None:
            return "RUNNING", None
        self._procs.pop(run.id, None)
        return ("SUCCEEDED", None) if rc == 0 else ("FAILED", f"runner exited with code {rc}")

    def cancel(self, run: m.Run) -> None:
        proc = self._procs.pop(run.id, None)
        if proc and proc.poll() is None:
            proc.terminate()

    def deploy(self, dep: m.Deployment, model: m.ModelVersion, base: m.ModelVersion | None) -> str:
        if settings.runner_mode == "mock":
            return f"mock://{dep.id}"
        port = self._next_port
        self._next_port += 1
        cmd = ["vllm", "serve", (base or model).uri, "--port", str(port), "--served-model-name", dep.name]
        if model.is_adapter:
            cmd += ["--enable-lora", "--lora-modules", f"{dep.name}={model.uri}"]
        self._serve[dep.id] = subprocess.Popen(cmd)
        return f"http://127.0.0.1:{port}"

    def undeploy(self, dep: m.Deployment) -> None:
        proc = self._serve.pop(dep.id, None)
        if proc and proc.poll() is None:
            proc.terminate()
