from pathlib import Path
from typing import Protocol

from .. import models as m


class Executor(Protocol):
    """Backend that turns desired state (Run / Deployment rows) into running workloads.

    The control plane never talks to GPUs directly; the worker reconciles through this interface,
    so a Slurm or SkyPilot backend can be added without touching the API.
    """

    def submit(self, run: m.Run, run_dir: Path, queue: str) -> None: ...

    def poll(self, run: m.Run, run_dir: Path) -> tuple[str, str | None]:
        """Returns (RUNNING|SUCCEEDED|FAILED, detail)."""
        ...

    def cancel(self, run: m.Run) -> None: ...

    def deploy(self, dep: m.Deployment, model: m.ModelVersion, base: m.ModelVersion | None) -> str:
        """Create the serving workload; returns the backend base URL (OpenAI-compatible)."""
        ...

    def undeploy(self, dep: m.Deployment) -> None: ...
