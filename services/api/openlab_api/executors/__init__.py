from ..config import settings
from .base import Executor

_executor: Executor | None = None


def get_executor() -> Executor:
    global _executor
    if _executor is None:
        if settings.executor == "kubernetes":
            from .kubernetes import KubernetesExecutor

            _executor = KubernetesExecutor()
        else:
            from .local import LocalExecutor

            _executor = LocalExecutor()
    return _executor


def set_executor(ex: Executor | None) -> None:
    global _executor
    _executor = ex
