"""Reconciler: moves actual state toward desired state.

The API only writes desired state (QUEUED runs, PENDING deployments/imports). This loop admits work
against org quotas (the local stand-in for Kueue), drives the executor, and ingests results. It is
idempotent and level-triggered, so it is safe to run as a separate process or a thread.
"""

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from sqlalchemy import func
from sqlalchemy.orm import Session

from . import models as m
from .models import now
from .config import settings
from .db import SessionLocal
from .executors import get_executor
from .services import create_eval_run, run_dir

log = logging.getLogger("openlab.worker")
_pool = ThreadPoolExecutor(max_workers=2)
_importing: set[str] = set()


# ------------------------------------------------------------------ model imports
def _import_model(model_id: str):
    db = SessionLocal()
    try:
        mv = db.get(m.ModelVersion, model_id)
        dest = settings.data_path / "models" / mv.id
        dest.mkdir(parents=True, exist_ok=True)
        if settings.runner_mode == "real":
            from huggingface_hub import snapshot_download  # pip install openlab-api[hf]

            # safetensors only: pickle weights can execute code on load.
            snapshot_download(
                mv.hf_repo, revision=mv.revision, local_dir=str(dest),
                allow_patterns=["*.safetensors", "*.json", "*.txt", "tokenizer*", "*.model"],
            )
        else:
            (dest / "MOCK_MODEL").write_text(f"mock mirror of {mv.hf_repo}@{mv.revision}")
        mv.uri, mv.status = str(dest), "READY"
        db.commit()
    except Exception as e:  # noqa: BLE001
        log.exception("import failed")
        db.rollback()
        mv = db.get(m.ModelVersion, model_id)
        mv.status, mv.error = "FAILED", str(e)[:500]
        db.commit()
    finally:
        _importing.discard(model_id)
        db.close()


def _start_imports(db: Session):
    for mv in db.query(m.ModelVersion).filter(m.ModelVersion.status == "PENDING", m.ModelVersion.source == "hf"):
        if mv.id not in _importing:
            _importing.add(mv.id)
            _pool.submit(_import_model, mv.id)


# ------------------------------------------------------------------ runs
def _org_of(db: Session, run: m.Run) -> m.Org:
    return db.get(m.Org, db.get(m.Project, run.project_id).org_id)


def _gpus_in_use(db: Session, org_id: str) -> int:
    return (
        db.query(func.coalesce(func.sum(m.Run.gpu_count), 0))
        .join(m.Project, m.Project.id == m.Run.project_id)
        .filter(m.Project.org_id == org_id, m.Run.status == "RUNNING")
        .scalar()
    )


def _admit_queued(db: Session):
    ex = get_executor()
    for run in db.query(m.Run).filter(m.Run.status == "QUEUED").order_by(m.Run.created_at):
        org = _org_of(db, run)
        if run.gpu_count > org.gpu_quota:
            run.status, run.status_detail = "FAILED", f"Needs {run.gpu_count} GPUs; org quota is {org.gpu_quota}"
            continue
        if _gpus_in_use(db, org.id) + run.gpu_count > org.gpu_quota:
            run.status_detail = "Waiting for GPU quota"
            continue
        try:
            ex.submit(run, run_dir(run.id), queue=f"lq-{org.id.replace('_', '-')}")
        except Exception as e:  # noqa: BLE001
            log.exception("submit failed")
            run.status, run.status_detail, run.finished_at = "FAILED", f"Submit failed: {e}"[:500], now()
            continue
        run.status, run.status_detail, run.started_at = "RUNNING", None, now()
        db.commit()


def _finalize_success(db: Session, run: m.Run):
    result = json.loads((run_dir(run.id) / "result.json").read_text())
    org = _org_of(db, run)
    run.finished_at = now()
    secs = (run.finished_at - (run.started_at or run.finished_at)).total_seconds()
    db.add(m.UsageRecord(
        org_id=org.id, project_id=run.project_id, subject=run.id, kind="gpu",
        gpu_type=run.gpu_type, gpu_seconds=secs * run.gpu_count))

    if run.type == "eval":
        sh = run.spec["eval"]["settings_hash"]
        for r in result["results"]:
            db.add(m.EvalResult(
                run_id=run.id, model_id=r["model_id"], task=r["task"], metric=r["metric"],
                value=r["value"], stderr=r.get("stderr"), settings_hash=sh))
    elif run.type == "finetune":
        ft = run.spec["finetune"]
        base = db.get(m.ModelVersion, ft["base_model_id"])
        mv = m.ModelVersion(
            project_id=run.project_id, name=f"{base.name.split('/')[-1]}-{ft['method']}-{run.id[-4:]}",
            source="run", uri=result["output_path"], status="READY", params_b=base.params_b,
            is_adapter=ft["method"] in ("lora", "qlora", "dpo"), base_id=base.id,
            license=base.license, parent_run_id=run.id)
        db.add(mv)
        db.flush()
        run.output_model_id = mv.id
        if run.spec.get("auto_eval"):
            user = db.get(m.User, run.user_id)
            project = db.get(m.Project, run.project_id)
            child = create_eval_run(
                db, user, project, org, model_ids=[mv.id, base.id], suite=run.spec.get("suite"),
                gpu_type=run.gpu_type, gpu_count=1, name=f"auto-eval:{mv.name}", parent_run_id=run.id)
            db.add(child)
    run.status = "SUCCEEDED"


def _poll_running(db: Session):
    ex = get_executor()
    for run in db.query(m.Run).filter(m.Run.status == "RUNNING"):
        state, detail = ex.poll(run, run_dir(run.id))
        if state == "RUNNING":
            continue
        if state == "SUCCEEDED":
            try:
                _finalize_success(db, run)
            except Exception as e:  # noqa: BLE001
                log.exception("finalize failed")
                run.status, run.status_detail, run.finished_at = "FAILED", f"Result ingest failed: {e}"[:500], now()
        else:
            run.status, run.status_detail, run.finished_at = "FAILED", detail, now()
        db.commit()


# ------------------------------------------------------------------ deployments
def _reconcile_deployments(db: Session):
    ex = get_executor()
    for dep in db.query(m.Deployment).filter(m.Deployment.status == "PENDING"):
        model = db.get(m.ModelVersion, dep.model_id)
        base = db.get(m.ModelVersion, model.base_id) if model.base_id else None
        try:
            dep.backend_url = ex.deploy(dep, model, base)
            dep.status = "RUNNING"
        except Exception as e:  # noqa: BLE001
            log.exception("deploy failed")
            dep.status = "FAILED"
        db.commit()


def tick():
    db = SessionLocal()
    try:
        _start_imports(db)
        _poll_running(db)
        _admit_queued(db)
        _reconcile_deployments(db)
        db.commit()
    except Exception:  # noqa: BLE001
        log.exception("worker tick failed")
        db.rollback()
    finally:
        db.close()


def start_background() -> threading.Event:
    stop = threading.Event()

    def loop():
        while not stop.wait(settings.worker_interval_s):
            tick()

    threading.Thread(target=loop, name="openlab-worker", daemon=True).start()
    return stop
