import json
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from .. import models as m
from ..models import now
from ..catalog import DATASET_FORMATS, GPUS, METHODS, PRESETS, PRIMARY_METRIC, SUITES
from ..config import settings
from ..db import get_db
from ..deps import audit, current_user, require_org, require_project
from ..estimate import as_dict, estimate_finetune
from ..executors import get_executor
from ..services import DEFAULT_SEED, create_eval_run, create_finetune_run, run_dir

router = APIRouter(prefix="/api/v1", tags=["runs"])


class RunCreate(BaseModel):
    type: str = Field(pattern="^(eval|finetune)$")
    name: str = ""
    gpu_type: str = "A100-80GB"
    gpu_count: int = 1
    seed: int = DEFAULT_SEED
    # eval
    model_ids: list[str] = []
    suite: str | None = None
    num_fewshot: int | None = None
    # finetune
    base_model_id: str | None = None
    dataset_id: str | None = None
    method: str = "qlora"
    preset: str = "balanced"
    overrides: dict = {}
    auto_eval: bool = True
    client: dict = {}  # SDK-supplied: sdk version, git commit/dirty flag (for reproducibility)


class EstimateReq(BaseModel):
    base_model_id: str
    dataset_id: str
    method: str = "qlora"
    preset: str = "balanced"
    gpu_type: str = "A100-80GB"
    gpu_count: int = 1
    overrides: dict = {}


def run_out(r: m.Run, full: bool = False) -> dict:
    d = {
        "id": r.id, "project_id": r.project_id, "type": r.type, "name": r.name, "status": r.status,
        "status_detail": r.status_detail, "gpu_type": r.gpu_type, "gpu_count": r.gpu_count,
        "output_model_id": r.output_model_id, "parent_run_id": r.parent_run_id,
        "created_at": r.created_at.isoformat(),
        "started_at": r.started_at.isoformat() if r.started_at else None,
        "finished_at": r.finished_at.isoformat() if r.finished_at else None,
    }
    if full:
        d["manifest"] = r.manifest
        d["spec"] = r.spec
    return d


def _get_run(db: Session, user: m.User, run_id: str, min_role: str = "viewer") -> m.Run:
    r = db.get(m.Run, run_id)
    if not r:
        raise HTTPException(404, "Not found")
    require_project(db, user, r.project_id, min_role)
    return r


@router.get("/meta")
def meta():
    return {
        "gpus": GPUS, "suites": SUITES, "methods": METHODS, "presets": PRESETS,
        "dataset_formats": DATASET_FORMATS, "runner_mode": settings.runner_mode, "executor": settings.executor,
    }


@router.post("/projects/{project_id}/estimate")
def estimate(project_id: str, body: EstimateReq, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    require_project(db, user, project_id)
    base = db.get(m.ModelVersion, body.base_model_id)
    ds = db.get(m.Dataset, body.dataset_id)
    if not base or base.project_id != project_id or not ds or ds.project_id != project_id:
        raise HTTPException(404, "Model or dataset not found in this project")
    if body.gpu_type not in GPUS or body.preset not in PRESETS or body.method not in METHODS:
        raise HTTPException(422, "Unknown gpu_type, preset or method")
    hp = {**PRESETS[body.preset], **{k: v for k, v in body.overrides.items() if v is not None}}
    e = estimate_finetune(
        params_b=base.params_b, method=body.method, gpu_type=body.gpu_type, gpu_count=body.gpu_count,
        dataset_rows=ds.rows, avg_tokens=ds.avg_tokens, epochs=hp["num_epochs"],
        seq_len=hp.get("sequence_len", 2048), micro_batch=hp["micro_batch_size"], lora_r=hp["lora_r"])
    return as_dict(e)


@router.post("/projects/{project_id}/runs", status_code=202)
def create_run(project_id: str, body: RunCreate, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    project = require_project(db, user, project_id, "member")
    org = db.get(m.Org, project.org_id)
    if body.type == "eval":
        run = create_eval_run(
            db, user, project, org, model_ids=body.model_ids, suite=body.suite, gpu_type=body.gpu_type,
            gpu_count=body.gpu_count, name=body.name, num_fewshot=body.num_fewshot, seed=body.seed)
    else:
        if not body.base_model_id or not body.dataset_id:
            raise HTTPException(422, "finetune requires base_model_id and dataset_id")
        run = create_finetune_run(
            db, user, project, org, base_model_id=body.base_model_id, dataset_id=body.dataset_id,
            method=body.method, gpu_type=body.gpu_type, gpu_count=body.gpu_count, preset=body.preset,
            overrides=body.overrides, auto_eval=body.auto_eval, suite=body.suite, name=body.name, seed=body.seed)
    run.manifest = {**run.manifest, "client": body.client}
    audit(db, user.id, f"run.create.{run.type}", run.id)
    db.commit()
    return run_out(run)


@router.get("/projects/{project_id}/runs")
def list_runs(project_id: str, type: str | None = None, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    require_project(db, user, project_id)
    q = db.query(m.Run).filter_by(project_id=project_id)
    if type:
        q = q.filter(m.Run.type == type)
    return [run_out(r) for r in q.order_by(m.Run.created_at.desc()).limit(200)]


@router.get("/runs/{run_id}")
def get_run(run_id: str, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    return run_out(_get_run(db, user, run_id), full=True)


@router.get("/runs/{run_id}/logs")
def run_logs(run_id: str, offset: int = 0, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    r = _get_run(db, user, run_id)
    p = run_dir(r.id) / "run.log"
    if not p.exists():
        return {"text": "", "offset": 0, "status": r.status}
    with open(p, "rb") as f:
        f.seek(max(offset, 0))
        chunk = f.read(256 * 1024)
    return {"text": chunk.decode("utf-8", errors="replace"), "offset": offset + len(chunk), "status": r.status}


@router.get("/runs/{run_id}/metrics")
def run_metrics(run_id: str, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    r = _get_run(db, user, run_id)
    p = run_dir(r.id) / "metrics.jsonl"
    rows = []
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # runner may be mid-write
    return rows


@router.get("/runs/{run_id}/results")
def run_results(run_id: str, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    r = _get_run(db, user, run_id)
    return [
        {"model_id": e.model_id, "task": e.task, "metric": e.metric, "value": e.value,
         "stderr": e.stderr, "settings_hash": e.settings_hash}
        for e in db.query(m.EvalResult).filter_by(run_id=r.id)
    ]


@router.post("/runs/{run_id}/cancel")
def cancel_run(run_id: str, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    r = _get_run(db, user, run_id, "member")
    if r.status not in ("QUEUED", "RUNNING"):
        raise HTTPException(409, f"Run is already {r.status}")
    if r.status == "RUNNING":
        get_executor().cancel(r)
    r.status, r.finished_at = "CANCELLED", now()
    audit(db, user.id, "run.cancel", r.id)
    db.commit()
    return run_out(r)


@router.post("/runs/{run_id}/rerun", status_code=202)
def rerun(run_id: str, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    """Re-run from the recorded spec: same models, dataset version, config and seed."""
    old = _get_run(db, user, run_id, "member")
    project = db.get(m.Project, old.project_id)
    org = db.get(m.Org, project.org_id)
    if old.type == "eval":
        e = old.spec["eval"]
        ids = [x["id"] for x in old.manifest["models"]]
        new = create_eval_run(
            db, user, project, org, model_ids=ids, suite=e["suite"], gpu_type=old.gpu_type,
            gpu_count=old.gpu_count, name=f"rerun:{old.name}", num_fewshot=e["num_fewshot"], seed=old.spec["seed"])
    else:
        f = old.spec["finetune"]
        new = create_finetune_run(
            db, user, project, org, base_model_id=f["base_model_id"], dataset_id=f["dataset_id"],
            method=f["method"], gpu_type=old.gpu_type, gpu_count=old.gpu_count, preset=f["preset"],
            overrides=f["hyperparams"], auto_eval=old.spec.get("auto_eval", False), suite=old.spec.get("suite"),
            name=f"rerun:{old.name}", seed=old.spec["seed"])
    audit(db, user.id, "run.rerun", new.id, source=old.id)
    db.commit()
    return run_out(new)


@router.get("/projects/{project_id}/leaderboard")
def leaderboard(project_id: str, suite: str | None = None, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    project = require_project(db, user, project_id)
    suite = suite or project.pinned_suite
    if suite not in SUITES:
        raise HTTPException(422, f"Unknown suite. Options: {sorted(SUITES)}")
    tasks = SUITES[suite]["tasks"]
    rows = (
        db.query(m.EvalResult, m.ModelVersion)
        .join(m.ModelVersion, m.ModelVersion.id == m.EvalResult.model_id)
        .filter(m.ModelVersion.project_id == project_id, m.EvalResult.task.in_(tasks))
        .order_by(m.EvalResult.id)
        .all()
    )
    board: dict[str, dict] = {}
    for er, mv in rows:
        if er.metric != PRIMARY_METRIC.get(er.task, er.metric):
            continue
        b = board.setdefault(mv.id, {
            "model_id": mv.id, "name": mv.name, "is_adapter": mv.is_adapter, "base_id": mv.base_id,
            "scores": {}, "settings": {}})
        b["scores"][er.task] = round(er.value, 4)  # later rows overwrite earlier ones => latest wins
        b["settings"][er.task] = er.settings_hash
    out = []
    for b in board.values():
        vals = list(b["scores"].values())
        b["avg"] = round(sum(vals) / len(vals), 4) if vals else None
        b["complete"] = len(vals) == len(tasks)
        b["comparable"] = len(set(b["settings"].values())) == 1
        out.append(b)
    out.sort(key=lambda b: (b["complete"], b["avg"] or 0), reverse=True)
    return {"suite": suite, "tasks": tasks, "rows": out}
