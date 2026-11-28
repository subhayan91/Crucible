"""Run creation / validation. Shared by the REST routers and the worker (auto-eval)."""

import hashlib
import json
from datetime import datetime
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session

from . import models as m
from .models import now
from .axolotl_config import build_axolotl_config
from .catalog import GPUS, METHODS, PRESETS, SUITES
from .config import settings
from .estimate import as_dict, estimate_finetune

DEFAULT_SEED = 42

MANIFEST_LIBS = {  # recorded for reproducibility; real pins come from the image digest
    "runner_mode": None,
}


def run_dir(run_id: str) -> Path:
    return settings.data_path / "runs" / run_id


def eval_settings_hash(num_fewshot: int, seed: int) -> str:
    # runner_mode is part of the hash: mock scores must never be served as cached "real" results.
    blob = json.dumps({"fewshot": num_fewshot, "seed": seed, "mode": settings.runner_mode}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _manifest(extra: dict) -> dict:
    return {
        "image": settings.train_image if extra.get("type") == "finetune" else settings.eval_image,
        "runner_mode": settings.runner_mode,
        "executor": settings.executor,
        **extra,
    }


def _check_gpu(gpu_type: str, gpu_count: int):
    if gpu_type not in GPUS:
        raise HTTPException(422, f"Unknown gpu_type {gpu_type}. Options: {sorted(GPUS)}")
    if gpu_count < 1 or gpu_count > 16:
        raise HTTPException(422, "gpu_count must be between 1 and 16")


def _check_budget(db: Session, org: m.Org):
    if org.monthly_gpu_hours <= 0:
        return
    start = now().replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    used = (
        db.query(func.coalesce(func.sum(m.UsageRecord.gpu_seconds), 0.0))
        .filter(m.UsageRecord.org_id == org.id, m.UsageRecord.kind == "gpu", m.UsageRecord.created_at >= start)
        .scalar()
    ) / 3600
    if used >= org.monthly_gpu_hours:
        raise HTTPException(429, f"Monthly GPU-hour budget exhausted ({used:.1f}/{org.monthly_gpu_hours} h)")


def _get_ready_model(db: Session, project: m.Project, model_id: str) -> m.ModelVersion:
    mv = db.get(m.ModelVersion, model_id)
    if not mv or mv.project_id != project.id:
        raise HTTPException(404, f"Model {model_id} not found in this project")
    if mv.status != "READY":
        raise HTTPException(409, f"Model {mv.name} is {mv.status}, not READY")
    return mv


def create_eval_run(
    db: Session, user: m.User, project: m.Project, org: m.Org, *,
    model_ids: list[str], suite: str | None, gpu_type: str, gpu_count: int,
    name: str = "", parent_run_id: str | None = None, num_fewshot: int | None = None,
    seed: int = DEFAULT_SEED,
) -> m.Run:
    suite = suite or project.pinned_suite
    if suite not in SUITES:
        raise HTTPException(422, f"Unknown suite {suite}. Options: {sorted(SUITES)}")
    _check_gpu(gpu_type, gpu_count)
    _check_budget(db, org)
    if not model_ids:
        raise HTTPException(422, "Provide at least one model")

    fewshot = SUITES[suite]["num_fewshot"] if num_fewshot is None else num_fewshot
    sh = eval_settings_hash(fewshot, seed)
    run = m.Run(
        project_id=project.id, user_id=user.id, type="eval", name=name or f"eval:{suite}",
        gpu_type=gpu_type, gpu_count=gpu_count, parent_run_id=parent_run_id, spec={}, manifest={},
    )
    db.add(run)
    db.flush()

    models_spec, cached = [], []
    for mid in dict.fromkeys(model_ids):
        mv = _get_ready_model(db, project, mid)
        todo = []
        for task in SUITES[suite]["tasks"]:
            hit = (
                db.query(m.EvalResult)
                .filter(m.EvalResult.model_id == mv.id, m.EvalResult.task == task, m.EvalResult.settings_hash == sh)
                .order_by(m.EvalResult.id.desc())
                .first()
            )
            if hit:
                cached.append(m.EvalResult(
                    run_id=run.id, model_id=mv.id, task=task, metric=hit.metric, value=hit.value,
                    stderr=hit.stderr, settings_hash=sh))
            else:
                todo.append(task)
        if todo:
            base = db.get(m.ModelVersion, mv.base_id) if mv.base_id else None
            models_spec.append({
                "id": mv.id, "name": mv.name, "path": mv.uri, "is_adapter": mv.is_adapter,
                "base_path": base.uri if base else None, "base_name": base.name if base else None,
                "tasks": todo,
            })
    db.add_all(cached)

    run.spec = {
        "run_id": run.id, "type": "eval", "mode": settings.runner_mode, "seed": seed,
        "out_dir": str(run_dir(run.id)),
        "eval": {"suite": suite, "num_fewshot": fewshot, "tasks": SUITES[suite]["tasks"],
                 "models": models_spec, "settings_hash": sh},
    }
    run.manifest = _manifest({
        "type": "eval", "suite": suite, "seed": seed, "settings_hash": sh,
        "models": [{"id": i, "name": (db.get(m.ModelVersion, i).name)} for i in dict.fromkeys(model_ids)],
    })
    if not models_spec:  # everything was cached: no GPU needed
        run.status, run.status_detail = "SUCCEEDED", "All results served from cache (no GPU used)"
        run.started_at = run.finished_at = now()
    return run


def create_finetune_run(
    db: Session, user: m.User, project: m.Project, org: m.Org, *,
    base_model_id: str, dataset_id: str, method: str, gpu_type: str, gpu_count: int,
    preset: str, overrides: dict, auto_eval: bool, suite: str | None, name: str = "",
    seed: int = DEFAULT_SEED,
) -> m.Run:
    if method not in METHODS:
        raise HTTPException(422, f"method must be one of {METHODS}")
    if preset not in PRESETS:
        raise HTTPException(422, f"preset must be one of {sorted(PRESETS)}")
    _check_gpu(gpu_type, gpu_count)
    _check_budget(db, org)
    if gpu_count > org.gpu_quota:
        raise HTTPException(422, f"Requested {gpu_count} GPUs exceeds the org quota of {org.gpu_quota}")

    base = _get_ready_model(db, project, base_model_id)
    if base.is_adapter:
        raise HTTPException(422, "Base model must be a full model, not an adapter")
    ds = db.get(m.Dataset, dataset_id)
    if not ds or ds.project_id != project.id:
        raise HTTPException(404, "Dataset not found in this project")
    if method == "dpo" and ds.format != "preference":
        raise HTTPException(422, "DPO requires a dataset in 'preference' format")
    if method != "dpo" and ds.format == "preference":
        raise HTTPException(422, "A 'preference' dataset can only be used with method=dpo")

    hp = {**PRESETS[preset], **{k: v for k, v in overrides.items() if v is not None}}
    est = estimate_finetune(
        params_b=base.params_b, method=method, gpu_type=gpu_type, gpu_count=gpu_count,
        dataset_rows=ds.rows, avg_tokens=ds.avg_tokens, epochs=hp["num_epochs"],
        seq_len=hp.get("sequence_len", 2048), micro_batch=hp["micro_batch_size"], lora_r=hp["lora_r"],
    )
    if not est.fits:
        raise HTTPException(422, {"message": "Job will not fit in GPU memory", "estimate": as_dict(est)})

    run = m.Run(
        project_id=project.id, user_id=user.id, type="finetune",
        name=name or f"ft:{base.name}", gpu_type=gpu_type, gpu_count=gpu_count, spec={}, manifest={},
    )
    db.add(run)
    db.flush()
    out_dir = str(run_dir(run.id))
    axo = build_axolotl_config(
        base_path=base.uri or "", dataset_path=ds.uri, dataset_format=ds.format, method=method,
        output_dir=f"{out_dir}/output", gpu_count=gpu_count, preset=preset, overrides=overrides, seed=seed,
    )
    run.spec = {
        "run_id": run.id, "type": "finetune", "mode": settings.runner_mode, "seed": seed, "out_dir": out_dir,
        "auto_eval": auto_eval, "suite": suite or project.pinned_suite,
        "finetune": {
            "base_model_id": base.id, "base_name": base.name, "base_path": base.uri,
            "dataset_id": ds.id, "dataset_path": ds.uri, "dataset_format": ds.format,
            "method": method, "preset": preset, "hyperparams": hp, "gpu_count": gpu_count,
            "axolotl_config": axo,
        },
    }
    run.manifest = _manifest({
        "type": "finetune", "seed": seed, "gpu": gpu_type, "gpu_count": gpu_count,
        "base_model": {"id": base.id, "hf_repo": base.hf_repo, "revision": base.revision},
        "dataset": {"id": ds.id, "name": ds.name, "version": ds.version, "content_hash": ds.content_hash},
        "config": axo, "estimate": as_dict(est),
    })
    return run
