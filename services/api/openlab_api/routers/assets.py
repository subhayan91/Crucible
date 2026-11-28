"""Model hub + datasets."""

import hashlib
import json
import re

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from .. import models as m
from ..catalog import DATASET_FORMATS, GATED_LICENSES, infer_license
from ..config import settings
from ..db import get_db
from ..deps import audit, current_user, require_project

router = APIRouter(prefix="/api/v1", tags=["assets"])

MAX_UPLOAD = 500 * 1024 * 1024
_HF_REPO = re.compile(r"^[\w.-]+/[\w.-]+$")


# ------------------------------------------------------------------ models
class ModelImport(BaseModel):
    hf_repo: str = Field(description="Hugging Face repo id, e.g. Qwen/Qwen2.5-7B-Instruct")
    revision: str = "main"
    accept_license: bool = False


def model_out(mv: m.ModelVersion) -> dict:
    return {
        "id": mv.id, "project_id": mv.project_id, "name": mv.name, "source": mv.source,
        "hf_repo": mv.hf_repo, "revision": mv.revision, "status": mv.status, "error": mv.error,
        "params_b": mv.params_b, "is_adapter": mv.is_adapter, "base_id": mv.base_id,
        "license": mv.license, "parent_run_id": mv.parent_run_id, "created_at": mv.created_at.isoformat(),
    }


@router.post("/projects/{project_id}/models/import", status_code=202)
def import_model(project_id: str, body: ModelImport, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    p = require_project(db, user, project_id, "member")
    if not _HF_REPO.match(body.hf_repo):
        raise HTTPException(422, "hf_repo must look like 'org/name'")
    lic = infer_license(body.hf_repo)
    if lic in GATED_LICENSES and not body.accept_license:
        raise HTTPException(
            451, {"message": f"'{body.hf_repo}' is under the '{lic}' license; explicit acceptance is required",
                  "license": lic, "requires": "accept_license"})
    size = re.search(r"(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])", body.hf_repo.split("/")[-1])
    mv = m.ModelVersion(
        project_id=p.id, name=body.hf_repo, source="hf", hf_repo=body.hf_repo, revision=body.revision,
        license=lic, params_b=float(size.group(1)) if size else 7.0)
    db.add(mv)
    db.flush()
    audit(db, user.id, "model.import", mv.id, hf_repo=body.hf_repo, license=lic, license_accepted=body.accept_license)
    db.commit()
    return model_out(mv)  # status=PENDING until the worker finishes mirroring


@router.get("/projects/{project_id}/models")
def list_models(project_id: str, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    require_project(db, user, project_id)
    rows = db.query(m.ModelVersion).filter_by(project_id=project_id).order_by(m.ModelVersion.created_at.desc())
    return [model_out(r) for r in rows]


@router.get("/models/{model_id}")
def get_model(model_id: str, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    mv = db.get(m.ModelVersion, model_id)
    if not mv:
        raise HTTPException(404, "Not found")
    require_project(db, user, mv.project_id)
    return model_out(mv)


@router.get("/models/{model_id}/lineage")
def model_lineage(model_id: str, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    """Dataset → Run → Model → Eval/Deployments, from the run manifest."""
    mv = db.get(m.ModelVersion, model_id)
    if not mv:
        raise HTTPException(404, "Not found")
    require_project(db, user, mv.project_id)
    run = db.get(m.Run, mv.parent_run_id) if mv.parent_run_id else None
    return {
        "model": model_out(mv),
        "base": model_out(db.get(m.ModelVersion, mv.base_id)) if mv.base_id else None,
        "run": {"id": run.id, "status": run.status, "manifest": run.manifest} if run else None,
        "dataset": run.manifest.get("dataset") if run else None,
        "deployments": [d.id for d in db.query(m.Deployment).filter_by(model_id=mv.id)],
    }


# ------------------------------------------------------------------ datasets
def _validate_row(fmt: str, row: dict) -> str | None:
    if not isinstance(row, dict):
        return "row is not a JSON object"
    if fmt == "alpaca":
        miss = [k for k in ("instruction", "output") if not isinstance(row.get(k), str)]
    elif fmt == "chat":
        msgs = row.get("messages")
        ok = isinstance(msgs, list) and msgs and all(
            isinstance(x, dict) and x.get("role") in ("system", "user", "assistant", "tool")
            and isinstance(x.get("content"), str) for x in msgs)
        miss = [] if ok else ["messages[{role,content}]"]
    elif fmt == "preference":
        miss = [k for k in ("prompt", "chosen", "rejected") if not isinstance(row.get(k), (str, list))]
    else:  # completion
        miss = [] if isinstance(row.get("text"), str) else ["text"]
    return f"missing/invalid field(s): {', '.join(miss)}" if miss else None


def dataset_out(d: m.Dataset) -> dict:
    return {
        "id": d.id, "project_id": d.project_id, "name": d.name, "version": d.version, "format": d.format,
        "content_hash": d.content_hash, "rows": d.rows, "avg_tokens": d.avg_tokens,
        "created_at": d.created_at.isoformat(),
    }


@router.post("/projects/{project_id}/datasets", status_code=201)
async def upload_dataset(
    project_id: str, name: str = Form(...), format: str = Form(...), file: UploadFile = File(...),
    user: m.User = Depends(current_user), db: Session = Depends(get_db),
):
    p = require_project(db, user, project_id, "member")
    if format not in DATASET_FORMATS:
        raise HTTPException(422, f"format must be one of {DATASET_FORMATS}")
    if not re.fullmatch(r"[\w.-]{1,64}", name):
        raise HTTPException(422, "name may contain letters, digits, '_', '-', '.' (max 64)")

    raw = await file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, f"File exceeds {MAX_UPLOAD // 1024 // 1024} MB")
    rows, chars = 0, 0
    for i, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            raise HTTPException(422, f"Line {i}: invalid JSON (expected JSONL)")
        if (err := _validate_row(format, row)):
            raise HTTPException(422, f"Line {i}: {err}")
        rows += 1
        chars += len(line)
    if rows == 0:
        raise HTTPException(422, "Dataset is empty")

    digest = hashlib.sha256(raw).hexdigest()
    latest = (
        db.query(m.Dataset).filter_by(project_id=p.id, name=name).order_by(m.Dataset.version.desc()).first()
    )
    if latest and latest.content_hash == digest and latest.format == format:
        return dataset_out(latest)  # identical content: versions are immutable, don't create a duplicate
    version = (latest.version + 1) if latest else 1
    dest = settings.data_path / "datasets" / p.id / name / f"v{version}.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)
    ds = m.Dataset(
        project_id=p.id, name=name, version=version, format=format, uri=str(dest),
        content_hash=digest, rows=rows, avg_tokens=round(chars / rows / 4, 1))  # ~4 chars/token
    db.add(ds)
    db.flush()
    audit(db, user.id, "dataset.upload", ds.id, name=name, version=version)
    db.commit()
    return dataset_out(ds)


@router.get("/projects/{project_id}/datasets")
def list_datasets(project_id: str, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    require_project(db, user, project_id)
    rows = db.query(m.Dataset).filter_by(project_id=project_id).order_by(m.Dataset.name, m.Dataset.version.desc())
    return [dataset_out(r) for r in rows]


@router.get("/datasets/{dataset_id}/preview")
def preview_dataset(dataset_id: str, n: int = 20, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    ds = db.get(m.Dataset, dataset_id)
    if not ds:
        raise HTTPException(404, "Not found")
    require_project(db, user, ds.project_id)
    out = []
    with open(ds.uri, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
            if len(out) >= min(n, 100):
                break
    return {"dataset": dataset_out(ds), "rows": out}
