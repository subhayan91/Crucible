"""Deployments, API keys, and the OpenAI-compatible inference gateway."""

import time
from collections import defaultdict, deque

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from .. import models as m
from ..catalog import GPUS
from ..config import settings
from ..db import get_db
from ..deps import audit, current_user, require_project
from ..executors import get_executor
from ..security import hash_api_key, new_api_key

router = APIRouter(tags=["serving"])

_hits: dict[str, deque] = defaultdict(deque)  # key id -> request timestamps (single-process limiter)


class DeploymentCreate(BaseModel):
    model_id: str
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{1,40}$")
    gpu_type: str = "L40S"
    min_replicas: int = Field(0, ge=0, le=8)  # 0 => scale-to-zero
    max_replicas: int = Field(1, ge=1, le=8)


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[dict]
    max_tokens: int | None = None
    temperature: float | None = None
    stream: bool = False


def dep_out(d: m.Deployment) -> dict:
    return {
        "id": d.id, "project_id": d.project_id, "model_id": d.model_id, "name": d.name,
        "gpu_type": d.gpu_type, "min_replicas": d.min_replicas, "max_replicas": d.max_replicas,
        "status": d.status, "endpoint": "/v1", "created_at": d.created_at.isoformat(),
    }


def _get_dep(db: Session, user: m.User, dep_id: str, min_role="viewer") -> m.Deployment:
    d = db.get(m.Deployment, dep_id)
    if not d or d.status == "DELETED":
        raise HTTPException(404, "Not found")
    require_project(db, user, d.project_id, min_role)
    return d


@router.post("/api/v1/projects/{project_id}/deployments", status_code=202)
def create_deployment(project_id: str, body: DeploymentCreate, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    p = require_project(db, user, project_id, "member")
    if body.gpu_type not in GPUS:
        raise HTTPException(422, f"Unknown gpu_type. Options: {sorted(GPUS)}")
    if body.min_replicas > body.max_replicas:
        raise HTTPException(422, "min_replicas cannot exceed max_replicas")
    mv = db.get(m.ModelVersion, body.model_id)
    if not mv or mv.project_id != p.id or mv.status != "READY":
        raise HTTPException(404, "READY model not found in this project")
    if db.query(m.Deployment).filter(m.Deployment.name == body.name, m.Deployment.status != "DELETED").first():
        raise HTTPException(409, "Deployment name already in use")
    d = m.Deployment(project_id=p.id, model_id=mv.id, **body.model_dump(exclude={"model_id"}))
    db.add(d)
    db.flush()
    audit(db, user.id, "deployment.create", d.id, model=mv.id)
    db.commit()
    return dep_out(d)


@router.get("/api/v1/projects/{project_id}/deployments")
def list_deployments(project_id: str, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    require_project(db, user, project_id)
    rows = db.query(m.Deployment).filter(m.Deployment.project_id == project_id, m.Deployment.status != "DELETED")
    return [dep_out(d) for d in rows.order_by(m.Deployment.created_at.desc())]


@router.delete("/api/v1/deployments/{dep_id}", status_code=204)
def delete_deployment(dep_id: str, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    d = _get_dep(db, user, dep_id, "member")
    if d.status == "RUNNING":
        get_executor().undeploy(d)
    d.status = "DELETED"
    db.query(m.ApiKey).filter_by(deployment_id=d.id).delete()  # revoke keys with the endpoint
    audit(db, user.id, "deployment.delete", d.id)
    db.commit()


@router.post("/api/v1/deployments/{dep_id}/keys", status_code=201)
def create_key(dep_id: str, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    d = _get_dep(db, user, dep_id, "member")
    plain, prefix, digest = new_api_key()
    db.add(m.ApiKey(project_id=d.project_id, deployment_id=d.id, prefix=prefix, key_hash=digest))
    audit(db, user.id, "apikey.create", d.id, prefix=prefix)
    db.commit()
    return {"key": plain, "prefix": prefix, "note": "Store this now; it cannot be shown again."}


def _run_chat(db: Session, d: m.Deployment, body: ChatRequest) -> dict:
    if d.status != "RUNNING":
        raise HTTPException(503, f"Deployment is {d.status}")
    if body.stream:
        raise HTTPException(501, "Streaming is not supported yet")
    last = next((x.get("content", "") for x in reversed(body.messages) if x.get("role") == "user"), "")
    prompt_toks = sum(len(str(x.get("content", "")).split()) for x in body.messages) * 4 // 3
    if d.backend_url and d.backend_url.startswith("mock://"):
        text = f"[mock:{d.name}] You said: {last}"
        resp = {
            "id": f"chatcmpl-{int(time.time()*1000)}", "object": "chat.completion", "created": int(time.time()),
            "model": d.name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": prompt_toks, "completion_tokens": len(text.split()),
                      "total_tokens": prompt_toks + len(text.split())},
        }
    else:
        try:
            r = httpx.post(
                f"{d.backend_url}/v1/chat/completions",
                json={**body.model_dump(exclude_none=True), "model": d.name}, timeout=120)
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise HTTPException(502, f"Upstream model server error: {e}")
        resp = r.json()
    u = resp.get("usage", {})
    org_id = db.get(m.Project, d.project_id).org_id
    db.add(m.UsageRecord(
        org_id=org_id, project_id=d.project_id, subject=d.id, kind="tokens",
        tokens_in=u.get("prompt_tokens", 0), tokens_out=u.get("completion_tokens", 0)))
    db.commit()
    return resp


@router.post("/api/v1/deployments/{dep_id}/chat")
def playground_chat(dep_id: str, body: ChatRequest, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    """Playground endpoint: authenticated with the user's session instead of an API key."""
    return _run_chat(db, _get_dep(db, user, dep_id, "member"), body)


def _key_auth(request: Request, db: Session) -> tuple[m.ApiKey, m.Deployment]:
    auth = request.headers.get("authorization", "")
    if not auth.lower().startswith("bearer "):
        raise HTTPException(401, "Missing API key")
    key = db.query(m.ApiKey).filter_by(key_hash=hash_api_key(auth[7:])).first()
    d = db.get(m.Deployment, key.deployment_id) if key else None
    if not key or not d or d.status == "DELETED":
        raise HTTPException(401, "Invalid API key")
    q, now = _hits[key.id], time.time()
    while q and q[0] < now - 60:
        q.popleft()
    if len(q) >= key.rate_limit_per_min:
        raise HTTPException(429, "Rate limit exceeded")
    q.append(now)
    return key, d


@router.post("/v1/chat/completions")
def gateway_chat(body: ChatRequest, request: Request, db: Session = Depends(get_db)):
    _, d = _key_auth(request, db)
    return _run_chat(db, d, body)


@router.get("/v1/models")
def gateway_models(request: Request, db: Session = Depends(get_db)):
    _, d = _key_auth(request, db)
    return {"object": "list", "data": [{"id": d.name, "object": "model", "owned_by": "openlab"}]}
