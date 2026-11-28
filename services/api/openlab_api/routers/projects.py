from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from .. import models as m
from ..models import now
from ..catalog import SUITES
from ..config import settings
from ..db import get_db
from ..deps import ROLE_RANK, audit, current_user, require_org, require_project

router = APIRouter(prefix="/api/v1", tags=["projects"])


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    org_id: str | None = None
    pinned_suite: str = "core-v1"


class MemberAdd(BaseModel):
    email: str
    role: str = "member"


class QuotaUpdate(BaseModel):
    gpu_quota: int | None = Field(None, ge=0, le=4096)
    monthly_gpu_hours: float | None = Field(None, ge=0)


def project_out(p: m.Project) -> dict:
    return {"id": p.id, "org_id": p.org_id, "name": p.name, "pinned_suite": p.pinned_suite,
            "created_at": p.created_at.isoformat()}


@router.get("/projects")
def list_projects(user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    rows = (
        db.query(m.Project)
        .join(m.Membership, m.Membership.org_id == m.Project.org_id)
        .filter(m.Membership.user_id == user.id)
        .order_by(m.Project.created_at.desc())
        .all()
    )
    return [project_out(p) for p in rows]


@router.post("/projects", status_code=201)
def create_project(body: ProjectCreate, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    org_id = body.org_id
    if not org_id:
        mem = db.query(m.Membership).filter(m.Membership.user_id == user.id).first()
        if not mem:
            raise HTTPException(409, "User has no organization")
        org_id = mem.org_id
    require_org(db, user, org_id, "member")
    if body.pinned_suite not in SUITES:
        raise HTTPException(422, f"Unknown suite. Options: {sorted(SUITES)}")
    p = m.Project(org_id=org_id, name=body.name, pinned_suite=body.pinned_suite)
    db.add(p)
    db.flush()
    audit(db, user.id, "project.create", p.id, name=p.name)
    db.commit()
    return project_out(p)


@router.get("/projects/{project_id}")
def get_project(project_id: str, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    return project_out(require_project(db, user, project_id))


@router.post("/projects/{project_id}/members", status_code=201)
def add_member(project_id: str, body: MemberAdd, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    p = require_project(db, user, project_id, "admin")
    if body.role not in ROLE_RANK:
        raise HTTPException(422, f"role must be one of {list(ROLE_RANK)}")
    if body.role == "owner":
        require_org(db, user, p.org_id, "owner")
    target = db.query(m.User).filter(m.User.email == body.email.lower()).first()
    if not target:
        raise HTTPException(404, "No user with that email (they must register first)")
    mem = db.query(m.Membership).filter_by(user_id=target.id, org_id=p.org_id).first()
    if mem:
        mem.role = body.role
    else:
        db.add(m.Membership(user_id=target.id, org_id=p.org_id, role=body.role))
    audit(db, user.id, "member.set", p.org_id, email=target.email, role=body.role)
    db.commit()
    return {"email": target.email, "role": body.role}


# ------------------------------------------------------------------ orgs: usage, quota, audit
@router.get("/orgs/{org_id}/usage")
def org_usage(org_id: str, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    org = require_org(db, user, org_id)
    start = now().replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    q = db.query(m.UsageRecord).filter(m.UsageRecord.org_id == org_id, m.UsageRecord.created_at >= start)
    gpu_h = (q.filter(m.UsageRecord.kind == "gpu").with_entities(func.coalesce(func.sum(m.UsageRecord.gpu_seconds), 0.0)).scalar()) / 3600
    tin, tout = q.filter(m.UsageRecord.kind == "tokens").with_entities(
        func.coalesce(func.sum(m.UsageRecord.tokens_in), 0), func.coalesce(func.sum(m.UsageRecord.tokens_out), 0)).one()
    in_use = (
        db.query(func.coalesce(func.sum(m.Run.gpu_count), 0))
        .join(m.Project, m.Project.id == m.Run.project_id)
        .filter(m.Project.org_id == org_id, m.Run.status == "RUNNING").scalar()
    )
    return {
        "month_gpu_hours": round(gpu_h, 4), "gpu_quota": org.gpu_quota, "gpus_in_use": int(in_use),
        "monthly_gpu_hours_budget": org.monthly_gpu_hours, "tokens_in": int(tin), "tokens_out": int(tout),
    }


@router.put("/orgs/{org_id}/quota")
def set_quota(org_id: str, body: QuotaUpdate, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    # Quotas are set by platform operators, not by the org being limited.
    admins = {e.strip().lower() for e in settings.admin_emails.split(",") if e.strip()}
    if user.email.lower() not in admins:
        raise HTTPException(403, "Only platform admins can change quotas")
    org = db.get(m.Org, org_id)
    if not org:
        raise HTTPException(404, "Not found")
    if body.gpu_quota is not None:
        org.gpu_quota = body.gpu_quota
    if body.monthly_gpu_hours is not None:
        org.monthly_gpu_hours = body.monthly_gpu_hours
    audit(db, user.id, "quota.set", org_id, **body.model_dump(exclude_none=True))
    db.commit()
    return {"gpu_quota": org.gpu_quota, "monthly_gpu_hours": org.monthly_gpu_hours}


@router.get("/orgs/{org_id}/audit")
def audit_log(org_id: str, limit: int = 100, user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    require_org(db, user, org_id, "admin")
    rows = db.query(m.AuditLog).order_by(m.AuditLog.created_at.desc()).limit(min(limit, 500)).all()
    # Only entries whose resource or actor belongs to this org's members/projects.
    member_ids = {mem.user_id for mem in db.query(m.Membership).filter_by(org_id=org_id)}
    return [
        {"actor": r.actor, "action": r.action, "resource": r.resource, "detail": r.detail,
         "at": r.created_at.isoformat()}
        for r in rows if r.actor in member_ids
    ]
