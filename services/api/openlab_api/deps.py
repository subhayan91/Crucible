from fastapi import Depends, HTTPException, Request
from sqlalchemy.orm import Session

from . import models as m
from .db import get_db
from .security import decode_token

ROLE_RANK = {"viewer": 0, "member": 1, "admin": 2, "owner": 3}


def current_user(request: Request, db: Session = Depends(get_db)) -> m.User:
    auth = request.headers.get("authorization", "")
    if not auth.lower().startswith("bearer "):
        raise HTTPException(401, "Missing bearer token")
    uid = decode_token(auth[7:])
    user = db.get(m.User, uid) if uid else None
    if not user:
        raise HTTPException(401, "Invalid or expired token")
    return user


def role_in_org(db: Session, user_id: str, org_id: str) -> str | None:
    mem = (
        db.query(m.Membership)
        .filter(m.Membership.user_id == user_id, m.Membership.org_id == org_id)
        .first()
    )
    return mem.role if mem else None


def require_org(db: Session, user: m.User, org_id: str, min_role: str = "viewer") -> m.Org:
    org = db.get(m.Org, org_id)
    role = role_in_org(db, user.id, org_id) if org else None
    # 404 (not 403) for non-members so org/project ids can't be probed.
    if not org or role is None:
        raise HTTPException(404, "Not found")
    if ROLE_RANK[role] < ROLE_RANK[min_role]:
        raise HTTPException(403, f"Requires {min_role} role")
    return org


def require_project(
    db: Session, user: m.User, project_id: str, min_role: str = "viewer"
) -> m.Project:
    project = db.get(m.Project, project_id)
    if not project:
        raise HTTPException(404, "Not found")
    require_org(db, user, project.org_id, min_role)
    return project


def audit(db: Session, actor: str, action: str, resource: str, **detail):
    db.add(m.AuditLog(actor=actor, action=action, resource=resource, detail=detail))
