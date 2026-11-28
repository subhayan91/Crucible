from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy.orm import Session

from .. import models as m
from ..config import settings
from ..db import get_db
from ..deps import audit, current_user
from ..security import create_token, hash_password, verify_password

router = APIRouter(prefix="/api/v1", tags=["auth"])


class Register(BaseModel):
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    password: str = Field(min_length=8)
    name: str = ""
    org_name: str | None = None
    plan: str = "academic"


class Login(BaseModel):
    email: str
    password: str


def _user_out(db: Session, u: m.User) -> dict:
    orgs = (
        db.query(m.Org, m.Membership.role)
        .join(m.Membership, m.Membership.org_id == m.Org.id)
        .filter(m.Membership.user_id == u.id)
        .all()
    )
    return {
        "id": u.id, "email": u.email, "name": u.name,
        "orgs": [{"id": o.id, "name": o.name, "role": r, "plan": o.plan} for o, r in orgs],
    }


@router.post("/auth/register", status_code=201)
def register(body: Register, db: Session = Depends(get_db)):
    email = body.email.lower()
    if db.query(m.User).filter(m.User.email == email).first():
        raise HTTPException(409, "Email already registered")
    if body.plan not in ("academic", "enterprise", "free"):
        raise HTTPException(422, "plan must be academic, enterprise or free")
    user = m.User(email=email, name=body.name, password_hash=hash_password(body.password))
    db.add(user)
    db.flush()
    org = m.Org(
        name=body.org_name or f"{body.name or email.split('@')[0]}'s Lab",
        plan=body.plan, gpu_quota=settings.default_gpu_quota,
    )
    db.add(org)
    db.flush()
    db.add(m.Membership(user_id=user.id, org_id=org.id, role="owner"))
    audit(db, user.id, "user.register", user.id, org_id=org.id)
    db.commit()
    return {"token": create_token(user.id), "user": _user_out(db, user)}


@router.post("/auth/login")
def login(body: Login, db: Session = Depends(get_db)):
    user = db.query(m.User).filter(m.User.email == body.email.lower()).first()
    if not user or not verify_password(body.password, user.password_hash):
        raise HTTPException(401, "Invalid email or password")
    audit(db, user.id, "user.login", user.id)
    db.commit()
    return {"token": create_token(user.id), "user": _user_out(db, user)}


@router.get("/me")
def me(user: m.User = Depends(current_user), db: Session = Depends(get_db)):
    return _user_out(db, user)
