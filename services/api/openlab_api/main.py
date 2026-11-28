import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .db import init_db
from .routers import assets, auth, projects, runs, serving
from .worker import start_background


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO)
    init_db()
    stop = start_background() if settings.run_worker else None
    yield
    if stop:
        stop.set()


app = FastAPI(title="OpenLab API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
)
for r in (auth.router, projects.router, assets.router, runs.router, serving.router):
    app.include_router(r)


@app.get("/healthz")
def healthz():
    return {"ok": True, "runner_mode": settings.runner_mode, "executor": settings.executor}
