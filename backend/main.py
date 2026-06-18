"""FastAPI application entry point."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from jinja2 import Environment, FileSystemLoader, select_autoescape

from backend.config import settings


# ---- App creation ----

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: ensure storage directories exist and clean up clients."""
    base = Path(settings.storage_dir)
    for sub in ("uploads", "masks", "controls", "outputs", "reports"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    yield
    from backend.services.orchestrator import orchestrator
    await orchestrator.shutdown()


app = FastAPI(
    title="生图Demo2 - E-Commerce Product Image Generator",
    version="0.1.0",
    lifespan=lifespan,
)


# ---- API Routes ----

from backend.api.upload import router as upload_router
from backend.api.analysis import router as analysis_router
from backend.api.generation import router as generation_router
from backend.api.templates import router as templates_router
from backend.api.results import router as results_router

app.include_router(upload_router)
app.include_router(analysis_router)
app.include_router(generation_router)
app.include_router(templates_router)
app.include_router(results_router)


# ---- Static & Templates ----

BASE_DIR = Path(__file__).resolve().parent
static_dir = BASE_DIR / "static"
if static_dir.is_dir():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

_jinja_env = Environment(
    loader=FileSystemLoader(str(BASE_DIR / "templates")),
    autoescape=select_autoescape(["html", "xml"]),
)


def _render(template_name: str, **context: object) -> str:
    """Render a Jinja2 template to string (avoids Starlette's Jinja2 cache issues)."""
    tpl = _jinja_env.get_template(template_name)
    return tpl.render(**context)


# ---- Health ----

@app.get("/api/health")
async def health():
    return {"status": "ok"}


# ---- Frontend Pages ----

@app.get("/")
async def index():
    return HTMLResponse(_render("index.html"))


@app.get("/analysis/{job_id}")
async def analysis_page(job_id: str):
    return HTMLResponse(_render("analysis.html", job_id=job_id))


@app.get("/results/{job_id}")
async def results_page(job_id: str):
    return HTMLResponse(_render("results.html", job_id=job_id))
