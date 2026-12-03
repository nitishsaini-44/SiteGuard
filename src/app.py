"""Task 4 Demo: FastAPI service (/, /meta, /warn, /health) + SiteGuard Web Console.

Run FastAPI server (serves both API and frontend console at http://localhost:8000/):
    python -m uvicorn src.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.retrieval import HybridAccidentRetriever
from src.schema import ACTIVITY_VALUES
from src.warn import DEFAULT_GROQ_MODEL, generate_warning, load_env_file

load_env_file()
DEFAULT_INDEX_MODE: Literal["eval", "demo"] = "eval"
FRONTEND_HTML_PATH = Path(__file__).resolve().parent / "static" / "index.html"


@lru_cache(maxsize=2)
def get_retriever(mode: str = DEFAULT_INDEX_MODE) -> HybridAccidentRetriever:
    """Lazy-load and cache the hybrid retrieval index per mode ('eval' or 'demo')."""
    return HybridAccidentRetriever.build_or_load(mode=mode)


class WarnRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=400, description="One-sentence planned activity.")
    mode: Literal["eval", "demo"] = Field(
        default=DEFAULT_INDEX_MODE,
        description="Index mode: 'eval' (dev pool only) or 'demo' (full corpus).",
    )
    activity: Optional[str] = Field(default=None, description="Optional activity filter.")
    top_k: int = Field(default=3, ge=1, le=5)
    use_llm: bool = Field(
        default=False,
        description="Optional Groq open-weight synthesis (requires GROQ_API_KEY in .env).",
    )
    llm_model: str = Field(default=DEFAULT_GROQ_MODEL)
    groq_api_key: Optional[str] = Field(default=None, repr=False)


app = FastAPI(
    title="Pre-Task Construction Safety Warning API",
    description="On-prem grounded OSHA accident retrieval & preventive control recommender.",
    version="1.0.0",
)


@app.get("/", response_class=HTMLResponse)
def root() -> HTMLResponse:
    """Serve the FastAPI web console frontend."""
    return HTMLResponse(content=FRONTEND_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/meta")
def meta() -> dict:
    """Expose controlled activity list, model metadata, modes, and .env key status."""
    load_env_file()
    return {
        "activities": list(ACTIVITY_VALUES),
        "default_groq_model": DEFAULT_GROQ_MODEL,
        "default_mode": DEFAULT_INDEX_MODE,
        "available_modes": ["eval", "demo"],
        "groq_configured": bool(os.getenv("GROQ_API_KEY", "").strip()),
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "default_mode": DEFAULT_INDEX_MODE}


@app.post("/warn")
def warn_endpoint(req: WarnRequest) -> dict:
    retriever = get_retriever(req.mode)
    try:
        result = generate_warning(
            query=req.query,
            retriever=retriever,
            top_k=req.top_k,
            activity_filter=req.activity,
            use_llm=req.use_llm,
            llm_provider="groq",
            llm_model=req.llm_model,
            groq_api_key=req.groq_api_key,
        )
        result["index_mode"] = req.mode
        return result
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except requests.HTTPError as exc:
        detail = exc.response.text if exc.response is not None else str(exc)
        raise HTTPException(status_code=502, detail=f"Groq API error: {detail}") from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Upstream request error: {exc}") from exc
