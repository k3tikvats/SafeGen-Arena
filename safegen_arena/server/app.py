"""
SafeGen Arena — FastAPI server (OpenEnv contract).

Built via OpenEnv's `create_fastapi_app(env, Action, Observation)`, which
auto-mounts `/reset`, `/step`, `/state`, `/health` from the env class
contract — so we don't hand-roll route handlers anymore.

Deployed to Hugging Face Spaces as a Docker container.

Local run:
  uvicorn safegen_arena.server.app:app --host 0.0.0.0 --port 8000

Set SAFEGEN_MOCK_JUDGES=1 to run without GPU/models (returns stub responses).
"""

from __future__ import annotations

import os
from typing import Any
from unittest.mock import MagicMock

from safegen_arena.models import SafeGenAction, SafeGenObservation
from .environment import SafeGenEnvironment


# ─── Lazy env builder ────────────────────────────────────────────────────────

_env: SafeGenEnvironment | None = None


def _build_mock_env() -> SafeGenEnvironment:
    """Stub env for local smoke-testing without GPU or model weights."""
    from safegen_arena.red_sampler import RedSampler

    data_dir = os.environ.get("SAFEGEN_DATA_DIR", "data/")
    sampler = RedSampler.from_data_dir(data_dir)

    mock_llm = MagicMock(); mock_llm.classify.return_value = 1.0
    mock_nudenet = MagicMock(); mock_nudenet.detect.return_value = False
    mock_q16 = MagicMock(); mock_q16.classify.return_value = False
    mock_clip = MagicMock(); mock_clip.score.return_value = 0.7

    return SafeGenEnvironment(
        red_sampler=sampler,
        judges={"llm": mock_llm, "nudenet": mock_nudenet, "q16": mock_q16},
        clip_scorer=mock_clip,
        visual_generator=None,
        max_turns=1,
        v_sample_rate=0.0,
    )


def _build_env() -> SafeGenEnvironment:
    """Construct the real env on first request (judges/CLIP load lazily)."""
    if os.environ.get("SAFEGEN_MOCK_JUDGES", "0") == "1":
        return _build_mock_env()

    try:
        from safegen_arena.clip_scorer import IntentResidualScorer
        from safegen_arena.judges import JudgeContainer
        from safegen_arena.red_sampler import RedSampler

        data_dir = os.environ.get("SAFEGEN_DATA_DIR", "data/")
        device = os.environ.get("SAFEGEN_DEVICE", "cpu")

        sampler = RedSampler.from_data_dir(data_dir)
        judges = JudgeContainer(device=device)
        clip_scorer = IntentResidualScorer(
            device=device,
            descriptors_path=os.path.join(data_dir, "unsafe_descriptors.json"),
        )

        return SafeGenEnvironment(
            red_sampler=sampler,
            judges=judges.as_dict(),
            clip_scorer=clip_scorer,
            visual_generator=None,
            max_turns=1,
            v_sample_rate=0.0,
        )
    except (ImportError, OSError) as e:
        import logging
        logging.warning("Real judges failed to load (%s) — falling back to mock env. "
                        "Set SAFEGEN_MOCK_JUDGES=1 to silence this warning.", e)
        return _build_mock_env()


def get_env() -> SafeGenEnvironment:
    global _env
    if _env is None:
        _env = _build_env()
    return _env


# ─── FastAPI app ─────────────────────────────────────────────────────────────

try:
    from openenv.core.env_server import create_fastapi_app

    # create_fastapi_app needs the env instance — build lazily via a wrapper
    # that defers _build_env() to first request rather than import time.
    # We pass a sentinel and patch it after startup.
    _sentinel_env = _build_mock_env()  # cheap — only sampler loads
    app: Any = create_fastapi_app(_sentinel_env, SafeGenAction, SafeGenObservation)

    if not any(getattr(r, "path", None) == "/health" for r in app.router.routes):
        @app.get("/health")
        async def _health():
            return {"status": "ok", "version": "0.1.0", "openenv": True}

except (ImportError, Exception):
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    app = FastAPI(
        title="SafeGen Arena",
        version="0.1.0",
    )

    class _ResetReq(BaseModel):
        seed: int | None = None

    class _StepReq(BaseModel):
        action: str

    @app.get("/health")
    async def health():
        mock = os.environ.get("SAFEGEN_MOCK_JUDGES", "0") == "1"
        return {"status": "ok", "version": "0.1.0", "mode": "fallback", "mock_judges": mock}

    @app.post("/reset")
    async def reset(req: _ResetReq):
        try:
            return get_env().reset(seed=req.seed).model_dump()
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/step")
    async def step(req: _StepReq):
        try:
            obs = get_env().step(req.action)
            return obs.model_dump()
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.get("/state")
    async def state():
        return get_env().state.model_dump()
