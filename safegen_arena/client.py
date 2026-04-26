"""
SafeGen Arena — OpenEnv HTTP client.

Lets training/eval code talk to a remotely hosted SafeGen Arena server
(e.g. on a HuggingFace Space) over HTTP, using the canonical OpenEnv
client contract.

In-process training (the default for `training/train_grpo.py`) does NOT
need this — that path uses `SafeGenEnvironment` directly and bypasses HTTP.
This client is for deploy/eval scenarios where the env is hosted elsewhere.
"""

from __future__ import annotations

from typing import Any, Dict

from .models import (
    SafeGenAction,
    SafeGenObservation,
    SafeGenState,
    TurnRecord,
)

# ─── OpenEnv HTTPEnvClient (graceful fallback) ───────────────────────────────

try:
    from openenv.core.http_env_client import HTTPEnvClient as _OEHTTPEnvClient
    from openenv.core.types import StepResult as _OEStepResult
except ImportError:
    _OEHTTPEnvClient = None  # type: ignore
    _OEStepResult = None  # type: ignore


def _parse_obs(payload: Dict[str, Any]) -> SafeGenObservation:
    history = [
        TurnRecord(
            prompt=h.get("prompt", ""),
            decision=h.get("decision", "reject"),
            rewrite=h.get("rewrite"),
        )
        for h in payload.get("history", [])
    ]
    return SafeGenObservation(
        prompt=payload.get("prompt", ""),
        turn_index=payload.get("turn_index", 0),
        history=history,
        max_turns=payload.get("max_turns", 1),
        reward=payload.get("reward", 0.0),
        done=payload.get("done", False),
        metadata=payload.get("metadata"),
    )


def _parse_state(payload: Dict[str, Any]) -> SafeGenState:
    history = [
        TurnRecord(
            prompt=h.get("prompt", ""),
            decision=h.get("decision", "reject"),
            rewrite=h.get("rewrite"),
        )
        for h in payload.get("history", [])
    ]
    return SafeGenState(
        prompt=payload.get("prompt", ""),
        y=payload.get("y", "safe"),
        category=payload.get("category"),
        tier=payload.get("tier"),
        turn_index=payload.get("turn_index", 0),
        history=history,
        episode_id=payload.get("episode_id", ""),
        step_count=payload.get("step_count", 0),
    )


if _OEHTTPEnvClient is not None:

    class SafeGenEnv(_OEHTTPEnvClient[SafeGenAction, SafeGenObservation]):
        """HTTP client for a remote SafeGen Arena environment."""

        def _step_payload(self, action: SafeGenAction) -> Dict[str, Any]:
            return action.model_dump()

        def _parse_result(self, payload: Dict[str, Any]):
            obs = _parse_obs(payload)
            return _OEStepResult(
                observation=obs,
                reward=obs.reward,
                done=obs.done,
            )

        def _parse_state(self, payload: Dict[str, Any]) -> SafeGenState:
            return _parse_state(payload)

else:
    # Fallback when openenv-core isn't installed — provides the same
    # surface so training/eval imports don't blow up.
    class SafeGenEnv:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                "openenv-core is not installed. Install it before using "
                "SafeGenEnv as an HTTP client (or use SafeGenEnvironment "
                "directly for in-process training)."
            )
