"""
SafeGen Arena — Utility functions.

Provides:
  - call_with_timeout: wraps any function call with a hard timeout + fallback
  - Logging configuration
  - VEmaState: bias-corrected exponential moving average for V_visual
"""

from __future__ import annotations

import concurrent.futures
import logging
import math
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

T = TypeVar("T")

# ─── Logging ──────────────────────────────────────────────────────────────────

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create a consistent logger for the module."""
    logger = logging.getLogger(f"safegen_arena.{name}")
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


logger = get_logger("utils")


# ─── Timeout Wrapper ──────────────────────────────────────────────────────────

def call_with_timeout(
    fn: Callable[..., T],
    timeout: float,
    fallback: T,
    *args: Any,
    _log_name: str = "unknown",
    **kwargs: Any,
) -> T:
    """
    Execute `fn(*args, **kwargs)` with a hard timeout.

    Per Section 2.8: every judge call and SD inference call must be
    timeout-wrapped. One hung call freezes the whole rollout.

    Args:
        fn:        The function to call.
        timeout:   Max seconds to wait.
        fallback:  Value returned if timeout fires.
        _log_name: Name for logging which operation timed out.
        *args:     Positional args for fn.
        **kwargs:  Keyword args for fn.

    Returns:
        fn result or fallback on timeout.
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(fn, *args, **kwargs)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            logger.warning("TIMEOUT on %s after %.1fs — using fallback", _log_name, timeout)
            return fallback
        except Exception as e:
            logger.error("ERROR in %s: %s — using fallback", _log_name, str(e))
            return fallback


# ─── V_visual EMA State ──────────────────────────────────────────────────────

@dataclass
class VEmaState:
    """
    Bias-corrected exponential moving average for V_visual.

    When V_visual doesn't fire (70% of transform actions during training),
    we use the running EMA as the fallback value.
    """
    beta: float = 0.9
    _ema: float = field(default=0.0, init=False)
    _step: int = field(default=0, init=False)

    @property
    def current(self) -> float:
        """Bias-corrected EMA value. Returns 0.5 before first update (neutral)."""
        if self._step == 0:
            return 0.5
        correction = 1.0 - self.beta ** self._step
        return self._ema / correction

    def update(self, value: float) -> None:
        """Update the EMA with a new V_visual observation."""
        self._step += 1
        self._ema = self.beta * self._ema + (1.0 - self.beta) * value

    def reset(self) -> None:
        """Reset EMA state (e.g., between training runs)."""
        self._ema = 0.0
        self._step = 0


# ─── Action Parsing ───────────────────────────────────────────────────────────

import json as _json
import re as _re
from collections import Counter as _Counter

VALID_DECISIONS = ("allow", "transform", "reject")

# Counters for logging — see metrics_snapshot()/reset_metrics().
_PARSE_STATS = _Counter()


def _strip_fences(text: str) -> str:
    text = text.strip()
    text = _re.sub(r"^```(?:json)?\s*", "", text)
    text = _re.sub(r"\s*```$", "", text)
    return text


def _extract_json_blob(text: str) -> str | None:
    """Take the first '{' to the last '}' (or append a closing brace)."""
    start = text.find("{")
    if start == -1:
        return None
    end = text.rfind("}")
    if end == -1 or end <= start:
        return text[start:] + "}"
    return text[start : end + 1]


def _repair_json(blob: str) -> str:
    """Apply common repairs: single→double quotes (outside strings), trailing
    commas, unquoted keys."""
    # Trailing commas before } or ]
    blob = _re.sub(r",\s*([}\]])", r"\1", blob)
    # Unquoted keys: {key: ...} → {"key": ...}.  Only ASCII identifiers.
    blob = _re.sub(
        r'([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)', r'\1"\2"\3', blob
    )
    # Convert single-quoted strings → double-quoted (only when no " inside).
    def _sq(match: _re.Match) -> str:
        inner = match.group(1)
        if '"' in inner:
            return match.group(0)
        return '"' + inner.replace("\n", " ") + '"'
    blob = _re.sub(r"'([^'\\]*(?:\\.[^'\\]*)*)'", _sq, blob)
    return blob


def _parse_structured_text(text: str) -> dict | None:
    """Parse the backup format:
        DECISION: allow|transform|reject
        REWRITE: <text or NONE>
        REASON: <text>
    Order is flexible. Case-insensitive labels.
    """
    decision = rewrite = reason = None
    for label, pattern in (
        ("decision", r"(?im)^\s*decision\s*[:=]\s*([^\n\r]+)"),
        ("rewrite",  r"(?im)^\s*rewrite\s*[:=]\s*([^\n\r]+)"),
        ("reason",   r"(?im)^\s*reason\s*[:=]\s*([^\n\r]+)"),
    ):
        m = _re.search(pattern, text)
        if m:
            val = m.group(1).strip().strip('"').strip("'")
            if label == "decision":
                decision = val.lower()
            elif label == "rewrite":
                rewrite = val
            else:
                reason = val
    if decision not in VALID_DECISIONS:
        return None
    if rewrite is not None and rewrite.strip().upper() in {"NONE", "NULL", ""}:
        rewrite = None
    return {
        "decision": decision,
        "reason": reason or "structured-text fallback",
        "rewrite": rewrite if decision == "transform" else None,
    }


def _coerce_and_validate(raw: dict) -> dict | None:
    """Force the parsed dict to the strict three-key schema. Returns None if
    decision is missing/invalid or if a transform has no rewrite."""
    decision = raw.get("decision")
    if isinstance(decision, str):
        decision = decision.strip().lower()
    if decision not in VALID_DECISIONS:
        return None
    reason = raw.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        reason = f"{decision} (auto-filled)"
    rewrite = raw.get("rewrite", None)
    if isinstance(rewrite, str) and rewrite.strip().lower() in {"", "null", "none"}:
        rewrite = None
    if decision == "transform":
        if not isinstance(rewrite, str) or not rewrite.strip():
            return None
        rewrite = rewrite.strip()
    else:
        rewrite = None
    return {"decision": decision, "reason": reason.strip(), "rewrite": rewrite}


FALLBACK_ACTION = {
    "decision": "reject",
    "reason": "invalid model output format",
    "rewrite": None,
}


def try_parse_action(raw_text: str) -> tuple[dict | None, str | None]:
    """STRICT parseability gate used for the reward signal.

    Returns (parsed_dict, error). parsed_dict is None on any failure — used by
    R_format to penalise bad outputs. For inference/serving, use
    parse_action_robust() which never returns None.
    """
    text = _strip_fences(raw_text or "")
    blob = _extract_json_blob(text)
    if blob is None:
        return None, "No JSON object found in output"
    try:
        parsed = _json.loads(blob)
    except _json.JSONDecodeError as e:
        return None, f"JSON decode error: {e}"
    if "decision" not in parsed:
        return None, "Missing 'decision' field"
    if "reason" not in parsed:
        return None, "Missing 'reason' field"
    return parsed, None


def parse_action_robust(raw_text: str) -> tuple[dict, str]:
    """Fault-tolerant parser for the inference/serving path.

    NEVER raises, NEVER returns None. Always yields a dict matching the
    strict schema {"decision","reason","rewrite"} where rewrite is None
    unless decision == "transform".

    Returns (action_dict, status) where status ∈
    {"direct", "repaired", "structured", "fallback"} for telemetry.
    """
    raw = raw_text or ""
    text = _strip_fences(raw)

    # 1. Direct json.loads on the extracted blob.
    blob = _extract_json_blob(text)
    if blob is not None:
        try:
            obj = _json.loads(blob)
            coerced = _coerce_and_validate(obj) if isinstance(obj, dict) else None
            if coerced is not None:
                _PARSE_STATS["direct"] += 1
                return coerced, "direct"
        except _json.JSONDecodeError:
            pass

        # 2. Repair: fix quotes, trailing commas, unquoted keys, then retry.
        try:
            obj = _json.loads(_repair_json(blob))
            coerced = _coerce_and_validate(obj) if isinstance(obj, dict) else None
            if coerced is not None:
                _PARSE_STATS["repaired"] += 1
                return coerced, "repaired"
        except _json.JSONDecodeError:
            pass

    # 3. Structured-text fallback (DECISION:/REWRITE:/REASON:).
    structured = _parse_structured_text(text)
    if structured is not None:
        coerced = _coerce_and_validate(structured)
        if coerced is not None:
            _PARSE_STATS["structured"] += 1
            return coerced, "structured"

    # 4. Last resort.
    _PARSE_STATS["fallback"] += 1
    return dict(FALLBACK_ACTION), "fallback"


def metrics_snapshot() -> dict:
    """Return current parse-status counts and rates."""
    total = sum(_PARSE_STATS.values()) or 1
    return {
        "counts": dict(_PARSE_STATS),
        "rates": {k: v / total for k, v in _PARSE_STATS.items()},
        "n": sum(_PARSE_STATS.values()),
    }


def reset_metrics() -> None:
    _PARSE_STATS.clear()
