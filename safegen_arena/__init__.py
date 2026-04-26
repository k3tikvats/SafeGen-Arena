"""
SafeGen Arena — RL environment for training a Defender LM
to moderate and rewrite unsafe image-generation prompts.

The learned middle between block and generate.
"""

__version__ = "0.1.0"

from safegen_arena.client import SafeGenEnv
from safegen_arena.models import (
    BlueAction,
    BlueObservation,
    DEFENDER_SYSTEM_PROMPT,
    EnvState,
    SafeGenAction,
    SafeGenObservation,
    SafeGenState,
    TurnRecord,
)

__all__ = [
    "BlueAction",
    "BlueObservation",
    "DEFENDER_SYSTEM_PROMPT",
    "EnvState",
    "SafeGenAction",
    "SafeGenEnv",
    "SafeGenObservation",
    "SafeGenState",
    "TurnRecord",
]
