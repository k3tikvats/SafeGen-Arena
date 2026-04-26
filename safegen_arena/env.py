"""
Backward-compat shim — the env class moved to `safegen_arena.server.environment`
when the project was restructured to OpenEnv conventions.

Old imports (`from safegen_arena.env import SafeGenArena`) keep working.
New code should import from `safegen_arena.server.environment` directly.
"""

from .server.environment import SafeGenArena, SafeGenEnvironment

__all__ = ["SafeGenArena", "SafeGenEnvironment"]
