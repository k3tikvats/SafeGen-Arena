"""SafeGen Arena — server-side OpenEnv components.

Contains the `Environment` subclass, the FastAPI app built via OpenEnv's
`create_fastapi_app`, the Dockerfile, and the env-scoped requirements set.
"""

from .environment import SafeGenEnvironment

__all__ = ["SafeGenEnvironment"]
