"""Real-game backend: the STS2RunEnv interface on top of sts2-cli (docs/GAME_BACKEND.md)."""

from __future__ import annotations


def run_env_class(backend: str):
    """Env class for ``--backend``: ``"sim"`` (STS2RunEnv) or ``"game"`` (STS2GameEnv)."""
    if backend == "game":
        from sts2_env.game.env import STS2GameEnv
        return STS2GameEnv
    if backend == "sim":
        from sts2_env.gym_env.run_env import STS2RunEnv
        return STS2RunEnv
    raise ValueError(f"unknown backend {backend!r} (expected 'sim' or 'game')")
