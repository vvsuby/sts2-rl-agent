"""Engine worker process for PPO collection. Kept free of torch: on Windows every process that imports
torch commits ~1.6 GB of virtual memory, and 16 workers alone hit the system commit limit."""
from __future__ import annotations

import logging

import numpy as np


def worker(conn, env_kwargs: dict, seed: int, seed_min: int) -> None:
    logging.disable(logging.WARNING)
    from sts2_env.game.env import STS2GameEnv
    env = STS2GameEnv(**env_kwargs)
    rng = np.random.default_rng(seed)
    draw = lambda: str(int(rng.integers(seed_min, 1 << 30)))  # never an evaluation seed
    upcoming = [draw()]

    def fresh():
        cur, upcoming[0] = upcoming[0], draw()
        env.reset(options={"run_seed": cur, "next_run_seed": upcoming[0]})

    def observe(reward):
        """(obs with candidates, reward, done, episode info). A run that ends, also during the
        no-candidate steps (stepped with the env's default), is followed by a fresh one, so the
        returned obs always has a candidate."""
        while True:
            e = env.entities()
            if len(e["cand_action"]):
                return e, reward, False, None
            _, r, term, trunc, info = env.step(int(np.flatnonzero(env.action_masks())[0]))
            reward += r
            if term or trunc:
                return end(reward, info)

    def end(reward, info):
        fresh()
        e, _, _, _ = observe(0.0)
        return e, reward, True, {k: info.get(k) for k in ("floor", "player_won", "engine_error", "act")}

    fresh()
    conn.send(observe(0.0))
    while True:
        a = conn.recv()
        if a is None:
            env.close()
            return
        _, r, term, trunc, info = env.step(int(a))
        conn.send(end(r, info) if term or trunc else observe(r))
