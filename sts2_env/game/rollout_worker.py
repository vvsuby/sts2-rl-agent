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
        # Decisions with no candidate (nothing mapped) are stepped with the env's default.
        e = env.entities()
        while len(e["cand_action"]) == 0:
            _, r, term, trunc, info = env.step(int(np.flatnonzero(env.action_masks())[0]))
            reward += r
            if term or trunc:
                return e, reward, True, info
            e = env.entities()
        return e, reward, False, None

    fresh()
    conn.send(observe(0.0))
    while True:
        a = conn.recv()
        if a is None:
            env.close()
            return
        _, r, term, trunc, info = env.step(int(a))
        if term or trunc:
            fresh()
            e, _, _, _ = observe(0.0)
            conn.send((e, r, True, {k: info[k] for k in ("floor", "player_won", "engine_error", "act")}))
        else:
            conn.send(observe(r))
