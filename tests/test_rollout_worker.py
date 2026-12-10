import threading
from multiprocessing import Pipe

import numpy as np

import sts2_env.game.env as env_mod
from sts2_env.game.rollout_worker import worker


class FakeEnv:
    """Each run: one decision with a candidate, then a no-candidate decision whose default step ends the run
    (the Crystal Sphere case: every option a no-op, run ended as an engine error)."""

    boss_save_dir = None  # no boss restarts
    start_floor = 0

    def __init__(self, **_):
        self.t = 0

    def reset(self, options=None):
        self.t = 0

    def entities(self):
        return {"cand_action": np.array([5]) if self.t == 0 else np.array([], dtype=int)}

    def action_masks(self):
        return np.array([True])

    def step(self, a):
        self.t += 1
        end = self.t == 2
        return None, 1.0, end, False, {"floor": 3, "player_won": False, "engine_error": end, "act": 1}

    def close(self):
        pass


def test_run_ending_in_no_candidate_step_starts_a_fresh_run(monkeypatch):
    monkeypatch.setattr(env_mod, "STS2GameEnv", FakeEnv)
    parent, child = Pipe()
    th = threading.Thread(target=worker, args=(child, {}, 0, 10_000_000), daemon=True)
    th.start()
    assert parent.poll(10), "worker died"
    e, r, done, ep = parent.recv()
    assert len(e["cand_action"]) == 1 and not done
    parent.send(5)
    assert parent.poll(10), "worker died"
    e, r, done, ep = parent.recv()
    assert done and ep["engine_error"] and r == 2.0
    assert len(e["cand_action"]) == 1  # the next run's first decision, never an empty observation
    parent.send(None)
    th.join(5)
