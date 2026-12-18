import threading
from multiprocessing import Pipe

import numpy as np

import sts2_env.game.env as env_mod
from sts2_env.game.rollout_worker import worker


class FakeEnv:
    """Each run: one decision with a choice, then a no-candidate decision whose default step ends the run
    (the Crystal Sphere case: every option a no-op, run ended as an engine error)."""

    boss_save_dir = None  # no boss restarts
    start_floor = 0
    CANDS = ([5, 6], [])  # candidates at step 0, 1, ...
    resets: list = []

    def __init__(self, **_):
        self.t = 0
        self.ascension_level = 10

    def reset(self, options=None):
        self.t = 0
        self.ascension_level = (options or {}).get("ascension", 10)
        type(self).resets.append(options)

    def entities(self):
        return {"cand_action": np.array(self.CANDS[min(self.t, len(self.CANDS) - 1)], dtype=int)}

    def action_masks(self):
        return np.array([True])

    def step(self, a):
        self.t += 1
        end = self.t == len(self.CANDS)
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
    assert len(e["cand_action"]) == 2 and not done
    parent.send(5)
    assert parent.poll(10), "worker died"
    e, r, done, ep = parent.recv()
    assert done and ep["engine_error"] and r == 2.0
    assert len(e["cand_action"]) == 2  # the next run's first decision, never an empty observation
    parent.send(None)
    th.join(5)


def test_steps_with_one_candidate_are_taken_without_asking(monkeypatch):
    class OneWayFirst(FakeEnv):  # the only map node, then a real choice, then the end
        CANDS = ([7], [5, 6], [])
    monkeypatch.setattr(env_mod, "STS2GameEnv", OneWayFirst)
    parent, child = Pipe()
    th = threading.Thread(target=worker, args=(child, {}, 0, 10_000_000), daemon=True)
    th.start()
    assert parent.poll(10), "worker died"
    e, r, done, ep = parent.recv()
    assert e["cand_action"].tolist() == [5, 6] and r == 1.0 and not done  # the lone step's reward is kept
    parent.send(None)
    th.join(5)


def test_fresh_runs_take_their_ascension_from_the_learners_file(monkeypatch, tmp_path):
    import json
    path = tmp_path / "ascension.json"
    path.write_text(json.dumps({"probs": [0, 0, 0, 1] + [0] * 7}))
    class Recorded(FakeEnv):
        resets: list = []
    monkeypatch.setattr(env_mod, "STS2GameEnv", Recorded)
    parent, child = Pipe()
    th = threading.Thread(target=worker, args=(child, {"ascension_file": str(path)}, 0, 10_000_000), daemon=True)
    th.start()
    assert parent.poll(10), "worker died"
    parent.recv()
    parent.send(5)
    assert parent.poll(10), "worker died"
    e, r, done, ep = parent.recv()
    assert done and ep["ascension"] == 3 and all(o["ascension"] == 3 for o in Recorded.resets)
    parent.send(None)
    th.join(5)
