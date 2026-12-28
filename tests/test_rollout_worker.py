import os
import threading
import time
from multiprocessing import Pipe
from types import SimpleNamespace

import numpy as np
import pytest

import sts2_env.game.env as env_mod
import sts2_env.game.rollout_worker as worker_mod
from sts2_env.game.rollout_worker import worker


class FakeEnv:
    """Each run: one decision with a choice, then a no-candidate decision whose default step ends the run
    (the Crystal Sphere case: every option a no-op, run ended as an engine error)."""

    boss_save_dir = None  # no boss restarts
    start_floor = start_group = 0
    CANDS = ([5, 6], [])  # candidates at step 0, 1, ...
    resets: list = []

    def __init__(self, **_):
        self.t = 0
        self.ascension_level = 10

    def reset(self, options=None):
        self.t = 0
        self.ascension_level = (options or {}).get("ascension", 10)
        type(self).resets.append(options)

    def entities(self, packed=False):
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


def test_no_saved_boss_state_takes_most_of_its_groups_restarts(monkeypatch, tmp_path):
    """worker, --restart-learn: a save weighs [p(1-p)]^k, but the ten heaviest of a group share one weight."""
    import json
    from collections import Counter
    names = [f"{i}_A10_a4_f48.save" for i in range(12)]
    for n in names:
        (tmp_path / n).write_text("")
    (tmp_path / "learn.json").write_text(json.dumps({n: 0.001 if i else 0.4 for i, n in enumerate(names)}))
    class Restarted(FakeEnv):
        resets: list = []
        boss_save_dir = str(tmp_path)
    monkeypatch.setattr(env_mod, "STS2GameEnv", Restarted)
    parent, child = Pipe()
    kw = {"boss_restart": 1.0, "restart_by_act": True, "restart_learn": 3.0}
    th = threading.Thread(target=worker, args=(child, kw, 1, 10_000_000), daemon=True)
    th.start()
    for _ in range(150):
        assert parent.poll(10), "worker died"
        parent.recv()
        parent.send(5)
    assert parent.poll(10), "worker died"
    parent.recv()
    parent.send(None)
    th.join(5)
    picks = Counter(os.path.basename(o["load_save"]) for o in Restarted.resets)
    assert len(picks) >= 10 and max(picks.values()) < 0.3 * sum(picks.values())


def test_a_save_trimmed_away_after_it_was_picked_is_replaced(monkeypatch, tmp_path):
    """worker.fresh: a save is picked a run ahead, from a listing up to 5 s old; one that is gone by then is not loaded."""
    for i in range(50):
        (tmp_path / f"{i}_A10_a1_f17.save").write_text("")
    class Restarted(FakeEnv):
        boss_save_dir = str(tmp_path)
        def reset(self, options=None):
            super().reset(options)
            if "load_save" in options:
                assert os.path.exists(options["load_save"])
                for f in sorted(os.listdir(tmp_path))[1:]:  # all but one go, the next run's too
                    os.remove(tmp_path / f)
    monkeypatch.setattr(env_mod, "STS2GameEnv", Restarted)
    parent, child = Pipe()
    th = threading.Thread(target=worker, args=(child, {"boss_restart": 1.0}, 1, 10_000_000), daemon=True)
    th.start()
    for _ in range(20):
        assert parent.poll(10), "worker died"
        parent.recv()
        parent.send(5)
    assert parent.poll(10), "worker died"
    parent.recv()
    parent.send(None)
    th.join(5)


def test_restart_act_weights_pick_the_act_groups_in_proportion(monkeypatch, tmp_path):
    """worker, --restart-by-act --restart-act-weights 1,1,4,1: the a3 saves get about 4 of every 5 restarts."""
    from collections import Counter
    for i in range(5):
        for act in ("a1", "a3"):
            (tmp_path / f"{i}_A10_{act}_f17.save").write_text("")
    class Restarted(FakeEnv):
        resets: list = []
        boss_save_dir = str(tmp_path)
    monkeypatch.setattr(env_mod, "STS2GameEnv", Restarted)
    parent, child = Pipe()
    kw = {"boss_restart": 1.0, "restart_by_act": True, "restart_act_weights": "1,1,4,1"}
    th = threading.Thread(target=worker, args=(child, kw, 1, 10_000_000), daemon=True)
    th.start()
    for _ in range(200):
        assert parent.poll(10), "worker died"
        parent.recv()
        parent.send(5)
    assert parent.poll(10), "worker died"
    parent.recv()
    parent.send(None)
    th.join(5)
    acts = Counter(os.path.basename(o["load_save"]).rsplit("_", 2)[1] for o in Restarted.resets if o and "load_save" in o)
    assert sum(acts.values()) >= 150 and 0.7 < acts["a3"] / sum(acts.values()) < 0.9


@pytest.mark.parametrize("strict", [False, True])
def test_shared_rows_give_every_worker_its_own_logits_and_keep_the_trajectories(monkeypatch, strict):
    """train_entity.SharedCollector: workers write observations of different sizes into shared rows, sample
    from what the acting model wrote back and hand over their own trajectories at each cut."""
    import json
    import sys
    from pathlib import Path

    import torch

    from sts2_env.game.entities import encode_entities
    from sts2_env.game.entity_model import SIZES, EntityPolicy, Flat
    from sts2_env.game.env import legal_actions
    sys.path.insert(0, "scripts")
    from train_entity import SharedCollector

    states = json.loads((Path(__file__).parent / "fixtures" / "game_states.json").read_text(encoding="utf-8"))
    enc = [encode_entities(s, legal_actions(s)) for s in states.values() if len(legal_actions(s)) > 1]
    assert len({len(e["tok_type"]) for e in enc}) > 2  # rows of different lengths share a forward

    class Canned(FakeEnv):
        seen = 0

        def __init__(self, **_):
            super().__init__()
            type(self).seen += 1
            self.i = 3 * type(self).seen  # each worker starts somewhere else

        def entities(self, packed=False):
            return dict(enc[(self.i + self.t) % len(enc)])

        def step(self, a):
            self.t += 1
            end = self.t == 5
            return None, float(a), end, False, {"floor": 3, "player_won": False, "engine_error": False, "act": 1}

    monkeypatch.setattr(env_mod, "STS2GameEnv", Canned)
    pack_all = worker_mod.flatten
    monkeypatch.setattr(worker_mod, "flatten", lambda obs: time.sleep(0.3 * len(obs) / 40) or pack_all(obs))  # 0.1 s for each worker's 13
    torch.manual_seed(0)
    model = EntityPolicy(**SIZES["student"]).eval()
    runs = []
    col = SharedCollector(3, {}, 0, 0.0, model, n_steps=40, spawn=lambda f, args: runs.append(args), threads=2)
    threading.Thread(target=worker_mod.workers, args=(runs,), daemon=True).start()  # as with --engines-per-worker 3
    col.strict, col.grace = strict, 0.01  # packing takes longer than the grace: announced, so waited for
    try:
        trajs, last, obs, count = col.cut()
        assert count["late"] == 0
        if strict:  # train_entity --alternate: after a cut the engines wait until the learner lets them go
            time.sleep(0.05)
            served = col.served
            time.sleep(0.05)
            assert col.hold and col.served == served
            col.hold = False
        again, _, _, _ = col.cut()
    finally:
        col.close()
    steps, obs = [t for tr in trajs.values() for t in tr], Flat(obs)
    assert len(obs) == len(steps)
    # a worker that reads its answer after the cut was called keeps that step for the next piece
    assert len(steps) >= 40 - 3 and count["rows"] >= 40 and set(last) == {0, 1, 2}
    actions = {e["cand_kind"].tobytes() + e["cand_src"].tobytes() + e["tok_id"].tobytes(): e["cand_action"] for e in enc}
    for j, t in list(enumerate(steps))[::3]:  # what a worker recorded is what the model says about that observation
        b = obs.batch(np.array([j]))
        logits, value = model(b)
        assert abs(float(torch.log_softmax(logits[0], -1)[t["k"]]) - t["logp"]) < 1e-4
        assert abs(float(value[0]) - t["value"]) < 1e-4
        key = b["cand_kind"].numpy().tobytes() + b["cand_src"].numpy().tobytes() + b["tok_id"].numpy().tobytes()
        assert t["reward"] == float(actions[key][t["k"]])  # the step it chose is the step it took
    assert sum(t["done"] for t in steps) == sum("ep" in t for t in steps) > 0
    assert len(col.episodes) == sum("ep" in t for tr in (trajs, again) for ts in tr.values() for t in ts)
    for i, tr in again.items():  # a cut hands over the value of the observation the next piece starts with
        assert tr and tr[0]["value"] == last[i]


def test_a_packed_observation_makes_the_same_batch():
    import json
    from pathlib import Path

    import torch

    from sts2_env.game.entities import PRIV_KEYS, encode_entities
    from sts2_env.game.entity_model import SIZES, EntityPolicy, Flat, collate
    from sts2_env.game.rollout_worker import flatten, pack
    model = EntityPolicy(**SIZES["student"]).eval()
    torch.nn.init.normal_(model.stat_emb.weight, std=0.1)
    states = json.loads((Path(__file__).parent / "fixtures" / "game_states.json").read_text(encoding="utf-8"))
    obs = [encode_entities(s, env_mod.legal_actions(s)) for s in states.values()]
    raw, packed = collate(obs, shape=(0, 64, 32)), collate([pack(e) for e in obs], shape=(0, 64, 32))
    assert raw.keys() == packed.keys() and all((raw[k] == packed[k]).all() for k in raw)
    assert raw["tok_num"].any() and raw["tok_num3"].any()
    size = lambda e: sum(x.nbytes for v in e.values() for x in (v if isinstance(v, tuple) else (v,)) if hasattr(x, "nbytes"))
    assert sum(size(pack(e)) for e in obs) < 0.4 * sum(size(e) for e in obs)
    # a rollout of several hand-overs, packed or not, some with the privileged critic's draw order: any batch of it
    obs[1].update({"p_" + k: obs[1][k][:3] for k in PRIV_KEYS}, explore=1.0)
    n, whole = len(obs), Flat([flatten(obs[:2]), flatten([pack(e) for e in obs[2:]]), flatten(obs)])
    assert len(whole) == 2 * n
    for ids in (np.arange(n), np.array([n + 1, 0, 1, n - 1]), np.array([2])):
        want, got = collate([(obs + obs)[j] for j in ids]), whole.batch(ids)
        assert all(torch.allclose(x, y, atol=1e-5) for x, y in zip(model(want), model(got)))
        stat, val = (want.pop(k).flatten(0, 1) for k in ("tok_stat", "tok_stat_val"))  # a batch has their entries as lists
        at = stat.nonzero(as_tuple=True)
        assert len(at[0]) and all(torch.equal(got.pop(k), x) for k, x in (("stat_at", at[0]), ("stat_id", stat[at]), ("stat_val", val[at])))
        assert want.keys() == got.keys() and ("p_mask" in got) == (1 in ids % n)
        assert all(want[k].dtype == got[k].dtype and (want[k] == got[k]).all() for k in want)


def test_a_cut_does_not_wait_for_a_worker_in_a_long_step(monkeypatch):
    """One worker's steps take 0.8 s now and then: the cut goes on without it after the grace period,
    and what it played comes with the next cut, in order and with nothing lost."""
    import json
    import sys
    import time
    from pathlib import Path

    import torch

    from sts2_env.game.entities import encode_entities
    from sts2_env.game.entity_model import SIZES, EntityPolicy
    from sts2_env.game.env import legal_actions
    sys.path.insert(0, "scripts")
    from train_entity import SharedCollector

    states = json.loads((Path(__file__).parent / "fixtures" / "game_states.json").read_text(encoding="utf-8"))
    enc = [encode_entities(s, legal_actions(s)) for s in states.values() if len(legal_actions(s)) > 1]

    class Slow(FakeEnv):
        made, nap = 0, 0.8

        def __init__(self, **_):
            super().__init__()
            self.me, self.n = type(self).made, 0
            type(self).made += 1

        def entities(self, packed=False):
            return dict(enc[(self.me + self.n) % len(enc)])

        def step(self, a):
            self.n += 1
            if self.me == 0 and self.n % 7 == 0:
                time.sleep(self.nap)
            return None, float(self.n), self.n % 9 == 0, False, {"floor": 3, "player_won": False, "engine_error": False, "act": 1}

    monkeypatch.setattr(env_mod, "STS2GameEnv", Slow)
    torch.manual_seed(0)
    col = SharedCollector(3, {}, 0, 0.0, EntityPolicy(**SIZES["student"]).eval(), n_steps=30,
                          spawn=lambda f, args: threading.Thread(target=f, args=args, daemon=True).start(), threads=2)
    col.grace = 0.1
    seen: dict[int, list[float]] = {0: [], 1: [], 2: []}
    late, waited = 0, []
    try:
        for k in range(12):
            Slow.nap = 0.8 if k < 8 else 0.0
            t = time.time()
            trajs, last, _, count = col.cut()
            waited.append(time.time() - t)
            late += count["late"]
            for i, tr in trajs.items():
                seen[i] += [s["reward"] for s in tr]
            if k == 7:
                some = [len(seen[i]) for i in range(3)]
    finally:
        col.close()
    assert late > 0  # the slow worker was left behind at least once
    assert count["late"] == 0  # ... and not for ever: every cut that went by in its long step gets its hand-over (12-23)
    for i, rewards in seen.items():  # each worker's steps arrive once, in the order it played them
        assert rewards == [float(k) for k in range(1, len(rewards) + 1)], (i, rewards[:20])
    assert some[0] > 0 and min(some[1:]) > 3 * some[0]


def test_the_second_final_boss_gets_a_save_group_of_its_own(tmp_path):
    """env._save_at_boss: an act boss's map choice is saved as a<act>; Ascension 10's second final boss has
    no map choice and is saved at its fight's first decision as a<act + 1>, named for the floor in front of it."""
    env = object.__new__(env_mod.STS2GameEnv)
    env.boss_save_dir, env._run_seed, env.ascension_level, env._stats = str(tmp_path), "8", 10, {}
    env._act, env._floor_offset, env._saved_acts, env._boss_floor = 3, 33, set(), {}
    env._client = SimpleNamespace(request=lambda cmd: open(cmd["path"], "w").close() or {"success": True})
    env.entities, env.save_rooms = dict, ()
    boss_map = {"decision": "map_select", "choices": [{"type": "Boss"}]}
    fight = {"decision": "combat_play", "context": {"room_type": "Boss"}}
    for floor, s in [(14, boss_map), (15, fight), (15, fight), (16, fight), (16, fight)]:
        env._act_floor = floor
        env._save_at_boss(s)
    assert sorted(f for f in os.listdir(tmp_path) if f.endswith(".save")) == ["8_A10_a3_f47.save", "8_A10_a4_f48.save"]
    env._saved_acts, env._boss_floor = {3}, {}  # a run loaded from the second boss's save takes none of its own
    for floor, s in [(15, boss_map), (16, fight)]:
        env._act_floor = floor
        env._save_at_boss(s)
    assert len(os.listdir(tmp_path)) == 4  # the two saves, each with its .obs
    env._run_seed, env._saved_acts, env._boss_floor = "7", set(), {}  # half of the runs keep none
    env._act_floor = 14
    env._save_at_boss(boss_map)
    assert len(os.listdir(tmp_path)) == 4
    # save_rooms: one map choice with an Elite per act, as a<act + 4>, without .obs; no run starts there by a boss's weights
    env._run_seed, env._act, env._floor_offset, env.save_rooms = "8", 2, 17, ("Elite", "Monster")
    for floor in (5, 6, 7, 8, 9):
        env._act_floor = floor
        env._save_at_boss({"decision": "map_select", "choices": [{"type": "Monster"}, {"type": "Elite"}]})
    assert [f for f in sorted(os.listdir(tmp_path)) if "_a6_" in f] == ["8_A10_a6_f22.save"]
    env._act_floor = 17  # ... and one with a monster, as a<act + 7>
    env._save_at_boss({"decision": "map_select", "choices": [{"type": "Monster"}, {"type": "RestSite"}]})
    assert os.path.exists(tmp_path / "8_A10_a9_f34.save")


def test_a_practice_fight_is_judged_on_its_own():
    """env._practice_reward: HP kept as a share of max HP, +1 / -1, a boss +0.5 and part of its HP back; potions only cost in front of monsters."""
    def fight(group, room, steps, won):
        env = object.__new__(env_mod.STS2GameEnv)
        env.start_group, env._prev_share, env._foe0, env._foe, env._in_combat, env._prev_enemy_hp = group, 0.5, 1, 1, True, 0
        total = 0.0
        for i, (hp, foe, action) in enumerate(steps):
            last = i == len(steps) - 1
            env._state = {"decision": "combat_play" if foe is not None else "game_over", "context": {"room_type": room},
                          "player": {"hp": hp, "max_hp": 80}, "enemies": [{"hp": foe, "max_hp": 100}]}
            total += env._practice_reward(won and last, last and not won, {"action": action})
        return total
    assert fight(9, "Monster", [(40, 100, None), (36, 30, "play_card"), (42, None, "play_card")], True) == pytest.approx(1 + 42 / 80 - 0.5)
    assert fight(9, "Monster", [(40, 100, None), (36, 30, "use_potion"), (0, None, "end_turn")], False) == pytest.approx(-1 - 0.5 - 0.05)
    assert fight(6, "Elite", [(40, 100, "use_potion"), (0, None, "end_turn")], False) == pytest.approx(-1.5)
    assert fight(2, "Boss", [(40, 100, "use_potion"), (20, 25, "play_card"), (0, None, "end_turn")], False) == pytest.approx(-1.5 + 0.5 * 0.75)
    assert fight(2, "Boss", [(40, 100, None), (20, None, "play_card")], True) == pytest.approx(1.5 + 0.25 - 0.5)


def test_the_first_workers_play_single_fights(monkeypatch, tmp_path):
    """--practice: such a worker asks for every run as a single fight, from the save groups --practice-mix names."""
    asked = []

    class Env(FakeEnv):
        def __init__(self, **kw):
            super().__init__()
            self.boss_save_dir = kw["boss_save_dir"]

        def reset(self, options=None):
            asked.append(options)
            super().reset(options)
            self.start_group = 2 if "_a2_" in options.get("load_save", "") else 0

    for i in range(8):
        (tmp_path / f"{i}_A10_a{2 + (i > 0)}_f33.save").touch()
    monkeypatch.setattr(env_mod, "STS2GameEnv", Env)
    kw = {"boss_restart": 0.0, "boss_save_dir": str(tmp_path), "practice": 0.5, "practice_mix": "0,1,0"}
    slots, ask, go = worker_mod.Slots(2), threading.Semaphore(0), [threading.Semaphore(0) for _ in range(2)]
    for i in range(2):
        threading.Thread(target=worker, args=(Pipe()[1], kw, i, 10_000_000, (i, 2, slots.name, ask, go[i], 0.0, 0.0)), daemon=True).start()
    for _ in range(100):
        if len(asked) >= 2:
            break
        time.sleep(0.05)
    assert sorted(bool(o.get("practice")) for o in asked[:2]) == [False, True]
    assert all("_a2_" in o["load_save"] for o in asked if o.get("practice"))


def test_a_run_saved_in_front_of_an_elite_goes_into_it(monkeypatch, tmp_path):
    taken = []

    class Env(FakeEnv):
        CANDS = ([5, 6], [5, 6], [])

        def __init__(self, **kw):
            super().__init__()
            self.boss_save_dir = kw["boss_save_dir"]
            self._state = {"choices": [{"type": "Monster", "col": 0, "row": 3}, {"type": "Elite", "col": 2, "row": 3}]}

        def reset(self, options=None):
            super().reset(options)
            self.start_group = 6 if "_a6_" in options.get("load_save", "") else 0

        def _legal(self):
            return {40 + i: {"action": "select_map_node", "args": {"col": c["col"], "row": c["row"]}} for i, c in enumerate(self._state["choices"])}

        def step(self, a):
            taken.append((self.start_group, self.t, a))
            return super().step(a)

    (tmp_path / "8_A10_a6_f22.save").touch()
    monkeypatch.setattr(env_mod, "STS2GameEnv", Env)
    parent, child = Pipe()
    kw = {"boss_restart": 1.0, "restart_by_act": True, "restart_act_weights": "1,1,1,1,1,1,1", "boss_save_dir": str(tmp_path)}
    threading.Thread(target=worker, args=(child, kw, 0, 10_000_000), daemon=True).start()
    assert parent.poll(10), "worker died"
    parent.recv()
    parent.send(5)
    assert parent.poll(10), "worker died"
    assert taken[:2] == [(6, 0, 41), (6, 1, 5)]  # first the Elite's node, then the policy's own move


def test_theme_runs_start_with_cards_that_belong_together(monkeypatch):
    """--theme-frac: every card's partners share a theme with it, the first from the theme's other side; a committed run gets them
    beside its card or, if it must find the card, without it."""
    pool, themes, rng = set(worker_mod.commit_pool()), worker_mod.THEMES, np.random.default_rng(0)
    assert {c for theme in themes for side in theme for c in side} <= pool
    for card in sorted(pool):
        got = worker_mod.partners(card, 3, rng)
        if not got:
            assert not any(card in side for theme in themes for side in theme)
            continue
        assert len({card, *got}) == 4
        assert any((card in a and got[0] in b or card in b and got[0] in a) and {card, *got} <= {*a, *b} for a, b in themes)

    class Runs(FakeEnv):
        resets = []
    monkeypatch.setattr(env_mod, "STS2GameEnv", Runs)
    parent, child = Pipe()
    th = threading.Thread(target=worker, args=(child, {"theme_frac": 0.5, "commit_frac": 0.5, "commit_start": 0.5}, 0, 10_000_000), daemon=True)
    th.start()
    for _ in range(400):
        assert parent.poll(10), "worker died"
        parent.recv()
        parent.send(5)
    assert parent.poll(10)
    parent.recv()
    parent.send(None)
    th.join(5)
    runs = [(set(o.get("commit", ())), list(o.get("start_cards", ()))) for o in Runs.resets]
    free = [s for c, s in runs if not c]
    assert 0.35 < np.mean([len(s) > 0 for s in free]) < 0.65 and all(len(s) <= 4 for s in free)
    find = [s for c, s in runs if c and not c & set(s)]  # must find its card: some hold partners of it already
    hold = [s for c, s in runs if c and c <= set(s)]
    assert len(find) + len(hold) == sum(bool(c) for c, _ in runs)
    assert any(find) and not all(find) and any(len(s) > 2 for s in hold)


def test_cards_held_out_are_practised_but_never_promised():
    """STS2_HOLD_OUT (docs/PROMISE_TEST.md, T4): the same draws as without it, only the name of the promise is taken away."""
    pool, out = worker_mod.commit_pool(), {"BODY_SLAM", "VICIOUS"}
    plain, held = ([worker_mod.promise(rng, pool, 0.5, o) for _ in range(4000)] for rng, o in ((np.random.default_rng(3), ()), (np.random.default_rng(3), out)))
    assert all(1 <= len(p["commit"]) <= 2 and p.get("start_cards", p["commit"]) == p["commit"] for p in plain)
    for a, b in zip(plain, held):
        assert a.get("start_cards") == b.get("start_cards") and b.get("commit", []) == [c for c in a["commit"] if c not in out]
        assert b.get("commit") != []  # no promise left: no key at all
    assert any("commit" not in b and "start_cards" in b for b in held)
