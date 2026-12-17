"""Engine worker process for PPO collection. Kept free of torch: on Windows every process that imports
torch commits ~1.6 GB of virtual memory, and 16 workers alone hit the system commit limit."""
from __future__ import annotations

import json
import logging
import os

import numpy as np

BOSS_SAVES_KEPT = 3000  # newest saves kept in the folder (~70 KB each)


def worker(conn, env_kwargs: dict, seed: int, seed_min: int) -> None:
    logging.disable(logging.WARNING)
    from sts2_env.game.env import STS2GameEnv
    env_kwargs = dict(env_kwargs)
    restart = env_kwargs.pop("boss_restart", 0.0)  # share of runs that start at a saved act boss's map choice
    by_act = env_kwargs.pop("restart_by_act", False)
    learn_k = env_kwargs.pop("restart_learn", 0.0)  # weight saves by [p(1-p)]^k, p = boss_head's estimate
    learn = {"mtime": None, "p": {}}  # pick the act first, so act 2/3 bosses get as much practice as act 1
    deck_log = env_kwargs.pop("deck_log", None)  # folder: one JSON line per finished run (deck, relics, floor, won)
    if deck_log:
        os.makedirs(deck_log, exist_ok=True)
        deck_file = open(os.path.join(deck_log, f"w{seed}.jsonl"), "a", encoding="utf-8")  # noqa: SIM115 (worker lifetime)
    env = STS2GameEnv(**env_kwargs)
    rng = np.random.default_rng(seed)
    draw = lambda: str(int(rng.integers(seed_min, 1 << 30)))  # never an evaluation seed

    def boss_save():
        folder = env.boss_save_dir
        if not folder or not os.path.isdir(folder) or rng.random() >= restart:
            return None

        def age(f):  # another worker may trim the file away meanwhile; a missing save then fails to load (a fresh run)
            try:
                return os.path.getmtime(os.path.join(folder, f))
            except OSError:
                return 0.0
        saves = sorted((f for f in os.listdir(folder) if f.endswith(".save")), key=age)
        if seed % 1000 == 0:  # one worker trims the folder
            for f in saves[:-BOSS_SAVES_KEPT]:
                for g in (f, f[:-len(".save")] + ".obs"):
                    try:
                        os.remove(os.path.join(folder, g))
                    except OSError:
                        pass
            saves = saves[-BOSS_SAVES_KEPT:]
        if by_act and saves:
            acts = sorted({f.rsplit("_", 2)[1] for f in saves})  # name: <seed>_a<act>_f<floor>.save
            act = acts[int(rng.integers(len(acts)))]
            saves = [f for f in saves if f.rsplit("_", 2)[1] == act]
        if not saves:
            return None
        if learn_k:
            path = os.path.join(folder, "learn.json")  # written by the learner: {save name: p}
            try:
                mt = os.path.getmtime(path)
                if mt != learn["mtime"]:
                    learn["p"], learn["mtime"] = json.load(open(path, encoding="utf-8")), mt
            except (OSError, ValueError):  # not written yet, or being replaced: keep the last one
                pass
            if learn["p"]:
                w = np.array([(lambda p: (p * (1 - p)) ** learn_k)(learn["p"][f]) if f in learn["p"] else np.nan
                              for f in saves])
                known = w[~np.isnan(w)]
                w = np.nan_to_num(w, nan=known.mean() if len(known) else 1.0) + 1e-12  # unscored: average weight
                return os.path.join(folder, saves[int(rng.choice(len(saves), p=w / w.sum()))])
        return os.path.join(folder, saves[int(rng.integers(len(saves)))])

    def pick():  # the next run: a saved boss map choice or a fresh seed (its engine is prefetched)
        save = boss_save()
        return {"load_save": save, "run_seed": draw()} if save else {"run_seed": draw()}

    upcoming = [pick()]

    def fresh():
        cur, upcoming[0] = upcoming[0], pick()
        nxt = {"next_load_save": upcoming[0]["load_save"]} if "load_save" in upcoming[0] else             {"next_run_seed": upcoming[0]["run_seed"]}
        env.reset(options={**cur, **nxt})

    def observe(reward):
        """(obs with candidates, reward, done, episode info). A run that ends, also during the
        no-candidate steps (stepped with the env's default), is followed by a fresh one, so the
        returned obs always has a candidate."""
        while True:
            e = env.entities()
            if len(e["cand_action"]):
                e["act"] = getattr(env, "_act", 1) - 1  # 0-based like info["act"]: train_entity --aux-boss labels
                return e, reward, False, None
            _, r, term, trunc, info = env.step(int(np.flatnonzero(env.action_masks())[0]))
            reward += r
            if term or trunc:
                return end(reward, info)

    start_floor = [0]

    def end(reward, info):
        start_floor[0] = env.start_floor  # of the run that just ended
        if deck_log:
            p = (env._state or {}).get("player") or {}
            deck_file.write(json.dumps({
                "floor": info.get("floor"), "won": bool(info.get("player_won")), "start_floor": env.start_floor,
                "deck": [c.get("id", "?") + ("+" if c.get("upgraded") else "") for c in p.get("deck") or []],
                "relics": [r.get("id") for r in p.get("relics") or []]}) + chr(10))
            deck_file.flush()
        fresh()
        e, _, _, _ = observe(0.0)
        return e, reward, True, {**{k: info.get(k) for k in ("floor", "player_won", "engine_error", "act")},
                                 "start_floor": start_floor[0]}

    fresh()
    conn.send(observe(0.0))
    while True:
        a = conn.recv()
        if a is None:
            env.close()
            return
        _, r, term, trunc, info = env.step(int(a))
        conn.send(end(r, info) if term or trunc else observe(r))
