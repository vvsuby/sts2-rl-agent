"""STS2_TOKENS=1, the engine's own observation of a fight (sts2-cli Tokens.cs), against the reference in Python (encode_entities): two environments play the same
random legal moves with the same dice, from boss and Elite saves and through whole runs, and must agree at every step in the
observation, the legal actions, the reward and the info. Run it after a change to entities.py, legal_actions or Tokens.cs:

    STS2_CLI_DIR=<engine with Tokens.cs> python scripts/check_tokens.py SAVES_DIR [starts 300] [processes 3] [seed 0]"""
import json, logging, os, random, sys, time
from collections import Counter
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.getcwd())


def differences(a: dict, b: dict, legal: dict) -> list[str]:
    from sts2_env.game.entities import NUMS, TYPES, unpacked
    bad = [f"{k}: one place twice" for e in (a, b) for k in NUMS if len(np.unique(e[k][0])) < len(e[k][0])]
    a, b = ({k: np.asarray(v) for k, v in unpacked(e).items()} for e in (a, b))
    for k in a.keys() | b.keys():
        x, y = a.get(k), b.get(k)
        if x is None or y is None or x.shape != y.shape:
            bad.append(f"{k}: {None if x is None else x.shape} {None if y is None else y.shape}")
        elif not np.allclose(x, y, rtol=1e-6, atol=1e-7):
            at = tuple(np.argwhere(~np.isclose(x, y, rtol=1e-6, atol=1e-7))[0])
            what = "" if not at else TYPES[int(a["tok_type"][at[0]])] if k.startswith("tok") else [legal[i] for i in sorted(legal)][at[0]]
            bad.append(f"{k}{list(map(int, at))} {what}: {x[at]} engine {y[at]}")
    return bad


def play(job):
    """Counts and the first differences of one start."""
    start, seed = job
    logging.disable(logging.WARNING)
    from sts2_env.game.env import STS2GameEnv
    from sts2_env.game.rollout_worker import commit_pool, partners
    from sts2_env.gym_env import run_env as R
    global _envs
    if "_envs" not in globals():
        R.__dict__.update(json.load(open("configs/rewards_commit.json")))
        _envs = [STS2GameEnv(character_id="Ironclad", ascension_level=10, max_acts=3, reuse_engine=True, flat_obs=False, reward_shaping=True, stall_turns=8) for _ in range(2)]
    rng, seen, bad = random.Random(seed), Counter(), []
    options = {"run_seed": str(seed), "commit": rng.sample(commit_pool(), rng.randint(1, 2)) if rng.random() < 0.3 else [],
               **({"load_save": start, "practice": rng.random() < 0.3} if start else {"ascension": rng.randint(0, 10)})}
    if not start and rng.random() < 0.5:  # cards that belong together from the start (train_entity --theme-frac), the committed one among them or not
        options["start_cards"] = partners((options["commit"] or [rng.choice(commit_pool())])[0], 3, np.random.default_rng(seed)) + (options["commit"] if rng.random() < 0.5 else [])
    for env, on in zip(_envs, "01"):
        os.environ["STS2_TOKENS"] = on
        env.reset(options=options)
    for _ in range(400):
        (s, t), (legal, other) = [e._state for e in _envs], [e._legal() for e in _envs]
        s["style"] = t["style"] = rng.choice([0.0, 0.0, 0.5])
        if legal != other or s.get("decision") != t.get("decision"):
            bad.append(f"legal actions: {s.get('decision')} {len(legal)}, engine {t.get('decision')} {len(other)}"); break
        a, b = [e.entities(packed=True) for e in _envs]
        fight = s.get("decision") == "combat_play"
        if fight != ("tokens" in t) or "tokens" in s:
            bad.append("tokens: in the wrong place"); break
        bad += differences(a, b, legal)
        seen["decisions"] += 1; seen["in fights"] += fight; seen["tokens"] += len(a["tok_type"]); seen["pairs cut"] += int(a["stat_cut"])
        seen["biggest"] = max(seen["biggest"], len(a["tok_type"]))
        for key in ("fallen", "player_powers", "draw_order", "known_top"):
            seen[key] += bool(s.get(key))
        seen["replays"] += any((c.get("stats") or {}).get("replays") for c in s.get("hand") or [])
        ids = [c.get("id") for c in (s.get("hand") or [])] + [w.get("name") for e in s.get("enemies") or [] for w in e.get("powers") or []]
        seen.update({f"id:{i}": 1 for i in ids}); seen.update({f"foe:{e.get('name')}": 1 for e in s.get("enemies") or []})
        moves = sorted(legal)
        if len(moves) > 1 and fight and rng.random() < 0.8:
            moves = moves[1:]  # not the end of the turn every other time
        move = rng.choice(moves) if moves else int(np.flatnonzero(_envs[0].action_masks())[0])
        (_, r, term, trunc, info), (_, r2, term2, trunc2, info2) = [e.step(move) for e in _envs]
        if (r, term, trunc, info) != (r2, term2, trunc2, info2):
            bad.append(f"step: {r} {term} {trunc}, engine {r2} {term2} {trunc2}; info {[(k, info.get(k), info2.get(k)) for k in info if info.get(k) != info2.get(k)][:3]}")
        if bad or term or trunc:
            seen["engine errors"] += bool(info["engine_error"]); seen["ends"] += term
            break
    return seen, bad, start or f"run {seed}"


if __name__ == "__main__":
    folder, n, procs, seed = sys.argv[1], *(int(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((2, 300), (3, 3), (4, 0)))
    rng, t = random.Random(seed), time.time()
    saves = [os.path.abspath(os.path.join(folder, f)) for f in sorted(os.listdir(folder)) if f.endswith(".save")]
    jobs = [(rng.choice(saves) if rng.random() < 0.7 else None, 2_000_000 + seed * 100_000 + i) for i in range(n)]
    total, wrong, big = Counter(), Counter(), 0
    with Pool(procs) as pool:
        for seen, bad, where in pool.imap_unordered(play, jobs):
            big = max(big, seen.pop("biggest", 0)); total += seen
            for x in bad:
                wrong[x.split("[")[0].split(":")[0]] += 1
                if sum(wrong.values()) <= 25:
                    print("DIFFERENT", os.path.basename(where), x[:260], flush=True)
    print({k: v for k, v in total.items() if not k.startswith(("id:", "foe:"))}, "| most tokens", big, "| different cards and powers", sum(k.startswith("id:") for k in total),
          "| enemies", sum(k.startswith("foe:") for k in total), f"| {time.time() - t:.0f} s")
    print("ALL EQUAL" if not wrong else f"DIFFERENCES {dict(wrong)}")
    sys.exit(bool(wrong))
