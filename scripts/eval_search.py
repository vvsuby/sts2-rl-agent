"""Dev runs with combat search (sts2_env/game/search.py) in the chosen rooms, the policy alone elsewhere.
Same seeds and greedy play as scripts/eval_rules.py, so `scripts/paired.py <eval_rules file> <this file>`
pairs the runs seed by seed and the difference is what search changed.

    python scripts/eval_search.py CKPT N_SEEDS WORKERS OUT.json [--rooms Boss,Elite] [--engines 4] [--k 3] [--worlds 8]

STS2_CLI_DIR must point at an engine built with patches/sts2-cli-search.patch (the real runs and the search
engines both use it). Each worker loads the model (torch) and starts 1 + --engines engines.
"""
import argparse
import json
import logging
import os
import sys
from collections import Counter

import numpy as np


def worker(job):
    ckpt, seeds, a, repo = job
    sys.path.insert(0, repo)
    sys.path.insert(0, os.path.join(repo, "scripts"))
    logging.disable(logging.WARNING)
    import torch
    torch.set_num_threads(1)
    from train_entity import load
    from sts2_env.game.entity_model import collate
    from sts2_env.game.env import STS2GameEnv
    from sts2_env.game.search import Search, keep_room_saves
    model = load(ckpt).eval()
    rewards = json.load(open(a.rewards, encoding="utf-8"))
    env = STS2GameEnv(character_id="Ironclad", ascension_level=a.ascension, max_acts=3, reuse_engine=True,
                      reward_shaping=True, rewards=rewards)  # the training rewards: search scores with them
    search = Search(model, engines=a.engines, k=a.k, worlds=a.worlds, seed=int(seeds[0]) if seeds else 0)
    rooms = set(a.rooms.split(","))
    out = []
    for j, seed in enumerate(seeds):
        env.reset(options={"run_seed": seed, "next_run_seed": seeds[j + 1] if j + 1 < len(seeds) else None})
        keep_room_saves(env)
        before, before_r = dict(search.stats), Counter(search.reasons)
        while True:
            e = env.entities()
            if len(e["cand_action"]) == 0:
                action = int(np.flatnonzero(env.action_masks())[0])
            else:
                k = None
                if ((env._state or {}).get("context") or {}).get("room_type") in rooms:
                    k = search.choose(env)
                if k is None:
                    with torch.no_grad():
                        logits, _ = model(collate([e]))
                    k = int(logits[0].argmax())
                action = int(e["cand_action"][k])
            _, _, term, trunc, info = env.step(action)
            if term or trunc:
                break
        p = (env._state or {}).get("player") or {}
        out.append({"seed": seed, "floor": int(info["floor"]), "won": bool(info["player_won"]),
                    "engine_error": info["engine_error"] or None, "deck": len(p.get("deck") or []),
                    "search": {k: search.stats[k] - before[k] for k in search.stats},
                    "failed_copies": dict(search.reasons - before_r)})
    search.close()
    env.close()
    return out


if __name__ == "__main__":
    import multiprocessing as mp
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("n", type=int)
    p.add_argument("workers", type=int)
    p.add_argument("out")
    p.add_argument("--rooms", default="Boss", help="room types to search in (Boss, Elite, Monster)")
    p.add_argument("--engines", type=int, default=4, help="search engines per worker")
    p.add_argument("--k", type=int, default=3, help="the policy's top k moves are tried")
    p.add_argument("--worlds", type=int, default=8, help="re-sampled copies of the fight per move")
    p.add_argument("--ascension", type=int, default=10)
    p.add_argument("--rewards", default="configs/rewards_invest_hp.json", help="as the checkpoint was trained with")
    p.add_argument("--first", type=int, default=0, help="first dev seed (1,000,000 + this)")
    a = p.parse_args()
    seeds = [str(1_000_000 + a.first + i) for i in range(a.n)]
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = sorted((r for rs in pool.map(worker, [(a.ckpt, seeds[i::a.workers], a, os.getcwd()) for i in range(a.workers)]) for r in rs),
                     key=lambda r: int(r["seed"]))
    tot, why = Counter(), Counter()
    for r in res:
        tot.update(r["search"])
        why.update(r.get("failed_copies") or {})
    m = lambda k: float(np.mean([r[k] for r in res]))
    json.dump({"ckpt": a.ckpt, "search": vars(a), "results": res}, open(a.out, "w"), indent=1)
    print(f"search {a.rooms} k={a.k} worlds={a.worlds}: {len(res)} runs, win {m('won'):.1%}, mean floor {m('floor'):.2f}, "
          f"engine errors {sum(bool(r['engine_error']) for r in res)}, decisions searched {tot['searched']} "
          f"(changed {tot['changed']}, skipped {tot['skipped']}, rebuild mismatches {tot['mismatch']})")
    for k, v in why.most_common(8):
        print(f"  failed copies: {v} x {k}")
