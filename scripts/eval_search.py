"""Dev runs with combat search (sts2_env/game/search.py) in the chosen rooms, the policy alone elsewhere.
Same seeds and greedy play as scripts/eval_rules.py, so `scripts/paired.py <eval_rules file> <this file>`
pairs the runs seed by seed and the difference is what search changed.

    python scripts/eval_search.py CKPT N OUT.json [--rooms Boss,Elite,Monster] [--k 3] [--worlds 4] [--tau .02] [--saves runs/<run>/boss_saves --groups a3,a4]

STS2_CLI_DIR must point at an engine built with patches/sts2-cli-search.patch. One model on the GPU answers all --workers
(eval_rules.on_gpu; no training beside it), each with an engine for the run and one for the copies.
--saves: N runs from that folder's Ascension saves in front of a boss instead of whole runs (--rooms none: the policy alone).
"""
import argparse
import functools
import glob
import json
import os
import random
import time
from collections import Counter

import numpy as np

from eval_rules import at_home, gpu_free, on_gpu, play, save

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("n", type=int)
    p.add_argument("out")
    p.add_argument("--rooms", default="Boss", help="room types to search in (Boss, Elite, Monster)")
    p.add_argument("--k", type=int, default=3, help="the policy's top k moves are tried")
    p.add_argument("--worlds", type=int, default=8, help="re-sampled copies of the fight per move")
    p.add_argument("--p-min", type=float, default=0.02, help="... of the moves the policy gives at least this")
    p.add_argument("--z", type=float, default=1.0, help="play another move if better by this many standard errors")
    p.add_argument("--tau", type=float, default=0.0, help="> 0: search outside fights too, best log-probability + score / tau")
    p.add_argument("--tau-fight", type=float, default=0.0, help="> 0: the same choice in fights, instead of --z")
    p.add_argument("--eps", type=float, default=0.0, help="> 0: outside fights every option is tried, its probability mixed with this much of an even choice")
    p.add_argument("--turns", type=int, default=1, help="a copied fight plays on to the first move this many turns later")
    p.add_argument("--temps", default="1,1", help="the network's --fight-temp,--ooc-temp in training: its probabilities are those of logits / temperature")
    p.add_argument("--workers", type=int, default=44)
    p.add_argument("--ascension", type=int, default=10)
    p.add_argument("--rewards", default="configs/rewards_promise_clear.json", help="as the checkpoint was trained with")
    p.add_argument("--first", type=int, default=0, help="first dev seed (1,000,000 + this)")
    p.add_argument("--saves", help="folder of boss saves to start from")
    p.add_argument("--groups", default="a3", help="--saves: a1, a2, a3 = in front of that act's boss, a4 = the second final boss")
    a = p.parse_args()
    if not gpu_free():
        raise SystemExit("another process uses the GPU")
    os.environ.pop("STS2_TOKENS", None)  # it leaves out what a copy of the fight is compared by
    at_home(os.getcwd())
    if a.saves:
        seeds = sorted(f for g in a.groups.split(",") for f in glob.glob(os.path.abspath(f"{a.saves}/*_A{a.ascension}_{g}_f*.save")))
        random.Random(0).shuffle(seeds)
        seeds = seeds[a.first:a.first + a.n]
    else:
        seeds = [str(1_000_000 + a.first + i) for i in range(a.n)]
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    search = {"rooms": a.rooms.split(","), "rewards": json.load(open(a.rewards, encoding="utf-8")),
              "settings": {"k": a.k, "worlds": a.worlds, "p_min": a.p_min, "z": a.z, "tau": a.tau, "tau_fight": a.tau_fight, "eps": a.eps, "turns": a.turns,
                           "temps": [float(x) for x in a.temps.split(",")]}}
    t0 = time.time()
    res = sorted(on_gpu(a.ckpt, seeds, a.ascension, set(), a.workers, functools.partial(play, search=search)), key=lambda r: r["seed"])
    tot, why = Counter(), Counter()
    for r in res:
        r["seed"] = os.path.basename(r["seed"])
        tot.update(r["search"])
        why.update(r["failed_copies"])
    m = lambda k: float(np.mean([r[k] for r in res]))
    save({"ckpt": a.ckpt, "search": vars(a), "results": res}, a.out)
    print(f"search {a.rooms} k={a.k} worlds={a.worlds} turns={a.turns} tau={a.tau} tau_fight={a.tau_fight} eps={a.eps}: {len(res)} runs in {time.time() - t0:.0f} s, win {m('won'):.1%}, mean floor {m('floor'):.2f}, "
          f"engine errors {sum(bool(r['engine_error']) for r in res)}, decisions searched {tot['searched']} (changed {tot['changed']}, "
          f"gain of a change {tot['gain'] / max(1, tot['changed']):.3f}, rebuild mismatches {tot['mismatch']}), too sure to search {tot['sure']}; "
          f"outside fights {tot['outside']} (changed {tot['outside_changed']}, gain of a change {tot['outside_gain'] / max(1, tot['outside_changed']):.3f})")
    for k, v in why.most_common(8):
        print(f"  failed copies: {v} x {k}")
