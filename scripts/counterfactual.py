"""What if the model had chosen differently at a rest site? Replays a dev seed up to one of its rest
decisions (greedy play repeats the eval run exactly), forces HEAL or SMITH there, and plays on: once
greedily (same luck, one outcome) and K times with sampled moves (a spread). Paired over many rest
sites this measures what each choice is worth in this model's hands, by HP at the rest site.

    python scripts/counterfactual.py --ckpt runs/long4/ppo_416844853.pt --seeds 100 --max-sites 80
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from battle_log import label, make_env, replay  # noqa: E402
from train_entity import collate, load, pool_seeds  # noqa: E402


@torch.no_grad()
def branch(model, env, seed: str, k: int, want: str, sample: int | None) -> dict:
    """Play *seed*; model decision number *k* is forced to the rest option *want* (HEAL / SMITH);
    after it, moves are sampled with torch seed *sample* (None: greedy)."""
    env.reset(options={"run_seed": seed})
    gen = torch.Generator().manual_seed(sample) if sample is not None else None
    i, upgraded = 0, None
    while True:
        e = env.entities()
        if len(e["cand_action"]) == 0:
            a = int(np.flatnonzero(env.action_masks())[0])
        else:
            logits, _ = model(collate([e]))
            legal, s = env._legal(), env._state
            if i == k:
                assert s.get("decision") == "rest_site", (seed, k, s.get("decision"))
                idx = next(o["index"] for o in s["options"] if o.get("option_id") == want)
                a = next(c for c, cmd in legal.items() if (cmd.get("args") or {}).get("option_index") == idx)
            elif i > k and gen is not None:
                a = int(e["cand_action"][int(torch.multinomial(torch.softmax(logits[0].float(), -1), 1, generator=gen))])
            else:
                a = int(e["cand_action"][int(logits[0].argmax())])
            if i == k + 1 and want == "SMITH" and s.get("decision") == "card_select":
                upgraded = label(s, legal[a]).removeprefix("choose ")
            i += 1
        _, _, term, trunc, info = env.step(a)
        if term or trunc:
            return {"floor": int(info["floor"]), "won": bool(info.get("player_won")), "upgraded": upgraded}


def _scan(job) -> list[dict]:
    """Rest decisions (with both options open) of greedy runs."""
    a, seeds = job
    logging.disable(logging.WARNING)
    torch.set_num_threads(1)
    model, env = load(a.ckpt).eval(), make_env(a)
    sites = []
    for seed in seeds:
        _, info, recs = replay(model, env, seed)
        for k, r in enumerate(recs):
            opts = set(r.get("rest_p") or {})
            if "rest" in r and {"Rest", "Smith"} <= opts and a.lo <= r["hp_ratio"] < a.hi:
                sites.append({"seed": seed, "k": k, "hp_ratio": r["hp_ratio"], "floor": r["floor"],
                              "chosen": r["rest"], "p_smith": r["rest_p"]["Smith"], "eval_floor": int(info["floor"])})
    env.close()
    return sites


def _branch(job) -> list[dict]:
    a, sites = job
    logging.disable(logging.WARNING)
    torch.set_num_threads(1)
    model, env = load(a.ckpt).eval(), make_env(a)
    out = []
    for st in sites:
        res = dict(st)
        for want in ("HEAL", "SMITH"):
            g = branch(model, env, st["seed"], st["k"], want, None)
            sm = [branch(model, env, st["seed"], st["k"], want, 1000 * j + st["k"]) for j in range(a.samples)]
            res[want] = {"greedy_floor": g["floor"], "greedy_won": g["won"], "upgraded": g["upgraded"],
                         "sampled_floor": float(np.mean([x["floor"] for x in sm])) if sm else None,
                         "sampled_win": float(np.mean([x["won"] for x in sm])) if sm else None}
        out.append(res)
    env.close()
    return out


def paired(d: list[float]) -> dict:
    d = np.array(d, float)
    rng = np.random.default_rng(0)
    bs = np.sort([rng.choice(d, len(d)).mean() for _ in range(10000)])
    return {"mean": round(float(d.mean()), 2), "ci95": [round(float(bs[250]), 2), round(float(bs[9750]), 2)], "n": len(d)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--seeds", type=int, default=100, help="dev seeds to scan for rest sites")
    p.add_argument("--max-sites", type=int, default=80)
    p.add_argument("--lo", type=float, default=0.5, help="HP share at the rest site, from")
    p.add_argument("--hi", type=float, default=0.95, help="to (below)")
    p.add_argument("--samples", type=int, default=4, help="sampled continuations per choice")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--ascension", type=int, default=10)
    p.add_argument("--rewards", default="configs/rewards_alphadefect_like.json")
    a = p.parse_args()
    import multiprocessing as mp
    seeds = pool_seeds("dev", a.seeds)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        sites = [s for ss in pool.map(_scan, [(a, seeds[i::a.workers]) for i in range(a.workers)]) for s in ss]
        rng = np.random.default_rng(0)
        if len(sites) > a.max_sites:
            sites = [sites[i] for i in sorted(rng.choice(len(sites), a.max_sites, replace=False))]
        res = [r for rs in pool.map(_branch, [(a, sites[i::a.workers]) for i in range(a.workers)]) for r in rs]
    summary = {}
    for lo, hi in ((0.5, 0.7), (0.7, 0.8), (0.8, 0.95), (0.0, 1.01)):
        rs = [r for r in res if lo <= r["hp_ratio"] < hi]
        if not rs:
            continue
        summary[f"{lo:.0%}-{hi:.0%}"] = {
            "smith_minus_heal_greedy_floor": paired([r["SMITH"]["greedy_floor"] - r["HEAL"]["greedy_floor"] for r in rs]),
            "smith_minus_heal_sampled_floor": paired([r["SMITH"]["sampled_floor"] - r["HEAL"]["sampled_floor"] for r in rs]),
            "smith_better_greedy": sum(r["SMITH"]["greedy_floor"] > r["HEAL"]["greedy_floor"] for r in rs),
            "heal_better_greedy": sum(r["SMITH"]["greedy_floor"] < r["HEAL"]["greedy_floor"] for r in rs),
            "wins_heal_smith_greedy": [sum(r["HEAL"]["greedy_won"] for r in rs), sum(r["SMITH"]["greedy_won"] for r in rs)],
        }
    out = {"ckpt": a.ckpt, "seeds": a.seeds, "samples": a.samples, "summary": summary, "sites": res}
    path = f"results/eval/cf_rest_{os.path.splitext(os.path.basename(a.ckpt))[0]}.json"
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("->", path)


if __name__ == "__main__":
    main()
