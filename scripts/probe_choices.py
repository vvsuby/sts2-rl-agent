"""One greedy pass over dev seeds that records what the policy thinks at strategic decisions.

    python scripts/probe_choices.py CKPT N_SEEDS WORKERS OUT.json [ASCENSION]      (from the repository root)

Per decision: kind, number of candidates (and distinct ones), value vs realised return, and the
policy's probability for elite nodes, rest-site options, shop removal and card-reward skip.
"""
import json
import logging
import os
import sys
from collections import Counter, defaultdict

import numpy as np


def worker(job):
    ckpt, seeds, asc, repo = job
    sys.path.insert(0, repo)
    sys.path.insert(0, os.path.join(repo, "scripts"))
    logging.disable(logging.WARNING)
    import torch
    torch.set_num_threads(1)
    from train_entity import load
    from sts2_env.game.entity_model import collate
    from sts2_env.game.env import STS2GameEnv
    from sts2_env.game.rollout_worker import is_combat
    model = load(ckpt).eval()
    env = STS2GameEnv(character_id="Ironclad", ascension_level=asc, max_acts=3, reuse_engine=True, reward_shaping=True,
                      rewards=json.load(open(os.path.join(repo, "configs", "rewards_clear_first.json"))))
    out = []
    for j, seed in enumerate(seeds):
        env.reset(options={"run_seed": seed, "next_run_seed": seeds[j + 1] if j + 1 < len(seeds) else None})
        steps, rewards = [], []
        while True:
            s = env._state or {}
            legal = env._legal()
            e = env.entities()
            n = len(e["cand_action"])
            rec = {"d": s.get("decision"), "n": n}
            if n == 0:
                action = int(np.flatnonzero(env.action_masks())[0])
            else:
                with torch.no_grad():
                    logits, value = model(collate([e], "cpu"))
                p = torch.softmax(logits[0, :n].float(), -1).numpy()
                k = int(p.argmax())
                action = int(e["cand_action"][k])
                rec["v"] = float(value[0])
                rec["combat"] = is_combat(e)
                rec["pmax"] = float(p.max())
                # distinct candidates: same kind, same source token content, same target
                key = lambda i: (int(e["cand_kind"][i]),
                                 (int(e["tok_id"][e["cand_src"][i]]), e["tok_num"][e["cand_src"][i]].tobytes()) if e["cand_src"][i] >= 0 else None,
                                 int(e["cand_tgt"][i]))
                rec["distinct"] = len({key(i) for i in range(n)})
                pl = s.get("player") or {}
                hp = (pl.get("hp") or 0) / max(pl.get("max_hp") or 1, 1)
                cmds = [legal[int(a)] for a in e["cand_action"]]
                if rec["d"] == "map_select":
                    types = {(c.get("col"), c.get("row")): c.get("type") for c in s.get("choices") or []}
                    by = defaultdict(float)
                    for c, q in zip(cmds, p):
                        a = c.get("args") or {}
                        by[types.get((a.get("col"), a.get("row")))] += float(q)
                    a = cmds[k].get("args") or {}
                    rec.update(map=dict(by), took=types.get((a.get("col"), a.get("row"))), hp=hp, act=env._act)
                elif rec["d"] == "rest_site":
                    ids = {o.get("index"): o.get("option_id") for o in s.get("options") or []}
                    rec.update(rest={ids.get((c.get("args") or {}).get("option_index")): float(q) for c, q in zip(cmds, p)},
                               took=ids.get((cmds[k].get("args") or {}).get("option_index")), hp=hp, act=env._act)
                elif rec["d"] == "shop":
                    rec.update(shop={c.get("action"): 0.0 for c in cmds}, took=cmds[k].get("action"))
                    for c, q in zip(cmds, p):
                        rec["shop"][c.get("action")] += float(q)
                elif rec["d"] == "card_reward":
                    rec.update(skip=float(sum(q for c, q in zip(cmds, p) if c.get("action") == "skip_card_reward")),
                               took=cmds[k].get("action"))
            _, r, term, trunc, info = env.step(action)
            steps.append(rec)
            rewards.append(r)
            if term or trunc:
                break
        g = np.cumsum(rewards[::-1])[::-1]
        for rec, gg in zip(steps, g):
            rec["g"] = float(gg)
        out.append({"seed": seed, "floor": int(info["floor"]), "won": bool(info["player_won"]), "steps": steps})
    env.close()
    return out


def main():
    import multiprocessing as mp
    ckpt, n, w, dst = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    asc = int(sys.argv[5]) if len(sys.argv) > 5 else 10
    repo = os.getcwd()
    seeds = [str(1_000_000 + i) for i in range(n)]
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    with mp.get_context("spawn").Pool(w) as pool:
        runs = [r for rs in pool.map(worker, [(ckpt, seeds[i::w], asc, repo) for i in range(w)]) for r in rs]
    S = [s for r in runs for s in r["steps"]]
    m = lambda xs: float(np.mean(xs)) if len(xs) else None
    res = {"ckpt": ckpt, "runs": len(runs), "win": m([r["won"] for r in runs]), "floor": m([r["floor"] for r in runs]),
           "decisions": len(S), "decisions_per_run": len(S) / len(runs)}
    kinds = Counter(s["d"] for s in S)
    res["by_decision"] = {k: {"share": v / len(S),
                              "one_candidate": m([s["n"] == 1 for s in S if s["d"] == k]),
                              "no_candidate": m([s["n"] == 0 for s in S if s["d"] == k]),
                              "one_distinct": m([s.get("distinct", s["n"]) <= 1 for s in S if s["d"] == k]),
                              "mean_cands": m([s["n"] for s in S if s["d"] == k]),
                              "mean_distinct": m([s.get("distinct", s["n"]) for s in S if s["d"] == k]),
                              "pmax": m([s["pmax"] for s in S if s["d"] == k and "pmax" in s])} for k, v in kinds.most_common()}
    res["one_candidate_all"] = m([s["n"] <= 1 for s in S])
    res["one_distinct_all"] = m([s.get("distinct", s["n"]) <= 1 for s in S])
    for name, sel in (("combat", True), ("ooc", False)):
        x = [(s["v"], s["g"]) for s in S if s.get("combat") is sel]
        if len(x) > 10:
            v, g = np.array(x).T
            res[f"value_{name}"] = {"n": len(x), "mean_v": float(v.mean()), "mean_g": float(g.mean()),
                                    "r2": float(np.corrcoef(v, g)[0, 1] ** 2), "explained_var": float(1 - np.var(g - v) / np.var(g))}
    mp_ = [s for s in S if s["d"] == "map_select" and "map" in s]
    el = [s for s in mp_ if "Elite" in s["map"] and len(s["map"]) > 1]
    res["map"] = {"decisions": len(mp_), "with_elite_choice": len(el),
                  "p_elite_mean": m([s["map"]["Elite"] for s in el]), "p_elite_median": float(np.median([s["map"]["Elite"] for s in el])) if el else None,
                  "p_elite_below_1pct": m([s["map"]["Elite"] < 0.01 for s in el]),
                  "took_elite": m([s["took"] == "Elite" for s in el]),
                  "by_act": {a: {"n": len([s for s in el if s["act"] == a]), "p_elite": m([s["map"]["Elite"] for s in el if s["act"] == a]),
                                 "took": m([s["took"] == "Elite" for s in el if s["act"] == a])} for a in (1, 2, 3)},
                  "by_hp": {f"{lo}-{hi}": {"n": len(x), "p_elite": m([s["map"]["Elite"] for s in x])}
                            for lo, hi in ((0, 50), (50, 75), (75, 101)) for x in [[s for s in el if lo <= 100 * s["hp"] < hi]]}}
    rs = [s for s in S if s["d"] == "rest_site" and "rest" in s]
    both = [s for s in rs if "HEAL" in s["rest"] and "SMITH" in s["rest"]]
    res["rest"] = {"decisions": len(rs), "heal_and_smith_offered": len(both), "took": dict(Counter(s["took"] for s in rs)),
                   "p_smith_mean": m([s["rest"]["SMITH"] for s in both]), "took_smith": m([s["took"] == "SMITH" for s in both]),
                   "by_hp": {f"{lo}-{hi}": {"n": len(x), "p_smith": m([s["rest"]["SMITH"] for s in x]), "took_smith": m([s["took"] == "SMITH" for s in x])}
                             for lo, hi in ((0, 40), (40, 70), (70, 101)) for x in [[s for s in both if lo <= 100 * s["hp"] < hi]]}}
    sh = [s for s in S if s["d"] == "shop" and "remove_card" in s.get("shop", {})]
    res["shop"] = {"decisions": len([s for s in S if s["d"] == "shop"]), "removal_offered": len(sh),
                   "p_remove_mean": m([s["shop"]["remove_card"] for s in sh]),
                   "p_remove_median": float(np.median([s["shop"]["remove_card"] for s in sh])) if sh else None,
                   "took_remove": m([s["took"] == "remove_card" for s in sh]),
                   "took": dict(Counter(s["took"] for s in S if s["d"] == "shop"))}
    cr = [s for s in S if s["d"] == "card_reward" and "skip" in s]
    res["card_reward"] = {"decisions": len(cr), "p_skip_mean": m([s["skip"] for s in cr]), "took_skip": m([s["took"] == "skip_card_reward" for s in cr])}
    json.dump(res, open(dst, "w", encoding="utf-8"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
