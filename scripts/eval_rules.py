"""What the options the policy never picks are worth right now: greedy dev runs where a fixed rule
overrides the policy at one kind of decision, everything else played by the policy.

    python scripts/eval_rules.py CKPT N_SEEDS WORKERS OUT.json RULES [ASCENSION [COMBAT_CKPT]]      (from the repository root)

RULES, comma separated (or "none"):
    elite1   act 1: take an Elite node when another node is offered and HP >= 60%
    elite12  acts 1-2: the same with HP >= 70%
    smith    rest site: Smith instead of Rest when both are offered and HP >= 70%
    remove   shop: remove a card whenever it is affordable (curse, then Strike, then Defend)
    noelite1 act 1: never an Elite node when another node is offered (the policy's next choice instead)
    rest1    act 1 rest site: Rest instead of anything else when HP < 70%
COMBAT_CKPT: this checkpoint plays the decisions inside a fight, CKPT the rest (which half of a policy a change sits in).
Same seeds and greedy play as train_entity.py eval, so results pair seed by seed.
"""
import json
import logging
import os
import sys
from collections import Counter

import numpy as np

REMOVE_FIRST = ("Curse", "CARD.STRIKE_IRONCLAD", "CARD.DEFEND_IRONCLAD")


def override(s, cmds, k, act, rules, used, order=()):
    """The candidate to play instead of the policy's choice *k*; *order* = the candidates, best first."""
    d = s.get("decision")
    pl = s.get("player") or {}
    hp = (pl.get("hp") or 0) / max(pl.get("max_hp") or 1, 1)
    if d == "map_select" and len(cmds) > 1:
        ok = ("elite1" in rules and act == 1 and hp >= 0.6) or ("elite12" in rules and act <= 2 and hp >= 0.7)
        types = {(c.get("col"), c.get("row")): c.get("type") for c in s.get("choices") or []}
        el = [i for i, c in enumerate(cmds) if types.get(((c.get("args") or {}).get("col"), (c.get("args") or {}).get("row"))) == "Elite"]
        if ok and el and len(el) < len(cmds):
            used["elite"] += k not in el
            return el[0] if k not in el else k
        if "noelite1" in rules and act == 1 and k in el and len(el) < len(cmds):
            used["noelite"] += 1
            return next(i for i in order if i not in el)
    if d == "rest_site":
        ids = {o.get("index"): o.get("option_id") for o in s.get("options") or []}
        opt = [ids.get((c.get("args") or {}).get("option_index")) for c in cmds]
        if "smith" in rules and hp >= 0.7 and "SMITH" in opt and "HEAL" in opt:
            used["smith"] += opt[k] != "SMITH"
            return opt.index("SMITH")
        if "rest1" in rules and act == 1 and hp < 0.7 and "HEAL" in opt:
            used["rest"] += opt[k] != "HEAL"
            return opt.index("HEAL")
    if "remove" in rules:
        if d == "shop":
            rm = [i for i, c in enumerate(cmds) if c.get("action") == "remove_card"]
            if rm:
                used["remove"] += 1
                return rm[0]
        if d == "card_select" and s.get("select_purpose") == "remove":
            cards = s.get("cards") or []

            def rank(c):
                key = "Curse" if c.get("type") == "Curse" else c.get("id")
                return (REMOVE_FIRST.index(key) if key in REMOVE_FIRST else len(REMOVE_FIRST), bool(c.get("upgraded")))
            order = sorted(range(len(cards)), key=lambda i: rank(cards[i]))
            if order and rank(cards[order[0]])[0] < len(REMOVE_FIRST):
                want = str(order[0])  # legal_actions numbers the cards by their place in the list
                hit = [i for i, c in enumerate(cmds) if c.get("action") == "select_cards" and str((c.get("args") or {}).get("indices")) == want]
                if hit:
                    used["remove_basic"] += 1
                    return hit[0]
    return k


def worker(job):
    ckpt, seeds, asc, repo, rules, combat_ckpt = job
    sys.path.insert(0, repo)
    sys.path.insert(0, os.path.join(repo, "scripts"))
    logging.disable(logging.WARNING)
    import torch
    torch.set_num_threads(1)
    from train_entity import load
    from sts2_env.game.entity_model import collate
    from sts2_env.game.env import STS2GameEnv
    model = load(ckpt).eval()
    fighter = load(combat_ckpt).eval() if combat_ckpt else model
    env = STS2GameEnv(character_id="Ironclad", ascension_level=asc, max_acts=3, reuse_engine=True, flat_obs=False)
    out = []
    start = [c for c in os.environ.get("STS2_START_CARDS", "").split(",") if c]  # e.g. RUPTURE: commitment-card probe
    commit = [c for c in os.environ.get("STS2_COMMIT", "").split(",") if c]  # the run's commitment (the policy sees it)
    for j, seed in enumerate(seeds):
        env.reset(options={"run_seed": seed, "next_run_seed": seeds[j + 1] if j + 1 < len(seeds) else None,
                           **({"start_cards": start} if start else {}), **({"commit": commit} if commit else {})})
        used = Counter()
        while True:
            s, legal = env._state or {}, env._legal()
            e = env.entities()
            if len(e["cand_action"]) == 0:
                action = int(np.flatnonzero(env.action_masks())[0])
            else:
                with torch.no_grad():
                    logits, _ = (fighter if env._in_combat else model)(collate([e], "cpu"))
                k = int(logits[0].argmax())
                k = override(s, [legal[int(a)] for a in e["cand_action"]], k, env._act, rules, used, logits[0].argsort(descending=True).tolist())
                action = int(e["cand_action"][k])
            _, _, term, trunc, info = env.step(action)
            if term or trunc:
                break
        p = (env._state or {}).get("player") or {}
        out.append({"seed": seed, "floor": int(info["floor"]), "won": bool(info["player_won"]), "used": dict(used),
                    "engine_error": info["engine_error"] or None, "deck": len(p.get("deck") or []),
                    "upgraded": sum(bool(c.get("upgraded")) for c in p.get("deck") or []), "relics": len(p.get("relics") or []),
                    "cards": [c.get("id", "?") + ("+" if c.get("upgraded") else "") for c in p.get("deck") or []],
                    **{k: v for k, v in info.items() if k.startswith("commit")}})
    env.close()
    return out


if __name__ == "__main__":
    import multiprocessing as mp
    ckpt, n, w, dst, rules = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], set(sys.argv[5].split(",")) - {"none"}
    asc = int(sys.argv[6]) if len(sys.argv) > 6 else 10
    combat_ckpt = sys.argv[7] if len(sys.argv) > 7 else None
    seeds = [str(1_000_000 + i) for i in range(n)]
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    with mp.get_context("spawn").Pool(w) as pool:
        res = sorted((r for rs in pool.map(worker, [(ckpt, seeds[i::w], asc, os.getcwd(), rules, combat_ckpt) for i in range(w)]) for r in rs),
                     key=lambda r: int(r["seed"]))
    used = Counter()
    for r in res:
        used.update(r["used"])
    m = lambda k: float(np.mean([r[k] for r in res]))
    json.dump({"ckpt": ckpt, "combat_ckpt": combat_ckpt, "rules": sorted(rules), "ascension": asc,
               "start_cards": os.environ.get("STS2_START_CARDS") or None, "commit": os.environ.get("STS2_COMMIT") or None,
               "results": res}, open(dst, "w"), indent=1)
    print(f"rules {sorted(rules) or ['none']}: {len(res)} runs, win {m('won'):.1%}, mean floor {m('floor'):.2f}, engine errors {sum(bool(r['engine_error']) for r in res)}, "
          f"overrides per run {({k: round(v / len(res), 2) for k, v in used.items()})}, final deck {m('deck'):.1f} upgraded {m('upgraded'):.1f} relics {m('relics'):.1f}"
          + (f", commitment played in {sum(r['commit_paid'] for r in res) / max(1, sum(r['commit_fights'] * r['commit'] for r in res)):.1%} "
             f"of (fight, card) pairs, held at the end {sum(r['commit_held'] for r in res) / sum(r['commit'] for r in res):.1%}"
             if res and "commit" in res[0] else ""))
