"""Action audit: play dev seeds greedily and compare, at every decision, what the engine offers
with what the model can choose (legal_actions -> candidates). Run it after any big change to the
engine, env.py or entities.py:

    python scripts/audit_actions.py CKPT 60 6 results/audit.json

"cut" per category = [decisions, decisions with fewer choices than the engine offers, choices lost].
Expected differences (12-17): Fairy in a Bottle (automatic), Blood Potion and resting at full HP,
attacks with no enemy, toggled cards of a multi-select, shop potions with full slots (dead buys).
Anything else in "cut", any engine_error / truncated / fallback_reasons, is worth a look."""
import json, sys, logging
from collections import Counter, defaultdict
sys.path.insert(0, "scripts")
import numpy as np
import torch


def offered(s, legal):
    """(category, engine count, exposed count) pairs for this decision."""
    d = s.get("decision")
    acts = [c for c in legal.values()]
    out = []
    if d == "combat_play":
        playable = [c for c in s.get("hand") or [] if c.get("can_play")]
        exp_cards = {(c.get("args") or {}).get("card_index") for c in acts if c.get("action") == "play_card"}
        out.append(("combat:playable_cards", len(playable), len(exp_cards)))
        out.append(("combat:hand_size", len(s.get("hand") or []), min(len(s.get("hand") or []), 10)))
        pots = [p for p in (s.get("player") or {}).get("potions") or []]
        exp_p = {(c.get("args") or {}).get("potion_index") for c in acts if c.get("action") == "use_potion"}
        out.append(("combat:potions", len(pots), len(exp_p)))
        for p in pots:
            if p.get("index") not in exp_p:
                out.append((f"potion_hidden:{p.get('name')}|{p.get('target_type')}|full={(s.get('player') or {}).get('hp')==(s.get('player') or {}).get('max_hp')}", 1, 0))
        for c in playable:
            if c.get("index") not in exp_cards:
                out.append((f"card_hidden:{c.get('name')}|{c.get('target_type')}|enemies={len(s.get('enemies') or [])}|idx={c.get('index')}", 1, 0))
        out.append(("combat:enemies", len(s.get("enemies") or []), min(len(s.get("enemies") or []), 5)))
    elif d == "map_select":
        out.append(("map:choices", len(s.get("choices") or []), len(acts)))
    elif d == "card_reward":
        out.append(("card_reward:cards", len(s.get("cards") or []),
                    sum(c.get("action") == "select_card_reward" for c in acts)))
        out.append(("card_reward:skip_offered", 1, int(any(c.get("action") == "skip_card_reward" for c in acts))))
    elif d in ("event_choice", "rest_site"):
        opts = [o for o in s.get("options") or [] if not o.get("is_locked") and o.get("is_enabled", True)]
        out.append((f"{d}:options", len(opts), len(acts)))
    elif d == "shop":
        gold = (s.get("player") or {}).get("gold") or 0
        n = sum(1 for k in ("cards", "relics", "potions") for it in s.get(k) or []
                if it.get("is_stocked", True) and (it.get("cost") or 0) <= gold)
        rc = s.get("card_removal_cost")
        n += rc is not None and rc <= gold
        out.append(("shop:affordable", n, len(acts) - 1))
    elif d == "card_select":
        out.append(("card_select:cards", len(s.get("cards") or []), len(acts)))
    elif d == "bundle_select":
        out.append(("bundle:bundles", len(s.get("bundles") or []), len(acts)))
    return out


def worker(job):
    ckpt, seeds = job
    logging.disable(logging.WARNING)
    torch.set_num_threads(1)
    from train_entity import load
    from sts2_env.game.env import STS2GameEnv
    from sts2_env.game.entity_model import collate
    model = load(ckpt).eval()
    env = STS2GameEnv(character_id="Ironclad", ascension_level=10, max_acts=3, reuse_engine=True)
    reasons = Counter()
    orig = env._note_fallback
    env._note_fallback = lambda r: (reasons.update([r[:140]]), orig(r))[1]
    cut = defaultdict(lambda: [0, 0, 0])  # category -> [decisions, decisions with fewer exposed, options lost]
    misc = Counter()
    examples = defaultdict(list)
    stats = Counter()
    for seed in seeds:
        env.reset(options={"run_seed": seed})
        last_key, repeat = None, 0
        while True:
            s, legal = env._state or {}, env._legal()
            e = env.entities()
            misc["decisions"] += 1
            if len(e["cand_action"]) != len(legal):
                misc["cand_vs_legal_mismatch"] += 1
                if len(examples["cand_mismatch"]) < 3:
                    examples["cand_mismatch"].append([s.get("decision"), len(e["cand_action"]), len(legal)])
            for cat, n_eng, n_exp in offered(s, legal):
                c = cut[cat]
                c[0] += 1
                if n_exp < n_eng:
                    c[1] += 1
                    c[2] += n_eng - n_exp
                    if len(examples[cat]) < 3:
                        examples[cat].append({"seed": seed, "floor": env.total_floor, "eng": n_eng, "exp": n_exp,
                                              "legal": [str(v)[:80] for v in legal.values()][:12]})
            if s.get("decision") == "card_select" and s.get("select_purpose") is None:
                misc[f"select_purpose_none:{(s.get('context') or {}).get('room_type')}"] += 1
            if len(e["cand_action"]) == 0:
                misc[f"no_candidates:{s.get('decision')}"] += 1
                action = int(np.flatnonzero(env.action_masks())[0])
            else:
                with torch.no_grad():
                    logits, _ = model(collate([e]))
                action = int(e["cand_action"][int(logits[0].argmax())])
            key = json.dumps([s.get("decision"), s.get("player"), s.get("hand"), s.get("enemies"), s.get("options")],
                             sort_keys=True, default=str)
            repeat = repeat + 1 if key == last_key else 0
            last_key = key
            if repeat == 5:
                misc[f"stuck5:{s.get('decision')}"] += 1
                if len(examples["stuck"]) < 3:
                    examples["stuck"].append({"seed": seed, "decision": s.get("decision"), "cmd": str(legal.get(action))[:120]})
            _, _, term, trunc, info = env.step(action)
            if term or trunc:
                misc["runs"] += 1
                misc["engine_error"] += bool(info.get("engine_error"))
                misc["truncated"] += bool(info.get("truncated_by_max_steps"))
                if info.get("engine_error") and len(examples["engine_error"]) < 5:
                    examples["engine_error"].append({"seed": seed, "err": str(info.get("engine_error"))[:200]})
                break
    stats.update(env._stats)
    env.close()
    return dict(cut), dict(misc), dict(examples), dict(reasons), dict(stats)


if __name__ == "__main__":
    import multiprocessing as mp
    from train_entity import pool_seeds
    ckpt, n, w, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    seeds = pool_seeds("dev", n)
    with mp.get_context("spawn").Pool(w) as pool:
        res = pool.map(worker, [(ckpt, seeds[i::w]) for i in range(w)])
    cut, misc, ex, reasons, stats = defaultdict(lambda: [0, 0, 0]), Counter(), defaultdict(list), Counter(), Counter()
    for c, m, e, r, st in res:
        for k, v in c.items():
            cut[k] = [a + b for a, b in zip(cut[k], v)]
        misc.update(m); reasons.update(r); stats.update(st)
        for k, v in e.items():
            ex[k] += v[:3 - len(ex[k])] if len(ex[k]) < 3 else []
    rep = {"cut": dict(cut), "misc": dict(misc), "fallback_reasons": dict(reasons.most_common(30)),
           "env_stats": dict(stats), "examples": dict(ex)}
    json.dump(rep, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: rep[k] for k in ("cut", "misc", "fallback_reasons", "env_stats")}, ensure_ascii=False, indent=1))
