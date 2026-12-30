"""Does the state that review.py rebuilds from the record of a run win as often as the true one?

    python scripts/check_review.py CKPT RUNS TRIES OUT.json [--card Rupture] [--records DIR]
    python scripts/check_review.py --verdicts            how often a choice of a known cost is called costly (no engine, no GPU)

The agent plays RUNS runs and keeps the true save after every floor. From one floor of each run, drawn at random, it then finishes the
run TRIES times from the true save (its map, enemies and events, new dice) and TRIES times from the state rebuilt from the run's record
(another map, other enemies and events, the same new dice). Single states differ, as their futures do; the averages must not.
--records also writes the records themselves, in the format of the game's own history (examples for review.py).
"""
import copy
import json
import os
import random
import sys
import tempfile

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from review import _checked, bare, gap, history, put, settled, verdict, world  # noqa: E402


def play(env, think, kept=None, path=None):
    """The agent's run from where *env* stands to its end. *kept*: the true "saves" on the map after each floor, the player as "told" by the
    last screen of each floor, the rarity of the "cards" seen."""
    while True:
        s = env._state
        e = env.entities()
        a = int(e["cand_action"][int(np.argmax(think(env, e)[0]))]) if len(e["cand_action"]) else int(np.flatnonzero(env.action_masks())[0])
        if kept is not None:
            f, p, cmd = max(env.total_floor, 1), s["player"], env._legal().get(a) or {}
            if s["decision"] == "map_select" and env.total_floor:
                _checked(env._client.request({"cmd": "write_continue_save", "path": path}))
                with open(path, encoding="utf-8") as file:
                    kept["saves"][f] = json.load(file)
            if s["decision"] == "card_reward":
                kept["cards"].update({"CARD." + bare(c["id"]): c.get("rarity") for c in s["cards"]})
            used = kept["told"].get(f, {}).get("used", [])
            if cmd.get("action") == "use_potion":
                used = used + [x["id"] for x in p["potions"] if x.get("index") == cmd["args"]["potion_index"]]
            kept["told"][f] = {"hp": p["hp"], "max_hp": p["max_hp"], "gold": p["gold"], "room": (s.get("context") or {}).get("room_type"), "turns": s.get("round") or 0, "used": used}
        _, _, term, trunc, info = env.step(a)
        if term or trunc:
            return info


def record(kept: dict, info: dict, seed: str) -> dict:
    """The run as the game's own history tells it. The last save's history lacks HP and gold, and the fights after the last map."""
    last, told = kept["saves"][max(kept["saves"])], kept["told"]
    acts, f = [copy.deepcopy(a) for a in last["map_point_history"] if a], 0
    rooms, bosses, potions = last["acts"][last["current_act_index"]]["rooms"], [], list(last["players"][0].get("potions") or [])
    for g in range(sum(map(len, acts)) + 1, max(told) + 1):
        kind = str(told[g]["room"]).lower()
        if kind not in ("monster", "elite", "boss"):
            break
        enemy = [rooms["boss_id"], rooms.get("second_boss_id")][len(bosses)] if kind == "boss" else rooms[{"monster": "normal"}.get(kind, kind) + "_encounter_ids"][rooms[{"monster": "normal"}.get(kind, kind) + "_encounters_visited"]]
        bosses += [enemy] * (kind == "boss")
        for x in told[g]["used"]:
            i = next((i for i, p in enumerate(potions) if p["id"] == x), None)
            potions = potions if i is None else potions[:i] + potions[i + 1:]
        acts[-1].append({"map_point_type": kind, "rooms": [{"model_id": enemy, "monster_ids": [], "room_type": kind, "turns_taken": told[g]["turns"]}],
                         "player_stats": [{"damage_taken": max(told[g - 1]["hp"] - told[g]["hp"], 0), "potion_used": told[g]["used"]}]})
    for act in acts:
        for q in act:
            f += 1
            t = told.get(f) or told[min((k for k in told if k > f), default=max(told))]
            q["player_stats"][0].update(current_hp=0 if f == max(told) and not info["player_won"] else t["hp"], max_hp=t["max_hp"], current_gold=t["gold"], player_id=0)
    p = last["players"][0]
    return {"acts": [a["id"] for a in last["acts"]], "ascension": last["ascension"], "build_id": "headless engine", "game_mode": "standard", "seed": seed, "win": bool(info["player_won"]), "was_abandoned": False,
            "map_point_history": acts, "players": [{"character": p["character_id"], "id": 0, "deck": p["deck"], "relics": p["relics"], "potions": potions, "max_potion_slot_count": p["max_potion_slot_count"]}]}


def check(jobs, asc, rules, think):
    from sts2_env.game.env import STS2GameEnv
    env = STS2GameEnv(character_id="Ironclad", ascension_level=asc, max_acts=3, reuse_engine=True, flat_obs=False, stall_turns=20)
    with tempfile.TemporaryDirectory(prefix="review_") as here:
        for seed, card, tries, keep in jobs:
            told = {"commit": [card] if card else []}
            env.reset(options={"run_seed": seed, **told})
            kept = {"saves": {}, "told": {}, "cards": {}}
            info, saves = play(env, think, kept, os.path.join(here, "true.save")), kept["saves"]
            run = record(kept, info, seed)
            out = {"seed": seed, "card": card, "won": bool(info["player_won"]), "floor": None, "true": [], "rebuilt": [], "err": info["engine_error"]}
            if keep:
                out["run"] = run
            states = [s for s in history(run, lambda i: kept["cards"].get(i) == "Rare") if s["floor"] in saves]
            if tries and states:
                at = random.Random(int(seed)).choice(states)
                out.update(floor=at["floor"], act=at["act"], kind=at["kind"])
                path = os.path.join(here, f"x_A{asc}_a{at['act']}_f{at['floor']}.save")
                for k in range(tries):
                    for what in ("true", "rebuilt"):
                        d = saves[at["floor"]]
                        if what == "rebuilt":
                            d = put(world(lambda m: _checked(env._client.request(m)), str(7_000_000 + k), at["first_act"], at["act"] + (at["kind"] == "boss" and at["act"] < 3),
                                          os.path.join(here, "base.save"), asc), at, random.Random(k))
                        with open(path, "w", encoding="utf-8") as f:
                            json.dump(d, f)
                        env.reset(options={"load_save": path, "run_seed": str(k), **told})
                        info = play(env, think)
                        out[what].append(bool(info["player_won"]))
                        out["err"] = out["err"] or info["engine_error"]
            yield out
    env.close()


def verdicts(tries: int = 1000, shared: float = 0.4) -> None:
    """Both stages of review.py with made-up results: a choice with three other options, one of them better by a known cost.
    *shared*: the share of worlds in which all options have the same luck."""
    luck = np.random.default_rng(1)

    def rows(chances, n):
        own, same = luck.random((n, len(chances))), luck.random((n, 1))
        return [{"won": w, "with": w} for r in np.where(luck.random((n, 1)) < shared, same, own) < np.array(chances) for w in [dict(enumerate(r.tolist()))]]
    for p in (0.6, 0.8, 0.95):
        for cost in (0, 0.05, 0.1):
            called = 0
            for _ in range(tries):
                first = rows([p - cost, p, *[p - cost] * 2], 60)
                best = max((1, 2, 3), key=lambda j: gap(first, j, 0, None)[0])
                if gap(first, best, 0, None)[0] <= 0:
                    continue
                again = []
                for upto in (100, 300, 600, 900):
                    again += rows([p - cost, p if best == 1 else p - cost], upto - len(again))
                    if settled(*gap(again, 1, 0, None)):
                        break
                called += verdict({"gap": gap(again, 1, 0, None)}) == "costly"
            print(f"chance to win {p:.0%}, cost {100 * cost:.0f} points: called costly in {called / tries:.1%}", flush=True)


def main() -> None:
    import argparse
    if sys.argv[1:] == ["--verdicts"]:
        return verdicts()

    import eval_rules as er
    from battle_log import find_card
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ckpt"), ap.add_argument("runs", type=int), ap.add_argument("tries", type=int), ap.add_argument("out")
    ap.add_argument("--card", help="key card; several, separated by commas, take turns"), ap.add_argument("--records", help="folder for the runs' records"), ap.add_argument("--first", type=int, default=3_100_000, help="seed of the first run"), ap.add_argument("--engines", type=int, default=44)
    a = ap.parse_args()
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("STS2_REUSE_RUNS", "500")
    er.at_home(os.getcwd())
    cards = [find_card(c) for c in a.card.split(",")] if a.card else [None]
    jobs = [(str(a.first + i), cards[i % len(cards)], a.tries, bool(a.records)) for i in range(a.runs)]
    rows = er.on_gpu(a.ckpt, jobs, 10, set(), a.engines, check) if a.engines else list(check(iter(jobs), 10, set(), er.own_model(a.ckpt)))
    for r in rows:
        if a.records:
            os.makedirs(a.records, exist_ok=True)
            with open(os.path.join(a.records, r["seed"] + ".run"), "w", encoding="utf-8") as f:
                json.dump(r.pop("run"), f, indent=1)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rows, f)
    ok = [r for r in rows if r["true"] and not r["err"]]
    print(f"{len(rows)} runs, {sum(r['won'] for r in rows)} won, {sum(bool(r['err']) for r in rows)} with an error")
    if len(ok) > 2:
        t, b = (np.array([np.mean(r[k]) for r in ok]) for k in ("true", "rebuilt"))
        d = b - t
        print(f"{len(ok)} states: true {t.mean():.1%}, rebuilt {b.mean():.1%}, difference {100 * d.mean():+.1f} +-{100 * d.std(ddof=1) / len(d) ** 0.5:.1f} points; correlation {np.corrcoef(t, b)[0, 1]:.2f}")
        for act in (1, 2, 3):
            m = np.array([r["act"] == act for r in ok])
            if m.sum() > 2:
                print(f"  act {act}: {m.sum()} states, true {t[m].mean():.1%}, rebuilt {b[m].mean():.1%} ({100 * d[m].mean():+.1f} +-{100 * d[m].std(ddof=1) / m.sum() ** 0.5:.1f})")


if __name__ == "__main__":
    main()
