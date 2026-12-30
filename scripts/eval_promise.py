"""What does a promised card cost, and what does it bring? Greedy runs with one named card and one condition each, to be read
beside the same seeds without a promise (scripts/promise_table.py).

    python scripts/eval_promise.py CKPT OUT.jsonl.gz --conds none,own,on,off,steer:4:0 --cards all --seeds 0:4800 --per-card 300

Conditions (the card is named in all of them but "none"; in every one the network plays, greedily):
    none         no promise: one run a seed, the measure for all others
    own[:B]      the network sees the promise (entities.COMMIT) and chooses; B is added to the scores of taking the card, as in steer
    loud:F[:G]   as own, with the promise F times as strong as in training outside fights, G times in them (1 if not given)
    plan:F[:G]   as own, and the cards that fit the named one (rollout_worker.THEMES) are promised too, F times as strong, outside fights
    on[:F:G]     it sees the promise (F and G as in loud), and the card is taken at the first offer where it can be had
    off          the same rule, but the network is not told
    steer:B[:P]  the network is not told; B is added to the scores of the actions that take or buy the card until the deck has held
                 one, P to those that play it until it has been played once in the fight
Card i of the list plays the seeds with seed mod k = i mod k, k = seeds / per-card, so that all conditions of a card share seeds
and every seed is used by about as many cards. Dev seeds are 1,000,000 + i; --base 2000000 = the pool for the last word, once.
One line a run: won, floor, fights, how many of them saw each card played, every offer of the named card, the deck at the end.
Engines: --engines 44 on a free GPU; --cpu plays in this process. Two evaluations side by side, --part 0/2 and --part 1/2 with 40 engines and
a file each, use the GPU better; the two files put together (cat) are the one file of a single evaluation, in another order. OUT is written in parts of 20,000 runs; runs in it are not played again.
"""
import argparse
import gzip
import json
import os
import sys
import time
import zlib
from collections import Counter

import numpy as np

sys.path[:0] = [os.path.join(os.getcwd(), "scripts"), os.getcwd()]
bare = lambda c: str(c.get("id") or "").split(".", 1)[-1]


def takes(s: dict, cmds: list[dict], card: str) -> list[int]:
    """Which of the choices *cmds* outside a fight put *card* into the deck: a reward, a bundle, an event's cards, the shop, an ancient's relic."""
    from sts2_env.game.entities import brings
    d, cards, bundles = s.get("decision"), s.get("cards") or [], s.get("bundles") or []
    if d == "card_select":  # cards of the deck (to upgrade, to remove, ...) are no offer
        deck = {bare(c) for c in (s.get("player") or {}).get("deck") or []}
        if s.get("select_purpose") in ("upgrade", "remove", "transform", "enchant") or all(bare(c) in deck for c in cards):
            return []
    at = {c.get("index", k) if d in ("card_reward", "shop") else k for k, c in enumerate(cards) if bare(c) == card}

    def does(cmd):
        a, g = cmd.get("action"), cmd.get("args") or {}
        if a in ("select_card_reward", "buy_card"):
            return g.get("card_index") in at
        if a == "choose_option":
            return any(brings(o) == card for o in s.get("options") or [] if o.get("index") == g.get("option_index"))
        if a == "select_bundle":
            return any(bare(c) == card for c in bundles[g["bundle_index"]].get("cards") or [])
        return cmd.get("toggle") in at or (a == "select_cards" and int(s.get("max_select") or 1) <= 1 and int(g["indices"]) in at)
    return [i for i, c in enumerate(cmds) if does(c)]


def run(jobs, asc, rules, think):
    from sts2_env.game.entities import COMMIT, hid
    from sts2_env.game.env import STS2GameEnv
    from sts2_env.game.rollout_worker import THEMES
    env = STS2GameEnv(character_id="Ironclad", ascension_level=asc, max_acts=3, reuse_engine=True, flat_obs=False,
                      stall_turns=int(os.environ.get("STS2_STALL", 0)))
    job = next(jobs, None)
    while job is not None:
        following = next(jobs, None)
        seed, card, cond = job.split("|")
        kind, *nums = cond.split(":")
        take, play = ([float(x) for x in nums] + [0.0, 0.0])[:2]
        loud = (take, play if nums[1:] else 1.0) if kind in ("loud", "plan") or (kind == "on" and nums) else (1.0, 1.0)  # outside fights, in them
        if kind in ("on", "off", "loud", "plan"):
            take, play = 0.0 if kind in ("loud", "plan") else 1e4, 0.0
        fits = sorted({c for a, b in THEMES for own, other in ((a, b), (b, a)) if card in own for c in other} - {card}) if kind == "plan" else []
        env.reset(options={"run_seed": seed, "next_run_seed": following and following.split("|")[0],
                           **({"commit": [card, *fits]} if kind in ("own", "on", "loud", "plan") else {})})
        fights, in_fight, now, plays, offers, held = 0, False, set(), Counter(), [], None
        while True:
            s, legal, fight = env._state or {}, env._legal(), env._in_combat
            if fight and not in_fight:
                fights, now = fights + 1, set()
            in_fight = fight
            e = env.entities()
            if loud[fight] != 1:
                e["tok_num3"] = e["tok_num3"].copy()
                e["tok_num3"][(e["tok_id"] != hid("CARD." + card)) if fits and not fight else slice(None), COMMIT] *= loud[fight]
            if len(e["cand_action"]) == 0:
                action = int(np.flatnonzero(env.action_masks())[0])
            else:
                cmds, scores, mine = [legal[int(a)] for a in e["cand_action"]], np.array(think(env, e)[0], np.float64), []
                if fight:
                    hand = {c.get("index", i): bare(c) for i, c in enumerate(s.get("hand") or [])}
                    name = [hand.get((c.get("args") or {}).get("card_index")) if c.get("action") == "play_card" else None for c in cmds]
                    if play and card not in now:
                        scores[[i for i, n in enumerate(name) if n == card]] += play
                elif card:
                    p = s.get("player") or {}
                    if held is None and any(bare(c) == card for c in p.get("deck") or []):
                        held = env.total_floor
                    mine = takes(s, cmds, card)
                    if take and held is None:
                        scores[mine] += take
                k = int(np.argmax(scores))
                if fight and name[k] and name[k] not in now:
                    now.add(name[k])
                    plays[name[k]] += 1
                poor = not mine and card and s.get("decision") == "shop" and any(bare(c) == card and c.get("is_stocked", True) for c in s.get("cards") or [])
                if mine or poor:  # [floor, where, taken (-1: not the gold for it), copies held, HP share]
                    row = [env.total_floor, s["decision"], -1 if poor else int(k in mine), sum(bare(c) == card for c in p.get("deck") or []),
                           round((p.get("hp") or 0) / max(p.get("max_hp") or 1, 1), 2)]
                    if offers and offers[-1][:2] == row[:2] and offers[-1][2] < 1:
                        offers.pop()  # the same shop or screen, looked at again
                    offers.append(row)
                action = int(e["cand_action"][k])
            _, _, term, trunc, info = env.step(action)
            if term or trunc:
                break
        p = (env._state or {}).get("player") or {}
        yield {"seed": int(seed), "card": card, "cond": cond, "won": int(info["player_won"]), "floor": int(info["floor"]), "err": info["engine_error"] or None,
               "stalled": int(bool(info["stalled"])), "fights": fights, "plays": dict(plays), "offers": offers, "held_at": held,
               "deck": [bare(c) + ("+" if c.get("upgraded") else "") for c in p.get("deck") or []], "relics": len(p.get("relics") or []), "relic_names": [str(r.get("id")).split(".")[-1] for r in p.get("relics") or []],
               **({"paid": info["commit_paid"], "paid_of": info["commit_fights"]} if env.commit else {})}
        job = following
    env.close()


def there(path) -> list[dict]:
    """The runs in *path*. If the PC died while a part was written, nothing behind that point can be read: the file is written anew with what is whole."""
    rows = []
    if os.path.exists(path):
        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                rows.extend(map(json.loads, f))
        except (EOFError, ValueError, zlib.error, gzip.BadGzipFile) as x:
            print(f"{path} is cut ({x!r}): on with the {len(rows)} runs that can be read", flush=True)
            with gzip.open(path + ".new", "wt", encoding="utf-8") as f:
                f.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
            os.replace(path + ".new", path)
    return rows


def jobs_of(a) -> list[str]:
    from sts2_env.game.rollout_worker import commit_pool
    cards = list(commit_pool()) if a.cards == "all" else a.cards.split(",")
    unknown = set(cards) - set(commit_pool())
    assert not unknown, f"not in the pool: {unknown}"
    lo, hi = map(int, a.seeds.split(":"))
    step = max(1, (hi - lo) // a.per_card)
    out = []
    for i in range(lo, hi):
        for cond in a.conds.split(","):
            out += [f"{a.base + i}||none"] if cond == "none" else [f"{a.base + i}|{c}|{cond}" for j, c in enumerate(cards) if (i - lo) % step == j % step]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"), ap.add_argument("out")
    ap.add_argument("--conds", default="none,own,on,off"), ap.add_argument("--cards", default="all")
    ap.add_argument("--seeds", default="0:4800"), ap.add_argument("--per-card", type=int, default=300)
    ap.add_argument("--base", type=int, default=1_000_000), ap.add_argument("--engines", type=int, default=44), ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--part", default="0/1", help="i/n: only every n-th run, from run i on")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)  # now, not behind an hour of runs
    import eval_rules as er
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    er.at_home(os.getcwd())
    done = {f"{r['seed']}|{r['card']}|{r['cond']}" for r in there(a.out)}
    first, parts = map(int, a.part.split("/"))
    jobs, t = [j for j in jobs_of(a)[first::parts] if j not in done], time.time()
    print(f"{len(jobs)} runs to play, {len(done)} there already", flush=True)
    n = bad = 0
    # in parts, so that a stop loses little; a gzip file may be written in parts
    for k in range(0, len(jobs), 20_000):
        part = jobs[k:k + 20_000]
        res = list(run(iter(part), 10, set(), er.own_model(a.ckpt))) if a.cpu else er.on_gpu(a.ckpt, part, 10, set(), a.engines, run)
        with gzip.open(a.out, "at", encoding="utf-8") as f:
            f.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in res)
        n, bad = n + len(res), bad + sum(bool(r["err"]) for r in res)
        print(f"{n} of {len(jobs)} runs, {bad} errors, {time.time() - t:.0f} s", flush=True)
    rows = there(a.out) if a.cards != "all" else []
    for cond in a.conds.split(","):
        for card in [*a.cards.split(","), "all"]:
            g = [r for r in rows if r["cond"] == cond and card in ("all", r["card"])]
            if g:
                held = sum(r["card"] in {c.removeprefix("CARD.").rstrip("+") for c in r["deck"]} for r in g)
                print(f"{cond:<6}{card:<18}{sum(r['won'] for r in g):>5} of {len(g):>5} won, {100 * sum(r['won'] for r in g) / len(g):.1f}%"
                      + (f"; key card in {100 * held / len(g):.0f}% of the final decks" if cond != "none" else ""), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
