"""Does advice help a weaker player to the deck it wants? A student plays; a stronger teacher may answer its card rewards and shops.

    python scripts/coach.py STUDENT.pt TEACHER.pt OUT.jsonl.gz --cards RUPTURE,BARRICADE --per-card 400

Every run names a key card the student wants. Advice (all of a card's runs share their seeds):
    alone    none: the student chooses
    plain    the teacher chooses the cards of rewards and shops, and is not told what the student wants
    take     the same, but the first copy of the key card is taken wherever it can be had: what a fixed rule makes of advice that does not know the goal
    goal     as plain, but the teacher is told
Fights, map, events and rest sites are the student's in all of them. One line a run: won, the final deck, how often the teacher was asked
and how often it disagreed with the student.
"""
import argparse
import gzip
import json
import os
import sys

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
ADVICE, ASK = ("alone", "plain", "take", "goal"), 100  # added to the flags of an observation the teacher is to judge


def both(ckpt: str, device="cpu"):
    """STUDENT.pt+TEACHER.pt as one network: observations marked with ASK get the teacher's answer, all others the student's."""
    import torch
    from train_entity import Team, load
    student, teacher = (load(p, device) for p in ckpt.split("+"))

    class Both(Team):
        def forward(self, b, **kw):
            ask = b["cand_flag"][:, :1] >= ASK
            b = {**b, "cand_flag": b["cand_flag"] % ASK}
            (x, v), (y, w) = student(b)[:2], teacher(b)[:2]
            return torch.where(ask, y, x), torch.where(ask[:, 0], w, v)
    return Both([student, teacher])


def play_both(pair: str, jobs: list, engines: int, run) -> list:
    """eval_rules.on_gpu with the two networks of *pair*, see both(); engines = 0: in this process, on the processor."""
    if engines:
        import eval_rules as er
        import train_entity
        train_entity.load, one = lambda p, device="cpu", *x: both(p, device) if "+" in p else one(p, device, *x), train_entity.load
        return er.on_gpu(pair, jobs, 10, set(), engines, run)
    import torch
    from sts2_env.game.entity_model import collate
    net = both(pair).eval()

    def think(env, e):
        with torch.no_grad():
            x, v = net(collate([e], "cpu"))
        return x[0].numpy(), float(v[0])
    return list(run(iter(jobs), 10, set(), think))


def run(jobs, asc, rules, think):
    from eval_promise import takes
    from sts2_env.game.env import STS2GameEnv
    env = STS2GameEnv(character_id="Ironclad", ascension_level=asc, max_acts=3, reuse_engine=True, flat_obs=False, stall_turns=20)
    for job in jobs:
        seed, card, advice = job.split("|")
        env.reset(options={"run_seed": seed, "commit": [card]})
        asked = other = held = 0
        while True:
            e = env.entities()
            if len(e["cand_action"]):
                a = int(e["cand_action"][int(np.argmax(think(env, e)[0]))])
                if advice != "alone" and not env._in_combat and env._state.get("decision") in ("card_reward", "shop"):
                    goal, mine, cmds = env.commit, a, [env._legal()[int(x)] for x in e["cand_action"]]
                    held |= any(str(c.get("id")).split(".")[-1] == card for c in env._state["player"]["deck"])
                    if advice in ("plain", "take"):
                        env.commit, env._shown, env._partners = (), (), {}
                        e = env.entities()
                    a = int(e["cand_action"][int(np.argmax(think(env, {**e, "cand_flag": e["cand_flag"] + ASK})[0]))])
                    if env.commit != goal:
                        env.commit = goal
                        env._show_promise(env._state)
                    if advice == "take" and not held and (first := takes(env._state, cmds, card)):
                        a = int(e["cand_action"][first[0]])
                    asked, other = asked + 1, other + (a != mine)
            else:
                a = int(np.flatnonzero(env.action_masks())[0])
            _, _, term, trunc, info = env.step(a)
            if term or trunc:
                break
        deck = [str(c.get("id")).split(".")[-1] + ("+" if c.get("upgraded") else "") for c in ((env._state or {}).get("player") or {}).get("deck") or []]
        yield {"seed": int(seed), "card": card, "advice": advice, "won": int(info["player_won"]), "floor": int(info["floor"]), "err": info["engine_error"] or None, "asked": asked, "other": other, "deck": deck}
    env.close()


def read(path: str) -> None:
    from sts2_env.game.env import PARTNERS
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(x) for x in f]
    has = lambda r: r["card"] in {c.rstrip("+") for c in r["deck"]}
    fit = lambda r: sum(c.rstrip("+") in PARTNERS.get(r["card"], {}) for c in r["deck"])
    by = {a: {(r["seed"], r["card"]): r for r in rows if r["advice"] == a and not r["err"]} for a in ADVICE}
    same, first = sorted(set.intersection(*(set(x) for x in by.values() if x))), next(a for a in ADVICE if by[a])
    print(f"{len(same)} runs for each advice, {sum(bool(r['err']) for r in rows)} errors")
    what = {"won": lambda r: r["won"], "key card in the deck": has, "won with it": lambda r: r["won"] and has(r), "cards with synergy": fit}
    for a in ADVICE:
        if by[a]:
            v = {k: np.array([float(f(by[a][s])) for s in same]) for k, f in what.items()}
            base = {k: np.array([float(f(by[first][s])) for s in same]) for k, f in what.items()}
            show = lambda k: f"{v[k].mean():.2f}" if k == "cards with synergy" else f"{v[k].mean():.1%}"
            print(f"{a:<6}" + "; ".join(f"{k} {show(k)}" + ("" if a == first else f" ({(100 if '%' in show(k) else 1) * (v[k] - base[k]).mean():+.2f} +-{(100 if '%' in show(k) else 1) * (v[k] - base[k]).std(ddof=1) / len(same) ** 0.5:.2f})") for k in what)
                  + ("" if a == "alone" else f"; other choice than the student's {sum(by[a][s]['other'] for s in same) / max(sum(by[a][s]['asked'] for s in same), 1):.0%}"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("student", nargs="?"), ap.add_argument("teacher", nargs="?"), ap.add_argument("out", nargs="?"), ap.add_argument("--read")
    ap.add_argument("--cards", default="RUPTURE"), ap.add_argument("--per-card", type=int, default=400), ap.add_argument("--first", type=int, default=3_200_000, help="seed of the first run")
    ap.add_argument("--advice", default=",".join(ADVICE)), ap.add_argument("--engines", type=int, default=44)
    a = ap.parse_args()
    if a.read:
        return read(a.read)
    import eval_rules as er
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("STS2_REUSE_RUNS", "500")
    er.at_home(os.getcwd())
    jobs = [f"{a.first + i * len(a.cards.split(',')) + j}|{c}|{how}" for i in range(a.per_card) for j, c in enumerate(a.cards.split(",")) for how in a.advice.split(",")]
    pair = f"{a.student}+{a.teacher}"
    rows = play_both(pair, jobs, a.engines, run)
    with gzip.open(a.out, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in sorted(rows, key=lambda r: (r["card"], r["seed"], r["advice"])))
    read(a.out)


if __name__ == "__main__":
    main()
