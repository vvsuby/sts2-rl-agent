"""Tables from the runs of scripts/eval_promise.py: what a promised card costs and what it brings, pooled and card by card.

    python scripts/promise_table.py RUNS.jsonl.gz [LOOK.json] [--cards] [--curve steer:2:0,steer:4:0] [--draws 4000] [--check]
                                    [--hold-out configs/promise_hold_out.json]

LOOK.json (a results file of the same network and seeds without a promise) stands in for the condition "none".
use    share of the run's fights in which the named card was played (0 if it was never held): what "the deck is built around it" means
held   the card is in the deck at the end; ever = the deck held it at some choice; kept = held at the end, of the runs in which taking it
       at the first offer ("on"; "off" for the conditions without the flag) got it at all
cost   wins minus the wins of the same seeds without a promise, in points
Intervals: 95% from a bootstrap over seeds (a seed is played with several cards and conditions, which stay together).
chord  cost of "own" minus the point on the straight line none - on at its held share: above 0 = choosing the moment is worth something
curve  cost of "own" minus the cost of steering at the same use (straight line between the two settings around it)
--hold-out  test T4: what the mark of a promise does for cards never promised in training, against the other cards of their group
--check only the stop rules of docs/PROMISE_TEST.md: engine errors, "own" = "on" where the card never came, "none" = the look of the same network
"""
import argparse
import gzip
import json
from collections import defaultdict

import numpy as np

name = lambda c: c.split(".")[-1].rstrip("+")


def load(path, look=None):
    runs = {(r["seed"], r["card"], r["cond"]): r for r in map(json.loads, gzip.open(path, "rt", encoding="utf-8")) if not r["err"]}
    none = {s: r for (s, _, c), r in runs.items() if c == "none"}
    if look:
        none = {int(r["seed"]): {"won": int(r["won"]), "floor": r["floor"], "deck": r["cards"], "plays": None, "fights": 1} for r in json.load(open(look, encoding="utf-8"))["results"]
                if not r["engine_error"]} | none
    return runs, none


def rows(runs, none, cond, cards=None):
    """One row a run: seed, cost, use, held, ever, feasible, held without a promise, use without a promise."""
    out = []
    rule = "on" if cond.split(":")[0] in ("own", "on", "loud") else "off"
    for (s, card, c), r in runs.items():
        if c != cond or s not in none or (cards and card not in cards):
            continue
        b, first = none[s], runs.get((s, card, rule)) or runs.get((s, card, "on")) or {}
        out.append((s, 100.0 * (r["won"] - b["won"]), 100.0 * (r["plays"] or {}).get(card, 0) / max(r["fights"], 1), 100.0 * (card in map(name, r["deck"])),
                    100.0 * (r["held_at"] is not None), first.get("held_at") is not None, 100.0 * (card in map(name, b["deck"])),
                    100.0 * (b["plays"] or {}).get(card, 0) / max(b["fights"], 1), 100.0 * r["won"]))
    return np.array(out, float).reshape(-1, 9)


class Seeds:
    """Bootstrap weights over seeds; mean(a, k) = the mean of column k of *a* in every draw (first entry: the data as they are)."""

    def __init__(self, seeds, draws, rng=0):
        self.at = {s: i for i, s in enumerate(sorted(seeds))}
        n = len(self.at)
        w = np.random.default_rng(rng).multinomial(n, np.full(n, 1 / n), size=draws)
        self.w = np.vstack([np.ones(n), w]).astype(np.float32)

    def mean(self, a, k):
        i = np.array([self.at[s] for s in a[:, 0]], int)
        top, bottom = np.zeros(len(self.at)), np.zeros(len(self.at))
        np.add.at(top, i, a[:, k])
        np.add.at(bottom, i, 1.0)
        return (self.w @ top) / np.maximum(self.w @ bottom, 1e-9)


def show(x, unit=""):
    lo, hi = np.percentile(x[1:], [2.5, 97.5])
    return f"{x[0]:+.2f}{unit} [{lo:+.2f}, {hi:+.2f}]"


def hold_out(runs, none, path, draws):
    """T4 of docs/PROMISE_TEST.md. Gain = use (or held) with the promise less without it, a card's mean over its runs; the groups count equally. Chance: as many
    cards of each group drawn at random, as if the held-out cards were cards like the others."""
    h = json.load(open(path, encoding="utf-8"))
    for what, i, j in (("use", 2, 7), ("held", 3, 6)):
        gain = {k: (t[:, i] - t[:, j]).mean() for g in h["groups"] for k in g if len(t := rows(runs, none, "own", {k}))}
        groups = [[k for k in g if k in gain] for g in h["groups"]]
        side = lambda new, inside: [np.mean([gain[k] for k in g if (k in new) == inside]) for g in groups]
        ratio = lambda new: sum(side(new, True)) / sum(side(new, False))
        real, rng = set(h["held_out"]), np.random.default_rng(0)
        by_chance = np.array([ratio({k for g in groups for k in rng.choice(g, len(real & set(g)), replace=False)}) for _ in range(draws)])
        print(f"T4 by {what}: the {len(real)} new cards gain {np.mean(side(real, True)):.1f}, the trained cards of their groups {np.mean(side(real, False)):.1f} points: ratio {ratio(real):.2f}"
              f" (random cards {np.percentile(by_chance, 2.5):.2f} to {np.percentile(by_chance, 97.5):.2f}, as low as this in {np.mean(by_chance <= ratio(real)):.1%}); by group "
              + ", ".join(f"{a:.0f}/{b:.0f}" for a, b in zip(side(real, True), side(real, False))))


def check(path, look):
    raw = list(map(json.loads, gzip.open(path, "rt", encoding="utf-8")))
    runs, looked = {(r["seed"], r["card"], r["cond"]): r for r in raw}, {int(r["seed"]): r for r in json.load(open(look, encoding="utf-8"))["results"]} if look else {}
    same = lambda a, b: (int(a["won"]), a["floor"]) == (int(b["won"]), b["floor"])
    never = [(r, runs[s, c, "on"]) for (s, c, k), r in runs.items() if k == "own" and (s, c, "on") in runs and not runs[s, c, "on"]["offers"] and runs[s, c, "on"]["held_at"] is None]
    again = [(r, looked[s]) for (s, _, k), r in runs.items() if k == "none" and s in looked]
    ok = True
    for what, x, good in (("runs without an engine error", [not r["err"] for r in raw], 0.998), ("own = on where the card never came", [same(*p) for p in never], 0.98), ("none = the look", [same(*p) for p in again], 0.98)):
        share = sum(x) / len(x) if x else float("nan")
        ok &= not x or share >= good
        print(f"{what}: {sum(x)} of {len(x)} = {share:.2%} (at least {good:.1%})")
    print("CHECK", "OK" if ok else "FAILED: stop and repair")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs"), ap.add_argument("look", nargs="?")
    ap.add_argument("--cards", action="store_true"), ap.add_argument("--curve"), ap.add_argument("--draws", type=int, default=4000), ap.add_argument("--check", action="store_true")
    ap.add_argument("--hold-out")
    a = ap.parse_args()
    if a.check:
        return check(a.runs, a.look)
    runs, none = load(a.runs, a.look)
    conds = [c for c in dict.fromkeys(c for _, _, c in runs) if c != "none"]
    table = {c: rows(runs, none, c) for c in conds}
    boot = Seeds({int(s) for t in table.values() for s in t[:, 0]}, a.draws)
    m = {c: {k: boot.mean(t, i) for k, i in (("cost", 1), ("use", 2), ("held", 3), ("ever", 4), ("free", 6), ("free_use", 7), ("won", 8))} for c, t in table.items() if len(t)}
    print(f"{'condition':14s} {'runs':>6s} {'won':>6s}  {'cost in points [95%]':28s} {'use':>6s} {'held':>6s} {'ever':>6s} {'kept':>6s}")
    for c, t in table.items():
        kept = t[t[:, 5] > 0]
        print(f"{c:14s} {len(t):6d} {m[c]['won'][0]:5.1f}%  {show(m[c]['cost']):28s} {m[c]['use'][0]:5.1f}% {m[c]['held'][0]:5.1f}% {m[c]['ever'][0]:5.1f}% {kept[:, 3].mean() if len(kept) else float('nan'):5.1f}%")
    any_ = next(iter(m.values()))
    print(f"without a promise the named card is held in {any_['free'][0]:.1f}% of the runs at the end" + (f" and played in {any_['free_use'][0]:.1f}% of the fights" if any_["free_use"][0] else ""))
    if "own" in m and "on" in m:
        share = (m["own"]["held"] - m["own"]["free"]) / np.maximum(m["on"]["held"] - m["on"]["free"], 1e-6)
        print("chord: own minus the line none - on at its held share", show(m["own"]["cost"] - share * m["on"]["cost"]))
        print("own minus on", show(m["own"]["cost"] - m["on"]["cost"]))
        t = table["own"]
        never = t[t[:, 5] == 0]
        print(f"where the card never came ({len(never)} runs): cost of the promise {show(Seeds({int(s) for s in never[:, 0]}, a.draws).mean(never, 1))}" if len(never) else "")
    if "off" in m and "on" in m:
        print("the flag after the take: on minus off, wins", show(m["on"]["cost"] - m["off"]["cost"]), "| use", show(m["on"]["use"] - m["off"]["use"], "%"))
    if a.curve and "own" in m:
        lo, hi = a.curve.split(",")
        w = (m["own"]["use"] - m[lo]["use"]) / (m[hi]["use"] - m[lo]["use"])
        print(f"curve: own minus steering at the same use (between {lo} and {hi}, weight {w[0]:.2f})", show(m["own"]["cost"] - (1 - w) * m[lo]["cost"] - w * m[hi]["cost"]))
    if a.hold_out:
        hold_out(runs, none, a.hold_out, a.draws)
    if a.cards:
        cards = sorted({k for _, k, _ in runs if k})
        by = {c: {k: rows(runs, none, c, {k}) for k in cards} for c in table}
        print("\ncard".ljust(23) + " ".join(f"{c[:12]:>24s}" for c in table) + "   (kept when it could be had / use / cost)")
        for k in cards:
            cells = []
            for c in table:
                t = by[c][k]
                f = t[t[:, 5] > 0]
                cells.append(f"{f[:, 3].mean() if len(f) else 0:4.0f}% {t[:, 2].mean():4.0f}% {t[:, 1].mean():+5.1f}±{t[:, 1].std() / max(len(t), 1) ** .5:3.1f}" if len(t) else "")
            print(f"{k:22s}" + " ".join(f"{x:>24s}" for x in cells))


if __name__ == "__main__":
    main()
