"""Tables from the runs of scripts/eval_promise.py: what a promised card costs and what it brings, pooled and card by card.

    python scripts/promise_table.py RUNS.jsonl.gz [LOOK.json] [--cards] [--curve auto | steer:2:0,steer:4:0] [--draws 4000] [--check]
                                    [--hold-out configs/promise_hold_out.json [--against RUNS_OF_THE_FINAL_NETWORK.jsonl.gz]] [--tests PUPIL.jsonl.gz]

LOOK.json (a results file of the same network and seeds without a promise) stands in for the condition "none"; it does not say which cards were played.
use    share of the run's fights in which the named card was played (0 if it was never held): what "the deck is built around it" means
held   the card is in the deck at the end; ever = the deck held it at some choice; kept = held at the end, of the runs in which taking it
       at the first offer ("on"; "off" for the conditions without the flag) got it at all
wins   less the wins of the same seeds without a promise, in points: below 0 = that is what the condition costs
Intervals: 95% from a bootstrap over seeds (a seed is played with several cards and conditions, which stay together).
T2     wins of "own" less the point on the straight line none - on at its held share: above 0 = choosing the moment is worth something
T1     what "own" costs less what steering costs at the same use (straight line between the two settings around it): below 0 = the promise is
       cheaper. --curve auto takes the pair of settings by the rule of docs/PROMISE_TEST.md: the one whose line costs least there
--hold-out  test T4: what the mark of a promise does for cards never promised in training, against the other cards of their group;
       --against: each side as a share of what the final network gains on the same cards, for cards differ in what a promise can do for them
--tests  T1 to T5 with their errors shared by Holm, and the cards that surely cost wins (after A-test; RUNS there, the pupil's runs here)
--partners  do the decks around a promised card hold what goes with it (sts2_env/game/partners.json)? against the decks that hold the card without a promise,
            and against the other conditions on the same runs
--check only the stop rules of docs/PROMISE_TEST.md: engine errors, "own" = "on" where the card never came, "none" = the look of the same network
"""
import argparse
import gzip
import json
import math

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
    """One row a run: seed, wins against none, use, held, ever, feasible, held without a promise, use without a promise (nan: not known), won."""
    out = []
    rule = "on" if cond.split(":")[0] in ("own", "on", "loud") else "off"
    for (s, card, c), r in runs.items():
        if c != cond or s not in none or (cards and card not in cards):
            continue
        b, first = none[s], runs.get((s, card, rule)) or runs.get((s, card, "on")) or {}
        out.append((s, 100.0 * (r["won"] - b["won"]), 100.0 * (r["plays"] or {}).get(card, 0) / max(r["fights"], 1), 100.0 * (card in map(name, r["deck"])),
                    100.0 * (r["held_at"] is not None), first.get("held_at") is not None, 100.0 * (card in map(name, b["deck"])),
                    float("nan") if b["plays"] is None else 100.0 * b["plays"].get(card, 0) / max(b["fights"], 1), 100.0 * r["won"]))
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


def hold_out(runs, none, path, draws, final=None):
    """T4 of docs/PROMISE_TEST.md. Gain = use (or held) with the promise less without it, a card's mean over its runs; the groups count equally. final (runs, none of the
    final network, which was promised every card): the ratio is divided by the same ratio there. The interval: cards drawn again within their group. Chance: as many
    cards of each group drawn at random, as if the held-out cards were cards like the others. Returns the ratio by use and how often its draws are 0.5 or less."""
    h, rng, out = json.load(open(path, encoding="utf-8")), np.random.default_rng(0), None
    for what, i, j in (("use", 2, 7), ("held", 3, 6)):
        gains = [{k: (t[:, i] - t[:, j]).mean() for g in h["groups"] for k in g if len(t := rows(*x, "own", {k}))} for x in ((runs, none), final) if x]
        groups = [[k for k in g if all(k in x for x in gains)] for g in h["groups"]]
        new, old = ([[k for k in g if (k in h["held_out"]) == side] for g in groups] for side in (True, False))
        mean = lambda x, cards: np.mean([np.mean([x[k] for k in g]) for g in cards])
        ratios = lambda new, old: [mean(x, new) / mean(x, old) for x in gains]
        ratio = lambda new, old: (r := ratios(new, old))[0] / (r[1] if final else 1.0)
        if not np.isfinite(real := ratio(new, old)):
            print(f"T4 by {what}: not known, it needs runs of the condition none")
            continue
        again = np.array([ratio([list(rng.choice(g, len(g))) for g in new], [list(rng.choice(g, len(g))) for g in old]) for _ in range(draws)])
        mixed = [[list(rng.permutation(g)) for g in groups] for _ in range(draws)]
        chance = np.array([ratio([g[:len(n)] for g, n in zip(x, new)], [g[len(n):] for g, n in zip(x, new)]) for x in mixed])
        print(f"T4 by {what}: ratio {real:.2f} [{np.percentile(again, 2.5):.2f}, {np.percentile(again, 97.5):.2f}] (random cards {np.percentile(chance, 2.5):.2f} to {np.percentile(chance, 97.5):.2f}, as low"
              f" as this in {np.mean(chance <= real):.1%}): the {sum(map(len, new))} new cards gain {mean(gains[0], new):.1f}, the trained cards of their groups {mean(gains[0], old):.1f} points"
              + (f"; in the final network {mean(gains[1], new):.1f} and {mean(gains[1], old):.1f}, so the trained cards reach {mean(gains[0], old) / mean(gains[1], old):.0%} of its gain" if final else "")
              + "; by group " + ", ".join(f"{mean(gains[0], [x]):.0f}/{mean(gains[0], [y]):.0f}" for x, y in zip(new, old)))
        out = out or (real, (1 + np.sum(again <= 0.5)) / (1 + draws))
    return out


def partners(runs, none, goes, least=10):
    """What the decks around a promised card hold of its partners, against the decks of the runs without a promise that hold the card. Every card counts as often as it has decks of its own; cards with fewer
    than *least* decks on a side are left out. {card: (decks, share with a partner, partners a deck, wins) of both sides}, printed with the pooled difference (95%, runs as independent)."""
    out, off, err = {}, [], []
    for k, v in goes.items():
        mine = [p for p in v if not p.startswith("R:")]
        own = [r for (_, c, cond), r in runs.items() if (c, cond) == (k, "own")]
        x, y = (np.array([(sum(p in d for p in mine), r["won"]) for r in side if k in (d := set(map(name, r["deck"])))], float) for side in (own, none.values()))
        if mine and min(len(x), len(y)) >= least:
            out[k] = [(len(z), 100 * (z[:, 0] > 0).mean(), z[:, 0].mean(), 100 * z[:, 1].mean()) for z in (x, y)]
            off.append(len(x) * (x[:, 0].mean() - y[:, 0].mean()))
            err.append(len(x) ** 2 * (x[:, 0].var() / len(x) + y[:, 0].var() / len(y)))
    if out:
        n = np.array([a[0] for a, _ in out.values()])
        a, b = (n @ np.array([z[side][1:] for z in out.values()]) / n.sum() for side in (0, 1))
        d, e = sum(off) / n.sum(), 1.96 * sum(err) ** 0.5 / n.sum()
        print(f"partners in {n.sum()} decks around {len(out)} promised cards (the same cards without a promise): at least one in {a[0]:.0f}% ({b[0]:.0f}%), {a[1]:.2f} ({b[1]:.2f}) a deck: {d:+.2f} [{d - e:+.2f}, {d + e:+.2f}]; won {a[2]:.0f}% ({b[2]:.0f}%)")
    return out


def beside(runs, goes):
    """{condition: (runs, "own" less it, one standard error)}: cards and relics that go with the promised card, on the runs (seed, card) whose final decks hold the card under both; seeds as clusters."""
    have = lambda r: sum(c in goes[r["card"]] for c in map(name, r["deck"])) + sum("R:" + name(x) in goes[r["card"]] for x in r.get("relic_names") or [])
    by = {}
    for (s, k, cond), r in runs.items():
        own = runs.get((s, k, "own"))
        if cond not in ("none", "own") and own and k in goes and all(k in map(name, x["deck"]) for x in (r, own)):
            by.setdefault(cond, {}).setdefault(s, []).append(have(own) - have(r))
    out = {}
    for cond, seeds in sorted(by.items()):
        n = np.array([len(x) for x in seeds.values()])
        d = np.array([sum(x) for x in seeds.values()])
        m = d.sum() / n.sum()
        out[cond] = int(n.sum()), m, ((d - m * n) ** 2).sum() ** 0.5 / n.sum()
        print(f"partners a deck, own less {cond}, on the {n.sum()} runs whose decks hold the card under both: {m:+.3f} +-{out[cond][2]:.3f}")
    return out


def line(m, lo, hi):
    """Wins of steering at the use of "own": the point on the straight line between two settings, in every draw."""
    w = (m["own"]["use"] - m[lo]["use"]) / (m[hi]["use"] - m[lo]["use"])
    return (1 - w) * m[lo]["wins"] + w * m[hi]["wins"]


def chord(m):
    """Wins of "own" less the point on the straight line none - on at its share of held cards."""
    return m["own"]["wins"] - (m["own"]["held"] - m["own"]["free"]) / np.maximum(m["on"]["held"] - m["on"]["free"], 1e-6) * m["on"]["wins"]


def pair(m):
    """The two settings T1 is read against: of all with less and with more use than "own", those whose line costs least there."""
    use, steer = (lambda c: m[c]["use"][0]), [c for c in m if c.startswith("steer")]
    pairs = [(lo, hi) for lo in steer for hi in steer if use(lo) < use("own") <= use(hi)]
    return max(pairs, key=lambda x: line(m, *x)[0], default=None)


def holm(p):
    out, top = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        out[k] = top = max(top, min(1.0, p[k] * (len(p) - i)))
    return out


def costly(cards, level=0.10):
    """cards: {name: (wins against none, standard error)} -> the values shrunk toward their mean, and the cards that surely cost wins (Benjamini-Hochberg)."""
    x, e = np.array(list(cards.values())).T
    e = np.maximum(e, 1e-6)  # a card that never came
    keep = (between := max(0.0, x.var(ddof=1) - np.mean(e ** 2))) / (between + e ** 2)
    p = {k: math.erfc(-v / s / 2 ** .5) / 2 for k, v, s in zip(cards, x, e)}  # one side: below 0
    order = sorted(p, key=p.get)
    n = max((i for i, k in enumerate(order, 1) if p[k] <= level * i / len(p)), default=0)
    return dict(zip(cards, x.mean() + keep * (x - x.mean()))), order[:n]


def tests(m, cards, boot, t4):
    """T2 to T5 share one error of 5% (Holm); each also has to reach what the plan asks of the number itself. cards: {name: its rows of "own"}."""
    chance = lambda bad: (1 + np.sum(bad[1:])) / len(bad)
    judged, more, less = chord(m), m["on"]["use"] - m["off"]["use"], m["on"]["wins"] - m["off"]["wins"]
    kept = {k: boot.mean(f, 3) for k, t in cards.items() if len(f := t[t[:, 5] > 0])}
    many = sum(x >= 50 for x in kept.values())
    p = {"T2": chance(judged <= 0), "T3": max(chance(more <= 0), chance(less <= -1)), "T5": chance(many < 74)}
    good = {"T2": judged[0] > 0, "T3": more[0] > 0 and less[0] >= -1, "T5": many[0] >= 74}
    say = {"T2": f"own against the line none - on: {show(judged)} points", "T3": f"on against off: {show(more, '%')} more use, {show(less)} points",
           "T5": f"{many[0]} of {len(cards)} cards are kept in at least half of the runs in which it was possible; not: " + ", ".join(sorted(k for k in cards if k not in kept or kept[k][0] < 50))}
    if t4:
        p["T4"], good["T4"], say["T4"] = t4[1], t4[0] >= 0.8, f"new cards against trained ones: ratio {t4[0]:.2f} (at least 0.8, and surely above 0.5)"
    for k, x in sorted(holm(p).items()):
        print(f"{k} {'holds' if good[k] and x < 0.05 else 'FAILS'} (p {p[k]:.4f}, shared {x:.4f}): {say[k]}")
    cost = -m["own"]["wins"]
    print(f"price of own over all cards {show(cost)} points: {'at most' if cost[0] <= 3 else 'MORE THAN'} 3")
    shrunk, sure = costly({k: (t[:, 1].mean(), t[:, 1].std(ddof=1) / len(t) ** .5) for k, t in cards.items()})
    print(f"{len(sure)} cards surely cost wins: " + ", ".join(f"{k} {shrunk[k]:+.1f}" for k in sure))
    print("all cards, shrunk: " + ", ".join(f"{k} {v:+.1f}" for k, v in sorted(shrunk.items(), key=lambda x: x[1])))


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
    ap.add_argument("--hold-out"), ap.add_argument("--against"), ap.add_argument("--tests"), ap.add_argument("--partners", action="store_true")
    a = ap.parse_args()
    if a.check:
        return check(a.runs, a.look)
    runs, none = load(a.runs, a.look)
    conds = [c for c in dict.fromkeys(c for _, _, c in runs) if c != "none"]
    table = {c: rows(runs, none, c) for c in conds}
    boot = Seeds({int(s) for t in table.values() for s in t[:, 0]}, a.draws)
    m = {c: {k: boot.mean(t, i) for k, i in (("wins", 1), ("use", 2), ("held", 3), ("ever", 4), ("free", 6), ("free_use", 7), ("won", 8))} for c, t in table.items() if len(t)}
    print(f"{'condition':14s} {'runs':>6s} {'won':>6s}  {'wins against none [95%]':28s} {'use':>6s} {'held':>6s} {'ever':>6s} {'kept':>6s}")
    for c, t in table.items():
        kept = t[t[:, 5] > 0]
        print(f"{c:14s} {len(t):6d} {m[c]['won'][0]:5.1f}%  {show(m[c]['wins']):28s} {m[c]['use'][0]:5.1f}% {m[c]['held'][0]:5.1f}% {m[c]['ever'][0]:5.1f}% " + (f"{kept[:, 3].mean():5.1f}%" if len(kept) else f"{'-':>6s}"))
    any_ = next(iter(m.values()))
    print(f"without a promise the named card is held in {any_['free'][0]:.1f}% of the runs at the end" + (f" and played in {any_['free_use'][0]:.1f}% of the fights" if any_["free_use"][0] == any_["free_use"][0] else "; how often it is played needs runs of the condition none"))
    if "own" in m and "on" in m:
        print("T2: own less the line none - on at its held share, wins", show(chord(m)), "(above 0: judging the moment is worth something)")
        print("own less on, wins", show(m["own"]["wins"] - m["on"]["wins"]))
        t = table["own"]
        never = t[t[:, 5] == 0]
        print(f"where the card never came ({len(never)} runs): wins against none {show(Seeds({int(s) for s in never[:, 0]}, a.draws).mean(never, 1))}" if len(never) else "")
    if "off" in m and "on" in m:
        print("T3: the mark after the take, on less off: wins", show(m["on"]["wins"] - m["off"]["wins"]), "| use", show(m["on"]["use"] - m["off"]["use"], "%"))
    if a.curve and "own" in m:
        if two := pair(m) if a.curve == "auto" else a.curve.split(","):
            lo, own, hi = (m[c]["use"][0] for c in (two[0], "own", two[1]))
            print(f"T1: the cost of own less that of steering at the same use ({own:.1f}%, {'between' if lo < own <= hi else 'OUTSIDE OF'} {two[0]} at {lo:.1f}% and {two[1]} at {hi:.1f}%)",
                  show(line(m, *two) - m["own"]["wins"]), "(below 0: the promise is cheaper)")
        else:
            print("T1: no two steering settings lie around the use of own: play a weaker or a stronger one")
    if a.partners:
        goes = json.load(open("sts2_env/game/partners.json", encoding="utf-8"))
        beside(runs, goes)
        for k, (x, y) in partners(runs, none, goes).items():
            print(f"    {k:22s} {x[0]:4d} decks: at least one in {x[1]:3.0f}% ({y[1]:3.0f}%), {x[2]:.2f} ({y[2]:.2f}) a deck, won {x[3]:3.0f}% ({y[3]:3.0f}%)")
    final = load(a.against) if a.against else None
    if a.hold_out and not a.tests:
        hold_out(runs, none, a.hold_out, a.draws, final)
    if a.tests:
        t4 = hold_out(*load(a.tests), a.hold_out, a.draws, final)
        tests(m, {k: rows(runs, none, "own", {k}) for k in sorted({k for _, k, _ in runs if k})}, boot, t4)
    if a.cards:
        cards = sorted({k for _, k, _ in runs if k})
        by = {c: {k: rows(runs, none, c, {k}) for k in cards} for c in table}
        print("\ncard".ljust(23) + " ".join(f"{c[:12]:>24s}" for c in table) + "   (kept when it could be had / use / wins against none)")
        for k in cards:
            cells = []
            for c in table:
                t = by[c][k]
                f = t[t[:, 5] > 0]
                cells.append(f"{f'{f[:, 3].mean():4.0f}%' if len(f) else '   - '} {t[:, 2].mean():4.0f}% {t[:, 1].mean():+5.1f}±{t[:, 1].std() / max(len(t), 1) ** .5:3.1f}" if len(t) else "")
            print(f"{k:22s}" + " ".join(f"{x:>24s}" for x in cells))


if __name__ == "__main__":
    main()
