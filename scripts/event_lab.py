"""What are the event options (or nodes of the map, or options of a rest site) worth that the network does not pick?

    python scripts/event_lab.py CKPT OUT.jsonl.gz [--seeds 0:2400] [--runs 12000] [--only REFLECTIONS,...] [--kinds event_choice | map_select,rest_site] [--engines 44 | --cpu]

1. Each seed once as the network plays it (greedy), every event page with two or more options written down. 2. Every other option of
these pages (--runs of them, the frequent pairs cut equally; the second half of them only where the passed-by option may be as good):
the same seed again, that one choice changed, all the rest played by the network. The difference in wins on the same seeds is what the option would bring where the network now passes it by. The second
table gives every option of an event one worth (regression over all changed choices of the event, drawn towards 0 as far as the data ask for;
the Ancients offer 3 of many relics) and says what going by these worths would gain (lesson), the table made on one half of the seeds, read on
the other. --write FILE: the table for the network (search_teach.py collect --events FILE, then fit).
--seeds LO:HI are the dev seeds 1,000,000 + i (or give seeds, comma separated). OUT is written as the parts end; what is in it is not played again.
--kinds map_select,rest_site: the same for the way on the map and the rest sites, by act and share of health (low < 40% < mid < 70% < high).
Found with it (12-28): Reflections' "Shatter" (the whole deck twice), taken in every run that met the event since the first checkpoints.
"""
import argparse
import bisect
import gzip
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path[:0] = [os.path.join(os.getcwd(), "scripts"), os.getcwd()]


def names(s: dict, cmds: list[dict], act: int) -> list[str]:
    """What each of the choices is called: "<event>....<option>", "MAP2-low.Elite", "REST3-high.SMITH"."""
    d, p, args = s.get("decision"), s.get("player") or {}, [c.get("args") or {} for c in cmds]
    if d == "event_choice":
        text = {o.get("index", i): o.get("text_key") or o.get("title") for i, o in enumerate(s.get("options") or [])}
        return [str(text.get(g.get("option_index"), c.get("action"))) for c, g in zip(cmds, args)]
    hp = (p.get("hp") or 0) / max(p.get("max_hp") or 1, 1)
    where = f"{act}-{'low' if hp < .4 else 'mid' if hp < .7 else 'high'}."
    if d == "map_select":
        kind = {(c.get("col"), c.get("row")): c.get("type") for c in s.get("choices") or []}
        return [f"MAP{where}{kind.get((g.get('col'), g.get('row')))}" for g in args]
    kind = {o.get("index"): o.get("option_id") for o in s.get("options") or []}
    return [f"REST{where}{kind.get(g.get('option_index'), c.get('action'))}" for c, g in zip(cmds, args)]


def run(jobs, asc, kinds, think):
    from sts2_env.game.env import STS2GameEnv
    env = STS2GameEnv(character_id="Ironclad", ascension_level=asc, max_acts=3, reuse_engine=True, flat_obs=False,
                      stall_turns=int(os.environ.get("STS2_STALL", 0)))
    job = next(jobs, None)
    while job is not None:
        following = next(jobs, None)
        seed, at, forced = job.split("|")
        env.reset(options={"run_seed": seed, "next_run_seed": following and following.split("|")[0]})
        pages = []
        while True:
            s, legal = env._state or {}, env._legal()
            e = env.entities()
            if len(e["cand_action"]) == 0:
                action = int(np.flatnonzero(env.action_masks())[0])
            else:
                scores, value = think(env, e)
                k = int(np.argmax(scores))
                if s.get("decision") in kinds and not env._in_combat and len(scores) > 1:
                    if at and len(pages) == int(at):
                        k = int(forced)
                    p = np.exp(scores - np.max(scores))
                    pages.append({"floor": env.total_floor, "options": names(s, [legal[int(a)] for a in e["cand_action"]], env._act), "took": k,
                                  "lp": [round(float(x), 2) for x in np.log(p / p.sum() + 1e-30)], "value": round(float(value), 3)})
                action = int(e["cand_action"][k])
            _, _, term, trunc, info = env.step(action)
            if term or trunc:
                break
        yield {"seed": seed, "at": at, "forced": forced, "won": int(info["player_won"]), "floor": int(info["floor"]), "err": info["engine_error"] or None, "pages": pages}
        job = following
    env.close()


def event_of(option: str) -> str:
    return option.split(".")[0]


def table(rows, few=20):
    base = {r["seed"]: r for r in rows if not r["at"]}
    cell = defaultdict(list)
    for r in rows:
        b = base.get(r["seed"])
        if r["at"] and b and not r["err"] and not b["err"]:
            page = b["pages"][int(r["at"])]
            cell[page["options"][page["took"]], page["options"][int(r["forced"])]].append((r["won"] - b["won"], b["won"], float(np.exp(page["lp"][int(r["forced"])])), r["floor"] - b["floor"]))
    met = defaultdict(int)
    for b in base.values():
        for page in b["pages"]:
            met[page["options"][page["took"]]] += 1
    out = []
    for (took, other), x in cell.items():
        d = np.array(x, float)
        out.append((met[took] / len(base) * d[:, 0].mean(), took, other, len(d), 100 * met[took] / len(base), 100 * d[:, 1].mean(), 100 * d[:, 0].mean(),
                    196 * d[:, 0].std() / len(d) ** .5, d[:, 3].mean(), 100 * d[:, 2].mean()))
    print(f"{len(base)} runs, won {100 * np.mean([b['won'] for b in base.values()]):.1f}%; {sum(map(len, cell.values()))} changed choices; engine errors {sum(bool(r['err']) for r in rows)}")
    print("won with the change less won as played, on the same seeds; 'all' = that difference times how often the page comes, in points of the win rate")
    for all_, took, other, n, freq, won, diff, ci, floors, p in sorted(out, reverse=True):
        if n >= few:
            print(f"  {event_of(took):28s} took {took.split('.')[-1][:26]:26s} instead {other.split('.')[-1][:26]:26s} n {n:4d} | met in {freq:5.1f}% | won {won:5.1f}% {diff:+6.1f} +-{ci:4.1f} | floors {floors:+5.1f} | all {100 * all_:+5.2f} | the network gives it {p:.2f}%")


RULE = (0.0075, 0.05)  # tau (a share of winning), eps of the lesson: an option some 3 points better than the network's favourite takes its place
NAMELESS = {"RELIC_TRADER"}  # events whose options are named by their place ("TOP"), not by what they give: nothing to learn from a name


def lesson(lp, gain, tau: float, eps: float) -> np.ndarray:
    """What the network is taught at an event page (search_teach.py --events; its argmax is the greedy choice afterwards): its own choice *lp*
    (log-probabilities), mixed with a little of every option, times exp(gain / tau)."""
    p = np.exp(np.asarray(lp, float) - np.max(lp))
    return np.log((1 - eps) * p / p.sum() + eps / len(p)) + np.asarray(gain) / tau


def gains(options, lp, table: dict) -> np.ndarray:
    """Shares of winning by *table*: each option's worth, the network's own favourite at this page *table["own"]* more."""
    g = np.array([table.get(o, 0.0) for o in options])
    g[int(np.argmax(lp))] += table.get("own", 0.0)
    return g


def fit(x, tau: float, noise: float, own: float = 0.0):
    """x: [(took, other, difference)] of one event -> (worth of each option: posterior mean under N(0, tau^2), its standard error around the
    event's middle, log evidence of tau, two sums for *own*). Only differences between options are measured. *own*: what the network's choice
    is worth beyond the worth of the option, because it knows the page: other choices are expected to be worse by it."""
    names = sorted({n for t, o, _ in x for n in (t, o)})
    at, A, y = {n: i for i, n in enumerate(names)}, np.zeros((len(x), len(names))), np.array([d for *_, d in x], float) + own
    for i, (t, o, _) in enumerate(x):
        A[i, at[t]], A[i, at[o]] = -1.0, 1.0
    G, lam, one = A.T @ A, noise / tau ** 2, np.eye(len(names))
    inv, mid = np.linalg.inv(G + lam * one), one - 1 / len(names)
    v = inv @ A.T @ y
    return (dict(zip(names, v)), dict(zip(names, np.sqrt(noise * np.diag(mid @ inv @ mid)))),
            -0.5 * (np.linalg.slogdet(one + G / lam)[1] + (y @ y - y @ A @ v) / noise),
            np.array([(y - A @ v).sum(), len(y) - (one1 := A.T @ np.ones(len(y))) @ inv @ one1]))


def study(rows):
    """What the runs say: base (seed -> the run as played), played ((seed, page, option) -> won there, less what was to be expected of this page
    with the network's own choice), noise (its variance), learn(use) -> (choices tried by event, tau, the table) from the seeds *use* takes.
    Expected: the critic's value there, turned into a chance to win by all the pages as played, corrected by how the runs that took the same
    option ended. Half the variance of the same seed's one result, which hardly repeats after another choice (correlation 0.15)."""
    base = {r["seed"]: r for r in rows if not r["at"] and not r["err"]}
    at = [(s, i, p) for s, b in base.items() for i, p in enumerate(b["pages"])]
    v, f = np.array([p["value"] for *_, p in at], float), np.array([p["floor"] for *_, p in at], float) / 50
    X = np.stack([np.ones_like(v), v, v * v, f, f * f, v * f], 1)
    won = np.array([base[s]["won"] for s, *_ in at], float)
    fair = X @ np.linalg.lstsq(X, won, rcond=None)[0]
    off = defaultdict(list)
    for (_, _, p), d in zip(at, won - fair):
        off[p["options"][p["took"]]].append(d)
    fair = {(s, i): e + sum(off[o := p["options"][p["took"]]]) / (len(off[o]) + 5) for (s, i, p), e in zip(at, fair)}
    played = {(r["seed"], int(r["at"]), int(r["forced"])): r["won"] - fair[r["seed"], int(r["at"])] for r in rows if r["at"] and r["seed"] in base and not r["err"]}
    noise = float(np.mean(np.square(list(played.values())))) if played else 1.0

    def learn(use):  # how far apart options are (tau) comes from the data, too: one number for all events
        tried = defaultdict(list)
        for (seed, at, k), d in played.items():
            page = base[seed]["pages"][at]
            if use(int(seed)) and page["options"][page["took"]] != page["options"][k] and event_of(page["options"][k]) not in NAMELESS:
                tried[event_of(page["options"][k])].append((page["options"][page["took"]], page["options"][k], d))
        def best_own(t):  # generalized least squares over all events
            a, b = sum(fit(x, t, noise)[3] for x in tried.values()) if tried else (0.0, 1.0)
            return max(-a / b, 0.0)
        tau = max((.01, .02, .03, .04, .06, .08, .12, .16, .25), key=lambda t: sum(fit(x, t, noise, best_own(t))[2] for x in tried.values()))
        own = best_own(tau)
        return tried, tau, {"own": own, **{o: v for x in tried.values() for o, v in fit(x, tau, noise, own)[0].items()}}
    return base, played, noise, learn


def worths(rows, dst=None):
    """The second table, and what going by it would gain. dst: writes it for the network (search_teach.py --events)."""
    base, played, noise, learn = study(rows)
    seen, pages = defaultdict(lambda: [0, 0]), sum(len(b["pages"]) for b in base.values())
    for b in base.values():
        for page in b["pages"]:
            for k, o in enumerate(page["options"]):
                seen[o][0] += 1
                seen[o][1] += k == page["took"]
    tried, tau, table = learn(lambda seed: True)
    print(f"worth of each option in points of winning (0 = the middle of its event; prior +-{100 * tau:.0f}), how often the network takes it when offered; "
          f"its choice is worth {100 * table['own']:.1f} more than the option's name says")
    for ev, x in sorted(tried.items(), key=lambda t: -len(t[1])):
        if len(x) >= 40:
            v, se, *_ = fit(x, tau, noise, table["own"])
            print(f"  {ev} ({len(x)}): " + ", ".join(f"{o.split('.')[-1]} {100 * v[o]:+.0f}+-{196 * se[o]:.0f} (taken {100 * seen[o][1] / max(seen[o][0], 1):.0f}% of {seen[o][0]})" for o in sorted(v, key=lambda o: -v[o])))
    gain = var = moved = blind = 0.0
    for half in (0, 1):  # the table of one half of the seeds, read on the other
        v, cell, n = learn(lambda seed: seed % 2 == half)[2], defaultdict(list), sum(int(s) % 2 != half for s in base)
        for seed, b in base.items():
            for at, page in enumerate(b["pages"]) if int(seed) % 2 != half else ():
                k = int(np.argmax(lesson(page["lp"], gains(page["options"], page["lp"], v), *RULE)))
                if page["options"][k] != page["options"][page["took"]]:
                    cell[page["options"][page["took"]], page["options"][k]].append(played.get((seed, at, k)))
        for d in cell.values():
            got = [q for q in d if q is not None]
            moved, blind = moved + len(d) / n / 2, blind + (0 if got else len(d) / n / 2)
            if got:
                gain, var = gain + len(d) / n / 2 * np.mean(got), var + (len(d) / n / 2) ** 2 * noise / len(got)
    print(f"going by the table (made on one half of the seeds, read on the other; a hint, the proof is a run of the taught network on other seeds): {100 * gain:+.1f} +-{196 * var ** .5:.1f} points of the win rate; {moved:.2f} changed choices a run of {pages / max(len(base), 1):.1f} pages ({blind:.2f} of them never played)")
    if dst:
        with open(dst, "w", encoding="utf-8", newline="\n") as f:
            json.dump({o: round(table[o], 4) for o in sorted(table)}, f, indent=0)
        print(f"{len(table)} options written to {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"), ap.add_argument("out")
    ap.add_argument("--seeds", default="0:2400"), ap.add_argument("--runs", type=int, default=12000), ap.add_argument("--only", default=""), ap.add_argument("--kinds", default="event_choice")
    ap.add_argument("--engines", type=int, default=44), ap.add_argument("--cpu", action="store_true"), ap.add_argument("--table", action="store_true"), ap.add_argument("--write", default="")
    a = ap.parse_args()
    kinds = set(a.kinds.split(","))
    import eval_rules as er
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    er.at_home(os.getcwd())
    read = lambda: list(map(json.loads, gzip.open(a.out, "rt", encoding="utf-8"))) if os.path.exists(a.out) else []

    def play(jobs):
        done = {f"{r['seed']}|{r['at']}|{r['forced']}" for r in read()}
        jobs = [j for j in jobs if j not in done]
        for part in (jobs[i:i + 5000] for i in range(0, len(jobs), 5000)):  # written part by part: a stop costs one part, the same command goes on
            t = time.time()
            res = list(run(iter(part), 10, kinds, er.own_model(a.ckpt))) if a.cpu else er.on_gpu(a.ckpt, part, 10, kinds, a.engines, run)
            with gzip.open(a.out, "at", encoding="utf-8") as f:
                f.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in res)
            print(f"{len(res)} runs in {time.time() - t:.0f} s", flush=True)
    if not a.table:
        seeds = [str(1_000_000 + i) for i in range(*map(int, a.seeds.split(":")))] if ":" in a.seeds else a.seeds.split(",")
        play([f"{s}||" for s in seeds])
        cells, only = defaultdict(list), set(filter(None, a.only.split(",")))
        for r in read():
            if not r["at"] and r["seed"] in set(seeds):
                for at, page in enumerate(r["pages"]):
                    for k, o in enumerate(page["options"]):
                        if k != page["took"] and (not only or event_of(o) in only or event_of(page["options"][page["took"]]) in only):
                            cells[page["options"][page["took"]], o].append(f"{r['seed']}|{at}|{k}")
        rng = np.random.default_rng(0)
        cells = {c: [cells[c][i] for i in rng.permutation(len(cells[c]))] for c in sorted(cells)}

        def spread(cells, runs):  # so many new runs over the pairs, the frequent ones cut equally
            done = {f"{r['seed']}|{r['at']}|{r['forced']}" for r in read()}
            new = lambda cap: [j for c in cells.values() for j in c[:cap] if j not in done]
            cap = max(bisect.bisect_right(range(1, 1 + max(map(len, cells.values()), default=0)), runs, key=lambda c: len(new(c))), 1)
            print(f"{sum(map(len, cells.values()))} choices could be changed, {len(cells)} pairs of options, at most {cap} of each", flush=True)
            play([str(j) for j in rng.permutation(new(cap))])
        spread(cells, a.runs // 2)
        # the second half where it can still matter: the passed-by option may be as good as the taken one or better
        base, played, noise, learn = study(read())
        tried, tau, worth = learn(lambda seed: True)
        se = {o: e for x in tried.values() for o, e in fit(x, tau, noise)[1].items()}
        spread({(t, o): c for (t, o), c in cells.items() if worth.get(o, 0) - worth.get(t, 0) + (se.get(o, tau) ** 2 + se.get(t, tau) ** 2) ** .5 > 0}, a.runs - a.runs // 2)
    table(read(), 1 if a.cpu else 20)
    worths(read(), a.write)


if __name__ == "__main__":
    main()
