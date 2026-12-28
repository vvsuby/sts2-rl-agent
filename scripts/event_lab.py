"""What are the event options (or nodes of the map, or options of a rest site) worth that the network does not pick?

    python scripts/event_lab.py CKPT OUT.jsonl.gz [--seeds 0:2400] [--runs 12000] [--only REFLECTIONS,...] [--kinds event_choice | map_select,rest_site] [--engines 44 | --cpu]

1. Each seed once as the network plays it (greedy), every event page with two or more options written down. 2. Every other option of
these pages (--runs of them, the frequent pairs cut equally): the same seed again, that one choice changed, all the rest played by
the network. The difference in wins on the same seeds is what the option would bring where the network now passes it by. The second
table gives every option of an event one worth (ridge regression over all changed choices of the event; the Ancients offer 3 of many
relics) and says what a player going by these worths would gain, fitted on one half of the seeds and read on the other.
--seeds LO:HI are the dev seeds 1,000,000 + i (or give seeds, comma separated). OUT is written as the parts end; what is in it is not played again.
--kinds map_select,rest_site: the same for the way on the map and the rest sites, by act and share of health (low < 40% < mid < 70% < high).
Found with it (12-28): Reflections' "Shatter" (the whole deck twice), taken in every run that met the event since the first checkpoints.
"""
import argparse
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
                                  "p": [round(float(x), 5) for x in p / p.sum()], "value": round(float(value), 3)})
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
            cell[page["options"][page["took"]], page["options"][int(r["forced"])]].append((r["won"] - b["won"], b["won"], page["p"][int(r["forced"])], r["floor"] - b["floor"]))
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


def worths(rows, shrink=8.0):
    base = {r["seed"]: r for r in rows if not r["at"] and not r["err"]}
    tried, seen = defaultdict(list), defaultdict(lambda: [0, 0])
    for b in base.values():
        for page in b["pages"]:
            for k, o in enumerate(page["options"]):
                seen[o][0] += 1
                seen[o][1] += k == page["took"]
    for r in rows:
        if r["at"] and r["seed"] in base and not r["err"]:
            page = base[r["seed"]]["pages"][int(r["at"])]
            took, other = page["options"][page["took"]], page["options"][int(r["forced"])]
            if took != other:
                tried[event_of(took)].append((int(r["seed"]), took, other, r["won"] - base[r["seed"]]["won"]))

    def fit(x):
        names = sorted({n for _, t, o, _ in x for n in (t, o)})
        at, A, y = {n: i for i, n in enumerate(names)}, np.zeros((len(x), len(names))), np.array([d for *_, d in x], float)
        for i, (_, t, o, _) in enumerate(x):
            A[i, at[t]], A[i, at[o]] = -1.0, 1.0
        inv = np.linalg.inv(A.T @ A + shrink * np.eye(len(names)))
        mid = np.eye(len(names)) - 1 / len(names)  # only differences are known: worths and errors around the event's middle
        return dict(zip(names, mid @ inv @ A.T @ y)), dict(zip(names, np.sqrt(np.diag(mid @ inv @ mid) * max(y.var(), 1e-9))))
    print("worth of each option in points of winning (0 = the middle of its event), how often the network takes it when offered")
    for ev, x in sorted(tried.items(), key=lambda t: -len(t[1])):
        if len(x) >= 40:
            v, se = fit(x)
            print(f"  {ev} ({len(x)}): " + ", ".join(f"{o.split('.')[-1]} {100 * v[o]:+.0f}+-{196 * se[o]:.0f} (taken {100 * seen[o][1] / max(seen[o][0], 1):.0f}% of {seen[o][0]})" for o in sorted(v, key=lambda o: -v[o])))
    gain, pages = [], sum(len(b["pages"]) for b in base.values())
    for half in (0, 1):  # going by the worths of one half of the seeds, read on the other
        v = {ev: fit([q for q in x if q[0] % 2 == half])[0] for ev, x in tried.items() if any(q[0] % 2 == half for q in x)}
        for ev, x in tried.items():
            switch = defaultdict(list)
            for seed, t, o, d in x:
                if seed % 2 != half and v.get(ev, {}).get(o, 0) - v.get(ev, {}).get(t, 0) > 0.03:
                    switch[t, o].append(d)
            for (t, o), d in switch.items():
                times = sum(page["options"][page["took"]] == t and o in page["options"] and max(page["options"], key=lambda n: v[ev].get(n, 0)) == o
                            for b in base.values() if int(b["seed"]) % 2 != half for page in b["pages"])
                gain.append((times / max(sum(int(s) % 2 != half for s in base), 1), np.mean(d), np.var(d) / len(d) if len(d) > 1 else 0.5))
    if gain:
        g = np.array(gain)
        print(f"going by the worths (better by 3 points or more on the other half of the seeds): {50 * (g[:, 0] * g[:, 1]).sum():+.1f} +-{98 * (g[:, 0] ** 2 * g[:, 2]).sum() ** .5:.1f} points of the win rate, {g[:, 0].sum() / 2:.2f} changed choices a run of {pages / max(len(base), 1):.1f} pages")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"), ap.add_argument("out")
    ap.add_argument("--seeds", default="0:2400"), ap.add_argument("--runs", type=int, default=12000), ap.add_argument("--only", default=""), ap.add_argument("--kinds", default="event_choice")
    ap.add_argument("--engines", type=int, default=44), ap.add_argument("--cpu", action="store_true"), ap.add_argument("--table", action="store_true")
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
        rng, n = np.random.default_rng(0), [len(c) for c in cells.values()]
        cap = next((c for c in range(max(n, default=1), 0, -1) if sum(min(x, c) for x in n) <= a.runs), 1)
        print(f"{sum(n)} choices could be changed, {len(n)} pairs of options, at most {cap} of each", flush=True)
        play([str(j) for j in rng.permutation([cells[c][i] for c in sorted(cells) for i in rng.permutation(len(cells[c]))[:cap]])])
    table(read(), 1 if a.cpu else 20)
    worths(read())


if __name__ == "__main__":
    main()
