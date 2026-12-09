"""Tables, paired tests and learning curves from train_entity.py outputs.

    table    one row per eval JSON: win rate (Wilson 95%), mean floor (bootstrap 95%)
             python scripts/paper_stats.py table results/eval/*.json --tex paper/tables/main.tex
    compare  B against A on the seeds both played: wins (exact McNemar), floors (paired bootstrap)
             python scripts/paper_stats.py compare results/eval/bc.json results/eval/ppo.json
    curves   floor / win vs decisions from log.jsonl, one line per run folder
             python scripts/paper_stats.py curves runs/teacher runs/teacher_grpo --out paper/figures/curves.pdf
    selftest check the statistics against known values

Report numbers from the "test" seed pool only; choose checkpoints and settings on "dev".
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p: b = only A won, c = only B won."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def bootstrap_mean(x, reps: int = 10000, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    m = np.random.default_rng(seed).choice(x, size=(reps, len(x))).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _name(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def table(a) -> None:
    rows = []
    for p in a.files:
        r = _load(p)
        res = r["results"]
        n, k = len(res), sum(x["won"] for x in res)
        fl = [x["floor"] for x in res]
        rows.append((_name(p), r.get("pool"), n, k / n, wilson(k, n), float(np.mean(fl)), bootstrap_mean(fl),
                     r.get("ckpt_meta", {}).get("steps")))
    print("| run | pool | n | win % [95% CI] | mean floor [95% CI] | train decisions |\n|---|---|---|---|---|---|")
    for name, pool, n, w, (lo, hi), f, (flo, fhi), steps in rows:
        print(f"| {name} | {pool} | {n} | {100*w:.1f} [{100*lo:.1f}, {100*hi:.1f}] | {f:.2f} [{flo:.2f}, {fhi:.2f}] | "
              f"{steps if steps is not None else '-'} |")
    if a.tex:
        os.makedirs(os.path.dirname(a.tex) or ".", exist_ok=True)
        with open(a.tex, "w", encoding="utf-8") as f:
            f.write("\\begin{tabular}{lrrr}\n\\toprule\nRun & $n$ & Win \\% [95\\% CI] & Mean floor [95\\% CI] \\\\\n\\midrule\n")
            for name, pool, n, w, (lo, hi), fl, (flo, fhi), _ in rows:
                f.write(f"{name.replace('_', chr(92) + '_')} & {n} & {100*w:.1f} [{100*lo:.1f}, {100*hi:.1f}] & "
                        f"{fl:.2f} [{flo:.2f}, {fhi:.2f}] \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n")
        print(f"-> {a.tex}")


def compare(a) -> None:
    A, B = _load(a.a), _load(a.b)
    ra = {x["seed"]: x for x in A["results"]}
    rb = {x["seed"]: x for x in B["results"]}
    common = sorted(set(ra) & set(rb), key=int)
    if A.get("pool") != B.get("pool"):
        print(f"warning: pools differ ({A.get('pool')} vs {B.get('pool')})")
    only_a = sum(ra[s]["won"] and not rb[s]["won"] for s in common)
    only_b = sum(rb[s]["won"] and not ra[s]["won"] for s in common)
    d = [rb[s]["floor"] - ra[s]["floor"] for s in common]
    lo, hi = bootstrap_mean(d)
    print(f"{len(common)} common seeds, A = {_name(a.a)}, B = {_name(a.b)}")
    print(f"wins: A {sum(ra[s]['won'] for s in common)}, B {sum(rb[s]['won'] for s in common)}; "
          f"only A {only_a}, only B {only_b}; exact McNemar p = {mcnemar_exact(only_a, only_b):.3g}")
    print(f"floor B - A: mean {np.mean(d):+.2f} [95% CI {lo:+.2f}, {hi:+.2f}]; "
          f"B higher on {sum(x > 0 for x in d)}, lower on {sum(x < 0 for x in d)}, tied {sum(x == 0 for x in d)}")


def curves(a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(8, 3), constrained_layout=True)
    for run in a.runs:
        with open(os.path.join(run, "log.jsonl"), encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        x = [r["steps"] / 1e6 for r in rows]
        for i, key in enumerate(("floor", "win")):
            y = np.array([r.get(key) if r.get(key) is not None else np.nan for r in rows], dtype=float)
            if a.smooth > 1 and len(y) >= a.smooth:
                y = np.convolve(np.nan_to_num(y), np.ones(a.smooth) / a.smooth, mode="same")
            ax[i].plot(x, y, label=os.path.basename(os.path.normpath(run)), lw=1.2)
    for i, (key, label) in enumerate((("floor", "mean floor (last 200 runs)"), ("win", "win rate (last 200 runs)"))):
        ax[i].set_xlabel("training decisions (millions)")
        ax[i].set_ylabel(label)
        ax[i].grid(alpha=0.3)
    ax[0].legend(frameon=False, fontsize=8)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out)
    print(f"-> {a.out}")


def selftest(_a=None) -> None:
    lo, hi = wilson(10, 100)  # textbook value: 0.0552 .. 0.1744
    assert abs(lo - 0.0552) < 1e-3 and abs(hi - 0.1744) < 1e-3, (lo, hi)
    assert wilson(0, 20)[0] == 0.0 and abs(wilson(0, 20)[1] - 0.1611) < 1e-3
    assert mcnemar_exact(0, 0) == 1.0
    assert abs(mcnemar_exact(1, 9) - 0.02148) < 1e-4  # 2 * P(X <= 1), X ~ Bin(10, 0.5)
    assert abs(mcnemar_exact(5, 5) - 1.0) < 1e-12
    lo, hi = bootstrap_mean([1.0] * 50)
    assert lo == hi == 1.0
    print("selftest ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("table")
    p.add_argument("files", nargs="+")
    p.add_argument("--tex", help="also write a LaTeX tabular here")
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p = sub.add_parser("curves")
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default="paper/figures/curves.pdf")
    p.add_argument("--smooth", type=int, default=1, help="moving average over N updates")
    sub.add_parser("selftest")
    a = ap.parse_args()
    {"table": table, "compare": compare, "curves": curves, "selftest": selftest}[a.mode](a)


if __name__ == "__main__":
    main()
