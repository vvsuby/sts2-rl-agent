"""Training-run statistics of one or more runs from their deck logs (train_entity --log-decks): fresh runs per
ascension (wins, past the act 1 / act 2 boss) and boss restarts per group (passed), over the later half of
each worker's file. Next to a dev evaluation this has many more runs, though played by the sampling policy.

    python scripts/fork_stats.py runs/p2_control runs/p2_rew0"""
import glob
import json
import math
import os
import sys
from collections import defaultdict


def rows(run: str, half: bool = True) -> list[dict]:
    out = []
    for f in glob.glob(os.path.join(run, "decks", "*.jsonl")):
        lines = open(f, encoding="utf-8").read().splitlines()
        for ln in lines[len(lines) // 2 if half else 0:]:
            try:
                out.append(json.loads(ln))
            except ValueError:  # a line being written
                pass
    return out


def main() -> None:
    for run in sys.argv[1:]:
        rs = rows(run)
        fresh, rest = defaultdict(list), defaultdict(list)
        com = [r for r in rs if r.get("commit")]  # committed runs (train_entity --commit-frac): their own line part
        for r in rs:
            if not r.get("commit"):
                (rest[r.get("start_group")] if r.get("start_floor") else fresh[r.get("ascension")]).append(r)
        parts = []
        for asc in (8, 9, 10):
            f = fresh.get(asc, [])
            if f:
                w = sum(bool(r["won"]) for r in f) / len(f)
                parts.append(f"A{asc} n={len(f)} win {100 * w:.2f}%±{100 * math.sqrt(w * (1 - w) / len(f)):.2f} "
                             f"act1 {sum((r['floor'] or 0) > 17 or r['won'] for r in f) / len(f):.3f} "
                             f"act2 {sum((r['floor'] or 0) > 34 or r['won'] for r in f) / len(f):.3f}")
        groups = []
        for g in sorted(rest, key=lambda x: (x is None, x)):
            r = rest[g]
            # passed = got past the floor it started at by more than the boss room (as train_entity restart_pass)
            groups.append(f"g{g} n={len(r)} pass {sum(bool(x['won']) or (x['floor'] or 0) > (x['start_floor'] or 0) + 1 for x in r) / len(r):.3f}")
        if com:  # all ascensions together; played = (fight, card) pairs that played the card; took = taken when offered
            take = [r for r in com if not r.get("commit_start")]
            parts.append(f"committed n={len(com)} win {100 * sum(bool(r['won']) for r in com) / len(com):.2f}% "
                         f"floor {sum(r['floor'] or 0 for r in com) / len(com):.2f} "
                         f"played {sum(r['commit_paid'] for r in com) / max(1, sum(r['commit_fights'] * len(r['commit']) for r in com)):.3f} "
                         f"took {sum(r['commit_held'] for r in take) / max(1, sum(len(r['commit']) for r in take)):.3f}")
        print(f"{os.path.basename(run)} (later half, {len(rs)} runs): " + " | ".join(parts) + " || restarts " + " ".join(groups))


if __name__ == "__main__":
    main()
