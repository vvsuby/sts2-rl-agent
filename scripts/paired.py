"""Two evaluation files on the same seeds, compared run by run.

    python scripts/paired.py results/eval/A.json results/eval/B.json

Prints B - A in mean floor with a bootstrap 95% interval, the share of runs past each act boss, and the
wins with an exact McNemar p-value (runs only one side won). Both files must hold "results" with seed,
floor and won (train_entity.py eval, eval_rules.py)."""
import json
import math
import random
import sys


def load(path: str) -> dict:
    return {r["seed"]: r for r in json.load(open(path, encoding="utf-8"))["results"]}


def main() -> None:
    a, b = load(sys.argv[1]), load(sys.argv[2])
    seeds = sorted(set(a) & set(b))
    n = len(seeds)
    d = [b[k]["floor"] - a[k]["floor"] for k in seeds]
    mean = sum(d) / n
    random.seed(0)
    boot = sorted(sum(random.choice(d) for _ in range(n)) / n for _ in range(10000))
    past = lambda r, floor: sum(r[k]["floor"] > floor for k in seeds) / n  # 17 / 34: the act 1 / act 2 boss is behind
    only_a = sum(a[k]["won"] and not b[k]["won"] for k in seeds)
    only_b = sum(b[k]["won"] and not a[k]["won"] for k in seeds)
    m = only_a + only_b
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(min(only_a, only_b) + 1)) / 2 ** m) if m else 1.0
    print(f"n={n} diff={mean:+.2f} CI95=[{boot[250]:+.2f},{boot[9750]:+.2f}] "
          f"act1boss_pass {past(a, 17):.2f}->{past(b, 17):.2f} act2boss_pass {past(a, 34):.2f}->{past(b, 34):.2f} "
          f"wins {sum(a[k]['won'] for k in seeds)}->{sum(b[k]['won'] for k in seeds)} (only A {only_a}, only B {only_b}, McNemar p={p:.3f})")


if __name__ == "__main__":
    main()
