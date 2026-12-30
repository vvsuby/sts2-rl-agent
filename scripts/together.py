"""together.py SCORES.json OUT.json RUNS.json ...: does the agent put cards together that have synergy?

SCORES.json is the output of scripts/synergy.py for all cards (without --keys), each RUNS.json the output of scripts/eval_rules.py for one network (its million steps are read from the name, ..._640e6_...).
For a pair of cards: the decks that hold both, divided by the number expected if the two cards were taken independently of each other. Only runs that got past Act 2 count, for a deck
that died early holds few cards of any kind. 1 = no more often together than by chance."""
import json, re, sys
import numpy as np

SHOWN = {"Rupture + Crimson Mantle": ("CRIMSON_MANTLE", "RUPTURE"), "Feel No Pain + Stoke": ("FEEL_NO_PAIN", "STOKE"), "Hellraiser + Perfected Strike": ("HELLRAISER", "PERFECTED_STRIKE")}

def ratio(decks, pairs, at):
    X = np.zeros((len(decks), len(at)), np.float32)
    for i, d in enumerate(decks): X[i, [at[c] for c in d if c in at]] = 1
    N, n = X.T @ X, X.sum(0); return [round(float(sum(N[at[a], at[b]] for a, b in q) * len(decks) / sum(n[at[a]] * n[at[b]] for a, b in q)), 3) for q in pairs]

if __name__ == "__main__":
    fits, out, *files = sys.argv[1:]; score = {tuple(sorted((k, p))): x[0] for k, v in json.load(open(fits, encoding="utf-8"))["keys"].items() for p, x in v["partners"].items() if p[:2] != "R:"}
    groups = {k: [q] for k, q in SHOWN.items()} | {"score of 3 or more": [q for q in score if score[q] >= 3], "score of -2.5 or less": [q for q in score if score[q] <= -2.5], "score between -0.3 and 0.3": [q for q in score if -.3 <= score[q] < .3]}
    at = {c: i for i, c in enumerate(sorted({c for q in score for c in q}))}; looks = {}
    for f in files:
        decks = [{c.split(".")[-1].rstrip("+") for c in r["cards"]} for r in json.load(open(f, encoding="utf-8"))["results"] if r["floor"] >= 34]
        looks[int(re.search(r"_(\d+)e6_", f)[1])] = {"runs": len(decks), **dict(zip(groups, ratio(decks, groups.values(), at)))}
    json.dump({"pairs": {k: len(q) for k, q in groups.items()}, "looks": dict(sorted(looks.items()))}, open(out, "w", encoding="utf-8", newline="\n"), indent=1); print(len(looks), "networks", {k: len(q) for k, q in groups.items()})
