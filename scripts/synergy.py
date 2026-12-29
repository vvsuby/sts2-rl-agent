"""synergy.py RUN_DIR[#FIRST[-LAST]] ... [--keys A,B] [--out FILE.json]: which cards and relics go with a key card, from the practice logs (RUN_DIR/decks/w*.jsonl).

The score of a pair (key card K, partner P), in points of win rate:
    fit(K, P) = (win rate of K decks with P - without P) - (the same difference among all decks without K)
so a card that is good everywhere gets nothing for that: only what it adds in this deck and not in others counts.
  - only runs that got to the last two bosses (floor 48 on): every deck had the same time to collect things, and a deck that died early is not "bad" for having few cards
  - wins are compared with runs of the same time, the same way of practice, about as many cards and about as many relics
  - a pair that is seen seldom or could be chance is pulled to 0, a clear one stays (adaptive shrinkage over all pairs)
Beside it, how many cards of the kind the deck lives on (DECKS) the winning decks held.
It is what stood together in winning decks, not an experiment: the agent chose the cards itself."""
import argparse, glob, json, os, re
from concurrent.futures import ProcessPoolExecutor
import numpy as np

LAST = 48  # the first of the two last bosses at Ascension 10
BLOCK = "ARMAMENTS BLOOD_WALL COLOSSUS DEMONIC_SHIELD EQUILIBRIUM EVIL_EYE EXPECT_A_FIGHT FINESSE FISTICUFFS FLAME_BARRIER IMPERVIOUS IRON_WAVE PANIC_BUTTON RELAX SECOND_WIND SHRUG_IT_OFF TAUNT TRUE_GRIT ULTIMATE_DEFEND"
DECKS = {  # key card: the kind of card the deck lives on; the starting deck's own cards are not counted
    "DOMINATE": "BREAK MOLTEN_FIST SHOCKWAVE TAUNT THUNDERCLAP TREMBLE UPPERCUT",  # apply Vulnerable
    "BARRICADE": BLOCK, "DEMON_FORM": BLOCK,
    "FEEL_NO_PAIN": "BRAND BURNING_PACT CINDER FIEND_FIRE HAVOC PURITY SECOND_WIND STOKE THRASH TRUE_GRIT",  # exhaust other cards
    "RUPTURE": "BLOODLETTING BLOOD_WALL BRAND BREAKTHROUGH CRIMSON_MANTLE DEMONIC_SHIELD HEMOKINESIS INFERNO OFFERING",  # cost HP
    "PERFECTED_STRIKE": "ASHEN_STRIKE PERFECTED_STRIKE POMMEL_STRIKE SEEKER_STRIKE SETUP_STRIKE TWIN_STRIKE ULTIMATE_STRIKE"}
KINDS = [set(s.split()) for s in DECKS.values()]

def read(job):
    source, files = job; ids, head, items, count = {}, [], [], []
    for f in files:
        update = int(os.path.basename(f)[1:-6]) // 1_000_000
        for line in open(f, encoding="utf-8"):
            try: d = json.loads(line)
            except ValueError: continue  # the line being written
            if d.get("ascension") != 10 or (d.get("start_floor") or 0) > 1 or d["floor"] < LAST: continue
            deck = [c.split(".")[-1].rstrip("+") for c in d["deck"]]; names = set(deck) | {"R:" + r.split(".")[-1] for r in d["relics"]}
            head.append([source, update, bool(d["won"]), len(deck), len(d["relics"])] + [sum(c in s for c in deck) for s in KINDS]); count.append(len(names)); items += [ids.setdefault(n, len(ids)) for n in names]
    return np.array(head, np.int32).reshape(-1, 5 + len(KINDS)), np.array(items, np.int32), np.array(count, np.int32), list(ids)

def load(dirs, workers=3):
    jobs = []
    for s, d in enumerate(dirs):
        d, _, span = d.partition("#"); first, _, last = span.partition("-"); f = sorted(p for p in glob.glob(d + "/decks/w*.jsonl") if int(first or 0) <= int(os.path.basename(p)[1:-6]) // 1_000_000 <= int(last or 10 ** 9)); jobs += [(s, f[i:i + 60]) for i in range(0, len(f), 60)]
    ids, H, I, C = {}, [], [], []
    with ProcessPoolExecutor(workers) as pool:
        for h, i, c, names in pool.map(read, jobs): H.append(h); I.append(np.array([ids.setdefault(n, len(ids)) for n in names], np.int32)[i]); C.append(c)
    return np.concatenate(H), np.concatenate(I), np.concatenate(C), list(ids)

def residual(head):
    """won, less the win rate of the runs like it"""
    s, u, won, cards, relics = head.T[:5]; group = ((s * 10000 + u // 250) * 100 + np.clip(cards // 4, 4, 11)) * 100 + np.clip(relics // 4, 1, 8)
    _, g = np.unique(group, return_inverse=True); return won - (np.bincount(g, won) / np.bincount(g))[g]

def pairs(res, items, count, n_items, pick=None, step=20000):
    """runs and summed residuals of every pair (diagonal: single items)"""
    N = np.zeros((n_items, n_items)); W = np.zeros_like(N); end = np.cumsum(count)
    for a in range(0, len(count), step):
        b = min(a + step, len(count)); M = np.zeros((b - a, n_items), np.float32); lo = end[a] - count[a]
        M[np.repeat(np.arange(b - a), count[a:b]), items[lo:end[b - 1]]] = 1; r = res[a:b].astype(np.float32); ok = np.ones(b - a, bool) if pick is None else pick[a:b]
        M = M[ok]; r = r[ok]; N += M.T @ M; W += M.T @ (M * r[:, None])
    k = np.ones(len(res), bool) if pick is None else pick; return N, W, int(k.sum()), float(res[k].sum()), float(res[k].var())

def fits(N, W, n, w, v):
    """for all pairs [K, P]: lift among K decks, lift among the others, the raw score and its standard error (points)"""
    nk, wk = np.diag(N)[:, None], np.diag(W)[:, None]; np_, wp = nk.T, wk.T
    with np.errstate(all="ignore"):
        cells = [(W, N), (wk - W, nk - N), (wp - W, np_ - N), (w - wk - wp + W, n - nk - np_ + N)]  # both, K alone, P alone, neither
        m = [100 * a / b for a, b in cells]; se = 100 * np.sqrt(v * sum(1 / b for _, b in cells)); few = np.minimum.reduce([b for _, b in cells])
    return m[0] - m[1], m[2] - m[3], (m[0] - m[1]) - (m[2] - m[3]), se, few, m[0], m[1]

def shrink(raw, se, use, grid=(0, .25, .5, 1, 2, 4, 8, 16), steps=200):
    """posterior mean of the true scores under a mixture of normals around 0 whose weights are learned from all pairs (adaptive shrinkage): most pairs are nothing special and go to 0, clear ones stay"""
    x, v, g = raw[use], se[use] ** 2, np.array(grid, float) ** 2; w = np.full(len(g), 1 / len(g)); V = v[:, None] + g; L = np.exp(-x[:, None] ** 2 / 2 / V) / np.sqrt(V)
    for _ in range(steps): R = L * w; R /= R.sum(1, keepdims=True); w = R.mean(0)
    out = np.zeros_like(raw); out[use] = (R * (g / V)).sum(1) * x; return out, dict(zip(grid, w.round(3).tolist()))

def plain():
    """cards nobody picks for a deck: curses, status and quest cards, the starting deck"""
    ref = open(os.path.join(os.path.dirname(__file__), "..", "docs", "CARDS_REFERENCE.md"), encoding="utf-8").read()
    return {i.removesuffix("_CARD") for i, t in re.findall(r"\*\*ID:\*\* (\w+)[\s\S]*?\*\*Type:\*\* (\w+)", ref) if t in ("Curse", "Status", "Quest")} | {"STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "BASH", "ASCENDERS_BANE", "R:BURNING_BLOOD"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", help="RUN_DIR, RUN_DIR#FIRST or RUN_DIR#FIRST-LAST (updates)"); ap.add_argument("--out"); ap.add_argument("--keys", default=""); ap.add_argument("--top", type=int, default=8); ap.add_argument("--least", type=int, default=400, help="runs in the smallest of the four groups")
    a = ap.parse_args(); head, items, count, names = load(a.dirs); res = residual(head); n = len(names); base = 100 * head[:, 2].mean()
    card = np.array([not x.startswith("R:") for x in names]); skip = plain(); real = np.array([x not in skip for x in names]); half = (head[:, 1] + head[:, 0]) % 2 == 0
    N, *rest = pairs(res, items, count, n); own = np.diag(N); lift, other, raw, se, few, with_, without = fits(N, *rest); score = np.zeros_like(raw); use = (few >= a.least) & ~np.eye(n, dtype=bool); T = {}
    for kind in (card, ~card):
        q = use & card[:, None] & kind[None]; s, t = shrink(np.where(q, raw, 0), np.where(q, se, 1), q); score[q] = s[q]; T["cards" if kind is card else "relics"] = t
    h = [fits(*pairs(res, items, count, n, p)) for p in (half, ~half)]; q = use & card[:, None]; print(f"{len(head)} runs at the last bosses, {base:.1f}% won; share of pairs by the size of their true score {T}; the two halves of the runs agree: r = {np.corrcoef(h[0][2][q], h[1][2][q])[0, 1]:.2f} over {q.sum()} pairs")
    run = np.repeat(np.arange(len(count)), count); out = {"from": a.dirs, "runs": len(head), "won": round(base, 2), "sizes": T, "partner": ["score", "raw", "error", "won without", "won with", "adds elsewhere", "runs in the smallest group", "share of the key card's decks", "share of the others", "runs with both"], "keys": {}}
    for K in [k for k in a.keys.split(",") if k] or [x for x, c in zip(names, card) if c and x not in skip]:
        k = names.index(K); q = np.flatnonzero(use[k] & real); has = np.zeros(len(count), bool); has[run[items == k]] = True
        out["keys"][K] = {"runs": int(own[k]), "won": round(base + 100 * res[has].mean(), 1), "partners": {names[p]: [round(float(x), 2) for x in (score[k, p], raw[k, p], se[k, p], base + without[k, p], base + with_[k, p], other[k, p])] + [int(few[k, p]), round(N[k, p] / own[k], 3), round((own[p] - N[k, p]) / (len(head) - own[k]), 3), int(N[k, p])] for p in q}}
        if K in DECKS:  # won, error, runs by the number of cards of the deck's kind; the last count stands for "or more"
            c = head[:, 5 + list(DECKS).index(K)]; out["keys"][K]["kind"] = {t: [[v, round(base + 100 * res[m].mean(), 1), round(100 * res[m].std() / m.sum() ** .5, 1), int(m.sum())] for v in range(10) for m in [h & (c == v if v < 9 else c >= v)] if m.sum() >= a.least] for t, h in (("with", has), ("without", ~has))}
        if a.keys:
            print(f"\n{K}: {int(own[k])} decks, {base + 100 * res[has].mean():.1f}% won")
            for kind, t in ((card, "cards"), (~card, "relics")):
                o = sorted((p for p in q if kind[p]), key=lambda p: -score[k, p])
                for title, l in (("best", o[:a.top]), ("worst", o[::-1][:4])): print(f"  {t}, {title}: " + "; ".join(f"{names[p]} {score[k, p]:+.1f} ({base + without[k, p]:.0f} -> {base + with_[k, p]:.0f}%, elsewhere {other[k, p]:+.1f}; in {100 * N[k, p] / own[k]:.0f}% of the decks, elsewhere {100 * (own[p] - N[k, p]) / (len(head) - own[k]):.0f}%)" for p in l))
            if K in DECKS: print("  cards of its kind: " + ", ".join(f"{v}: {w:.0f}%" for v, w, *_ in out["keys"][K]["kind"]["with"]) + " | without the key card " + ", ".join(f"{v}: {w:.0f}%" for v, w, *_ in out["keys"][K]["kind"]["without"]))
    if a.out: json.dump(out, open(a.out, "w", encoding="utf-8", newline="\n"))
