"""draw.py FONT.ttf FITS.json TOGETHER.json: all pictures of the front page, the deck guide and the report, light and dark.
FONT: Nanum Pen Script (SIL Open Font License); FITS: scripts/synergy.py --out; TOGETHER: scripts/together.py. Card and relic names come from the installed game (STS2_CLI_DIR, see env.sh)."""
import json, os, re, sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
from cards import DOODLE
from pen import Hand, Sheet
from review import points_of, verdict

HERE = os.path.dirname(os.path.abspath(__file__))
CARD = {"DOMINATE": (1, "Dominate", ("Strength for every", "Vulnerable")), "BARRICADE": (3, "Barricade", ("Block", "stays")),
        "FEEL_NO_PAIN": (1, "Feel No Pain", ("3 Block for every", "exhausted card")), "DEMON_FORM": (3, "Demon Form", ("3 Strength", "every turn")),
        "RUPTURE": (1, "Rupture", ("1 Strength when", "you lose HP")), "PERFECTED_STRIKE": (2, "Perfected Strike", ("hits harder with", "every Strike"))}
TURN = {"DOMINATE": -1.6, "BARRICADE": 1.1, "FEEL_NO_PAIN": -.7, "DEMON_FORM": 1.7, "RUPTURE": -1.3, "PERFECTED_STRIKE": .9}

def card(key, theme, hand):
    cost, name, words = CARD[key]; p = Sheet(260, 372, theme, hand, sum(map(ord, key)), name + ": " + " ".join(words))
    with p.push(130, 188, TURN[key]):
        p.box(-116, -168, 232, 338, round=16, width=3); size = min(46, 50 * 168 / hand.width(name, 50)); p.text(18, -122, name, size, anchor="middle"); p.stroke([(-62, -108), (20, -105), (96, -108)], "grey", 1.8, curve=True)
        p.circle(-100, -152, 22, "red", 3.2); p.text(-100, -138, str(cost), 46, "red", "middle")
        with p.push(0, -14, 0, 1.12): DOODLE[key](p)
        for i, w in enumerate(words): p.text(0, 104 + 36 * i, w, min(37, 37 * 206 / hand.width(w, 37)), anchor="middle")
    return p

KIND = {"DOMINATE": "Vulnerable cards (Bash not counted)", "BARRICADE": "Block cards (Defend not counted)", "DEMON_FORM": "Block cards (Defend not counted)", "FEEL_NO_PAIN": "cards that exhaust other cards", "RUPTURE": "cards that cost you HP", "PERFECTED_STRIKE": "Strikes (starting ones not counted)"}
TWIN = {"R:ARCHAIC_TOOTH", "R:CLAWS", "R:DISTINGUISHED_CAPE", "R:PAELS_HORN", "R:BLACK_BLOOD"}  # relics that only bring a card (or relic) which stands in the table itself

def partners(fits, key):
    """what lifts this deck and fits it better than others; what helps elsewhere but not here"""
    rows = [(k, *v) for k, v in fits["keys"][key]["partners"].items() if k not in TWIN]; good = sorted((r for r in rows if r[1] >= 1 and r[5] - r[4] >= 1), key=lambda r: -r[1])
    return [r for r in good if r[0][:2] != "R:"][:6], [r for r in good if r[0][:2] == "R:"][:4], sorted((r for r in rows if r[1] <= -1 and r[5] - r[4] < 1), key=lambda r: r[1])[:4]

def axis(p, x, y, w, h, lo, hi, step, unit="%"):
    """y scale with faint lines; gives back the function value -> height"""
    at = lambda v: y + h - (v - lo) / (hi - lo) * h
    for v in range(lo, hi + 1, step): p.line(x, at(v), x + w, at(v), "grey", 1.1 if v > lo else 2.4, shake=.5); p.text(x - 9, at(v) + 7, f"{v}{unit}", 23, "grey", "end", .5)
    return at

def deck(key, fits, theme, hand, called):
    cards, relics, bad = partners(fits, key); name = CARD[key][1]; rows = [("Cards with high synergy", cards), ("Relics with high synergy", relics), ("Less useful in this deck", bad)]; rows = [r for r in rows if r[1]]
    h = max(432, 20 + sum(46 + 34 * len(r) for _, r in rows)); p = Sheet(960, h, theme, hand, len(key) * 7, f"{name}: " + ", ".join(f"{called(r[0])} {r[1]:+.1f}" for _, l in rows for r in l)); x0, unit, y = 235, 17, 8
    for title, l in rows:
        p.text(x0 - 4, y + 26, title, 29, "black"); y += 42; p.line(x0, y - 5, x0, y + 34 * len(l), width=2.2, shake=.6)
        for k, s, *_ in l:
            w, good = s * unit, s > 0; q = [(x0, y + 4), (x0 + w, y + 4), (x0 + w, y + 24), (x0, y + 24)]; c = "red" if good else "blue"; p.fill(q, c, 6.5, 2); p.stroke(q, c, 2, shake=.6, closed=True)
            p.text(x0 - 12 if good else x0 + 12, y + 23, called(k), 27, anchor="end" if good else "start"); p.text(x0 + w + (10 if good else -10), y + 23, f"{s:+.1f}", 27, c, "start" if good else "end"); y += 34
        y += 4
    X, W, Y, H = 590, 330, 62, 235; kind = fits["keys"][key]["kind"]; p.text(X - 44, 34, KIND[key], 29); rates = [v[1] for t in ("with", "without") for v in kind[t]]; at = axis(p, X, Y, W, H, int(min(rates) // 10) * 10, -int(-max(rates) // 10) * 10, 10); most = max(v[0] for t in ("with", "without") for v in kind[t]); step = W / max(5, most)
    for v in range(0, most + 1): p.text(X + v * step, Y + H + 27, f"{v}" + ("+" if v == 9 else ""), 24, "grey", "middle", .5)
    p.text(X + W, Y + H + 56, "number in the deck", 24, "grey", "end")
    for t, c in (("without", "blue"), ("with", "red")):
        d = [(X + v * step, at(r)) for v, r, *_ in kind[t]]; p.stroke(p.smooth(d), c, 3.2, shake=.4); [p.circle(x, y_, 3.6, c, 3) for x, y_ in d]
    p.text(X + 12, Y + H + 86, f"red: win rate with {name}", 25, "red"); p.text(X + 12, Y + H + 114, "blue: win rate without it", 25, "blue"); return p

def title(theme, hand):
    a, b = "Spire Buildaround", "Your run, judged by the deck you wanted to build"; p = Sheet(1000, 236, theme, hand, 5, f"{a}. {b}.")
    w = p.text(60, 112, a, 104); p.stroke([(62, 132), (60 + w * .5, 126), (64 + w, 131)], "red", 5, curve=True); p.text(66, 190, b, 45); x = 84 + hand.width(b, 45); p.arrow([(x, 177), (x + 40, 172), (x + 74, 192), (x + 82, 224)], "red", 4, 16); return p

LOOKS = [(3.65, 34.7), (3.9, 44.2), (4.15, 46.0), (4.4, 49.3), (4.65, 53.7), (4.9, 54.4), (5.15, 58.1), (5.3, 58.2), (5.4, 58.8), (5.51, 64.5), (5.9, 67.3), (6.15, 67.6), (6.4, 69.4), (6.65, 69.4), (6.9, 69.8), (7.15, 70.6), (7.4, 71.7), (7.65, 73.5), (7.9, 72.9), (8.15, 73.3),
         (8.4, 74.2), (8.65, 73.8), (8.9, 75.4), (9.15, 75.6), (9.4, 76.8), (9.65, 77.0), (9.9, 76.8), (10.15, 76.4), (10.4, 78.0), (10.65, 78.8), (10.9, 78.4), (11.15, 78.4), (11.4, 79.3), (11.65, 78.9), (11.9, 78.7), (12.15, 81.1), (12.4, 80.5), (12.65, 79.6), (12.9, 81.0)]  # 100 million steps, % of the same 4,800 runs won (docs/EXPERIMENTS.md); up to the model in models/
def steps(p, X, Y, W, H):
    """x scale of the training steps; gives back the function 100 million steps -> place"""
    x = lambda v: X + 26 + (v - 3.6) / 9.4 * (W - 50)
    for v in range(4, 14, 2): p.text(x(v), Y + H + 34, f"{v}00M", 28, "grey", "middle"); p.line(x(v), Y + H - 4, x(v), Y + H + 6, "grey", 2)
    p.text(X + W, Y + H + 66, "training steps", 27, "grey", "end"); return x
def curve(theme, hand):
    p = Sheet(960, 440, theme, hand, 11, "Win rate by training steps: " + ", ".join(f"{a * 100:.0f}M {b}%" for a, b in LOOKS)); X, Y, W, H = 84, 40, 820, 320; at = axis(p, X, Y, W, H, 30, 90, 10); x = steps(p, X, Y, W, H)
    d = [(x(a), at(b)) for a, b in LOOKS]; p.stroke(d, "red", 3.6, shake=.5); [p.circle(*q, 3.8, "red", 3) for q in d]
    for i, dx, dy in ((0, 14, 22), (3, 14, 26), (9, 12, 30), (-1, -6, -22)): p.text(d[i][0] + dx, d[i][1] + dy, f"{LOOKS[i][1]}%", 31, "red", "middle" if i < 0 else "start")
    p.text(x(3.8), at(83.6), "average of four models, event training", 28); p.arrow([(x(5.25), at(81.3)), (x(5.36), at(74)), (x(5.49), at(66.6))], width=2.4, head=10); return p

PAIRS = (("Rupture + Crimson Mantle", "red"), ("Feel No Pain + Stoke", "blue"), ("Hellraiser + Perfected Strike", "black"))
def together(data, theme, hand):
    """how often two cards stand in one deck against chance, by training steps (scripts/together.py)"""
    looks = [(int(m) / 100, v) for m, v in data["looks"].items()]; near = next(k for k in looks[0][1] if "between" in k)
    p = Sheet(960, 452, theme, hand, 23, "How often two cards are in the same deck, compared with chance, by training steps: " + "; ".join(f"{n} {looks[0][1][n]:.1f} at {looks[0][0] * 100:.0f}M, {looks[-1][1][n]:.1f} at {looks[-1][0] * 100:.0f}M" for n, _ in PAIRS)); X, Y, W, H = 84, 62, 570, 310
    p.text(X - 44, 30, "decks with both cards, compared with chance", 29); at = axis(p, X, Y, W, H, 0, 3, 1, "x"); x = steps(p, X, Y, W, H)
    p.stroke([(x(a), at(v[near])) for a, v in looks], "grey", 3, shake=.3); p.text(X + W + 14, at(1) + 9, "unrelated cards", 27, "grey")
    for n, c in PAIRS: d = [(x(a), at(v[n])) for a, v in looks]; p.stroke(d, c, 3.4, shake=.4); [p.circle(*q, 3.2, c, 2.6) for q in d]; p.text(X + W + 14, d[-1][1] + 9, n, 27, c)
    return p

NOTES = ((("wins with any deck",), 2, 90, "grey", "start"), (("wins with Rupture",), 2, 15, "blue", "start"),
         (("Rupture was on offer,", "the player took Taunt"), 20, 11, "red", "start"), (("Brand would have", "nearly doubled", "the chance"), 48, 92, "red", "end"))
def review(res, notes, name, theme, hand):
    """A reviewed run (the .json that scripts/review.py writes): the chance to win after every floor, grey with any deck, blue with the key card in it. The costly
    places are marked in red the way a teacher corrects a page, up to where the better way would have led. notes: ((words, floor, share, ink, anchor), ...)"""
    X, Y, W, H = 92, 92, 860, 300; p = Sheet(1000, 460, theme, hand, 7, f"{name}. Chance to win after each floor, with the costly choices and fights marked."); at = axis(p, X, Y, W, H, 0, 100, 50)
    p.text(40, 48, name, 42); p.text(X + W, 48, "chance to win after each floor", 28, "grey", "end"); x = lambda f: X + 16 + (f - 1) / (res["floors"] - 1) * (W - 40); starts = [1 + sum(res["acts"][:i]) for i in range(len(res["acts"]))]
    for i, f in enumerate(starts): p.text(x(f) + 4, Y + H + 38, f"Act {i + 1}", 28, "grey"); i and p.line(x(f) - 6, Y - 4, x(f) - 6, Y + H + 40, "grey", 1.4)
    line = {f: v for f, *v in points_of(res)}
    for n, ink, width in ((0, "grey", 2.4), (1, "blue", 3.2)): p.stroke([(x(f), at(100 * v[n])) for f, v in line.items()], ink, width, shake=.4)
    for o in res["choices"] + res["fights"]:
        if verdict(o) == "costly":
            a, low, up = x(o["floor"]), 100 * line[o["floor"]][bool(o["goal"])], 100 * o["gap"][0]
            p.circle(a, at(low), 11, "red", 3.2); p.line(a, at(low) - 11, a, at(low + up), "red", 3.2); p.line(a - 8, at(low + up), a + 9, at(low + up), "red", 3.2)
    for words, f, share, ink, anchor in notes:
        for i, w in enumerate(words): p.text(x(f), at(share) + 27 * i, w, 29, ink, anchor)
    return p

def table(key, fits, called):
    """the numbers behind a deck's picture, as a Markdown table"""
    pc = lambda v: f"{v:.0f}%"; rows = ["| Card or relic | Synergy | Win rate without → with | Change in other decks | Runs with both |", "|---|---|---|---|---|"]
    for k, s, raw, se, wo, wi, other, few, share, rest, both in (r for l in partners(fits, key) for r in l): rows.append(f"| {called(k)}{' (relic)' if k[:2] == 'R:' else ''} | {s:+.1f} | {pc(wo)} → {pc(wi)} | {other:+.1f} | {both:,} |")
    return "\n".join(rows).replace("| -", "| −")

if __name__ == "__main__":
    hand = Hand(sys.argv[1]); fits = json.load(open(sys.argv[2], encoding="utf-8")); names = {k: json.load(open(f"{os.environ['STS2_CLI_DIR']}/localization_eng/{k}.json", encoding="utf-8-sig")) for k in ("cards", "relics")}
    called = lambda k: names["relics"][k[2:] + ".title"] if k[:2] == "R:" else names["cards"][k + ".title"]; data = json.load(open(sys.argv[3], encoding="utf-8"))
    for t in ("light", "dark"):
        title(t, hand).save(f"{HERE}/title_{t}.svg"); curve(t, hand).save(f"{HERE}/curve_{t}.svg"); together(data, t, hand).save(f"{HERE}/together_{t}.svg")
        with open(f"{HERE}/../../examples/rupture_review.json", encoding="utf-8") as f: review(json.load(f), NOTES, "Key card Rupture, lost on floor 48", t, hand).save(f"{HERE}/review_{t}.svg")
        for k in CARD: card(k, t, hand).save(f"{HERE}/card_{k.lower()}_{t}.svg"); deck(k, fits, t, hand, called).save(f"{HERE}/deck_{k.lower()}_{t}.svg")
    page = os.path.join(HERE, "..", "DECKS.md")
    if os.path.exists(page):  # refresh the tables between their marks
        text = open(page, encoding="utf-8").read()
        for k in CARD: text = re.sub(rf"(<!-- {k} -->\n)[\s\S]*?(\n<!-- end -->)", lambda m: m[1] + "\n" + table(k, fits, called) + "\n" + m[2], text)
        open(page, "w", encoding="utf-8", newline="\n").write(text)
