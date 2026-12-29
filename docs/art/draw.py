"""draw.py FONT.ttf FITS.json NAMES.json: all pictures of the front page and the deck guide, light and dark.
FONT: Nanum Pen Script (SIL Open Font License); FITS: scripts/synergy.py --out; NAMES: Korean names from the installed game (not in this repository)."""
import json, os, re, sys
from cards import DOODLE
from pen import Hand, Sheet

HERE = os.path.dirname(os.path.abspath(__file__))
CARD = {"DOMINATE": (1, "제압", ("취약 1당", "힘 1"), "Dominate", ("Strength for every", "Vulnerable")), "BARRICADE": (3, "바리케이드", ("방어도가", "안 사라진다"), "Barricade", ("Block", "stays")),
        "FEEL_NO_PAIN": (1, "무감각", ("카드가 소멸되면", "방어도 3"), "Feel No Pain", ("3 Block for every", "exhausted card")), "DEMON_FORM": (3, "악마의 형상", ("매 턴", "힘 3"), "Demon Form", ("3 Strength", "every turn")),
        "RUPTURE": (1, "파열", ("체력을 잃으면", "힘 1"), "Rupture", ("1 Strength when", "you lose HP")), "PERFECTED_STRIKE": (2, "완벽한 타격", ("타격이 많을수록", "세진다"), "Perfected Strike", ("hits harder with", "every Strike"))}
TURN = {"DOMINATE": -1.6, "BARRICADE": 1.1, "FEEL_NO_PAIN": -.7, "DEMON_FORM": 1.7, "RUPTURE": -1.3, "PERFECTED_STRIKE": .9}

def card(key, theme, hand, ko=True):
    cost, name, words, en, en_words = CARD[key]; name, words = (name, words) if ko else (en, en_words); p = Sheet(260, 372, theme, hand, sum(map(ord, key)), name + ": " + " ".join(words))
    with p.push(130, 188, TURN[key]):
        p.box(-116, -168, 232, 338, round=16, width=3); size = min(50 if ko else 46, 50 * 168 / hand.width(name, 50)); p.text(18, -122, name, size, anchor="middle"); p.stroke([(-62, -108), (20, -105), (96, -108)], "grey", 1.8, curve=True)
        p.circle(-100, -152, 22, "red", 3.2); p.text(-100, -138, str(cost), 46, "red", "middle")
        with p.push(0, -14, 0, 1.12): DOODLE[key](p)
        for i, w in enumerate(words): p.text(0, 104 + 36 * i, w, min(37, 37 * 206 / hand.width(w, 37)), anchor="middle")
    return p

KIND = {"DOMINATE": "취약 카드 (강타 제외)", "BARRICADE": "방어 카드 (수비 제외)", "DEMON_FORM": "방어 카드 (수비 제외)", "FEEL_NO_PAIN": "다른 카드를 소멸시키는 카드", "RUPTURE": "체력을 깎는 카드", "PERFECTED_STRIKE": "타격 카드 (시작 덱 제외)"}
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

def deck(key, fits, theme, hand, ko):
    cards, relics, bad = partners(fits, key); name = CARD[key][1]; rows = [("같이 넣으면 좋은 카드", cards), ("같이 있으면 좋은 유물", relics), ("이 덱에선 별로인 것", bad)]; rows = [r for r in rows if r[1]]
    h = max(432, 20 + sum(46 + 34 * len(r) for _, r in rows)); p = Sheet(960, h, theme, hand, len(key) * 7, f"{name}: " + ", ".join(f"{ko(r[0])} {r[1]:+.1f}" for _, l in rows for r in l)); x0, unit, y = 235, 17, 8
    for title, l in rows:
        p.text(x0 - 4, y + 26, title, 29, "black"); y += 42; p.line(x0, y - 5, x0, y + 34 * len(l), width=2.2, shake=.6)
        for k, s, *_ in l:
            w, good = s * unit, s > 0; q = [(x0, y + 4), (x0 + w, y + 4), (x0 + w, y + 24), (x0, y + 24)]; c = "red" if good else "blue"; p.fill(q, c, 6.5, 2); p.stroke(q, c, 2, shake=.6, closed=True)
            p.text(x0 - 12 if good else x0 + 12, y + 23, ko(k), 27, anchor="end" if good else "start"); p.text(x0 + w + (10 if good else -10), y + 23, f"{s:+.1f}", 27, c, "start" if good else "end"); y += 34
        y += 4
    X, W, Y, H = 590, 330, 62, 235; kind = fits["keys"][key]["kind"]; p.text(X - 44, 34, KIND[key], 29); at = axis(p, X, Y, W, H, 30, 70, 10); most = max(v[0] for t in ("with", "without") for v in kind[t]); step = W / max(5, most)
    for v in range(0, most + 1): p.text(X + v * step, Y + H + 27, f"{v}" + ("+" if v == 9 else ""), 24, "grey", "middle", .5)
    p.text(X + W, Y + H + 56, "덱에 있는 장수", 24, "grey", "end")
    for t, c, l in (("without", "blue", f"{name} 없는 덱"), ("with", "red", f"{name} 덱")):
        d = [(X + v * step, at(r)) for v, r, *_ in kind[t]]; p.stroke(p.smooth(d), c, 3.2, shake=.4); [p.circle(x, y_, 3.6, c, 3) for x, y_ in d]
    p.text(X + 12, Y + H + 86, f"빨강: {name} 덱 승률", 25, "red"); p.text(X + 12, Y + H + 114, f"파랑: {name} 없는 덱 승률", 25, "blue"); return p

def title(theme, hand, ko=True):
    p = Sheet(1000, 236, theme, hand, 5, "카드 한 장만 골라 주세요. 그 카드로 깨 보겠습니다." if ko else "Pick one card. I will try to win with it.")
    a, b = ("카드 한 장만 골라 주세요", "그 카드로 깨 보겠습니다") if ko else ("Pick just one card", "I will try to win with it")
    w = p.text(60, 112, a, 104); p.stroke([(62, 132), (60 + w * .5, 126), (64 + w, 131)], "red", 5, curve=True); p.text(66, 192, b, 54); p.arrow([(66 + hand.width(b, 54) + 24, 178), (690, 172), (742, 196), (752, 226)], "red", 4, 17); return p

LOOKS = [(3.65, 34.7), (3.9, 44.2), (4.15, 46.0), (4.4, 49.3), (4.65, 53.7), (4.9, 54.4), (5.15, 58.1), (5.3, 58.2), (5.4, 58.8), (5.51, 64.5), (5.9, 67.3), (6.15, 67.6), (6.4, 69.4), (6.65, 69.4), (6.9, 69.8)]  # 100 million decisions, % of the same 4,800 runs won (docs/EXPERIMENTS.md)
def curve(theme, hand, ko=True):
    p = Sheet(960, 440, theme, hand, 11, "학습 스텝과 승률: " + ", ".join(f"{a}억 {b}%" for a, b in LOOKS) if ko else "decisions learned from and win rate: " + ", ".join(f"{a * 100:.0f}M {b}%" for a, b in LOOKS)); X, Y, W, H = 84, 40, 820, 320; at = axis(p, X, Y, W, H, 30, 70, 10); x = lambda v: X + 26 + (v - 3.6) / 3.4 * (W - 50)
    for v in (4, 5, 6): p.text(x(v), Y + H + 34, f"{v}억" if ko else f"{v}00M", 28, "grey", "middle"); p.line(x(v), Y + H - 4, x(v), Y + H + 6, "grey", 2)
    p.text(X + W, Y + H + 66, "학습 스텝" if ko else "decisions so far", 27, "grey", "end"); d = [(x(a), at(b)) for a, b in LOOKS]; p.stroke(d, "red", 3.6, shake=.5); [p.circle(*q, 4.6, "red", 3.4) for q in d]
    for i, dx, dy in ((0, 14, 22), (3, -6, -18), (8, 10, 30), (-1, 8, 38)): p.text(d[i][0] + dx, d[i][1] + dy, f"{LOOKS[i][1]}%", 31, "red", "middle" if i else "start")
    for words, side, q, way in (((("패치로 카드 하나가", "바뀐 직후") if ko else ("right after a game", "update changed one card")), "start", (x(3.98), at(35.5)), [(x(3.95), at(36.2)), (x(3.85), at(37)), (x(3.70), at(35.4))]), ((("학습 방법을 바꾸고", "이벤트를 따로 학습") if ko else ("better training,", "plus lessons on events")), "end", (x(5.2), at(66.5)), [(x(5.23), at(65.6)), (x(5.36), at(65.8)), (x(5.47), at(64.9))])):
        for i, w in enumerate(words): p.text(q[0], q[1] + 28 * i, w, 28, anchor=side)
        p.arrow(way, width=2.4, head=10)
    return p

def table(key, fits, ko):
    """the numbers behind a deck's picture, as a Markdown table"""
    pc = lambda v: f"{v:.0f}%"; rows = ["| 카드, 유물 | 시너지 점수 | 승률 (없을 때 → 있을 때) | 다른 덱에서의 변화 | 판 수 |", "|---|---|---|---|---|"]
    for k, s, raw, se, wo, wi, other, few, share, rest, both in (r for l in partners(fits, key) for r in l): rows.append(f"| {ko(k)}{' (유물)' if k[:2] == 'R:' else ''} | {s:+.1f} | {pc(wo)} → {pc(wi)} | {other:+.1f}%p | {both:,} |")
    return "\n".join(rows).replace("| -", "| −")

if __name__ == "__main__":
    hand = Hand(sys.argv[1]); fits = json.load(open(sys.argv[2], encoding="utf-8")); names = json.load(open(sys.argv[3], encoding="utf-8")); ko = lambda k: names["relics"][k[2:] + ".title"] if k[:2] == "R:" else names["cards"][k + ".title"]
    for t in ("light", "dark"):
        for en in ("", "en_"):
            title(t, hand, not en).save(f"{HERE}/{en}title_{t}.svg"); curve(t, hand, not en).save(f"{HERE}/{en}curve_{t}.svg"); [card(k, t, hand, not en).save(f"{HERE}/{en}card_{k.lower()}_{t}.svg") for k in CARD]
        for k in CARD: deck(k, fits, t, hand, ko).save(f"{HERE}/deck_{k.lower()}_{t}.svg")
    page = os.path.join(HERE, "..", "DECKS.md")
    if os.path.exists(page):  # refresh the tables between their marks
        text = open(page, encoding="utf-8").read()
        for k in CARD: text = re.sub(rf"(<!-- {k} -->\n)[\s\S]*?(\n<!-- end -->)", lambda m: m[1] + "\n" + table(k, fits, ko) + "\n" + m[2], text)
        open(page, "w", encoding="utf-8", newline="\n").write(text)
