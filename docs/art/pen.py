"""A small ballpoint pen: strokes with a shaking hand and uneven pressure, zigzag filling, handwriting. Writes SVG files that need no font."""
import math, random
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont

INK = {"light": {"black": "#26262b", "red": "#d0342c", "blue": "#2b55b8", "grey": "#8b8b93", "paper": "#ffffff"},
       "dark": {"black": "#e4e1d8", "red": "#f2695c", "blue": "#5d8df5", "grey": "#8b8f98", "paper": "#0d1117"}}

class Hand:
    """glyph outlines of one handwriting font"""
    def __init__(self, path):
        f = TTFont(path); self.set, self.map, self.upm = f.getGlyphSet(), f.getBestCmap(), f["head"].unitsPerEm; self.known = {}
    def glyph(self, ch):
        if ch not in self.known:
            g = self.map.get(ord(ch)); assert g, f"the font has no {ch!r}"
            p = SVGPathPen(self.set, ntos=lambda v: str(round(v))); self.set[g].draw(p); self.known[ch] = (p.getCommands(), self.set[g].width)
        return self.known[ch]
    def width(self, text, size): return sum(self.glyph(c)[1] for c in text) * size / self.upm

class Sheet:
    def __init__(self, w, h, theme, hand, seed=1, title=""):
        self.w, self.h, self.ink, self.hand, self.rnd, self.title, self.body, self.used = w, h, INK[theme], hand, random.Random(seed), title, [], {}
        self.at = [(1, 0, 0, 1, 0, 0)]
    # moving, turning and scaling what is drawn next
    def push(self, x=0, y=0, turn=0, scale=1):
        a, b, c, d, e, f = self.at[-1]; k, s = math.cos(math.radians(turn)) * scale, math.sin(math.radians(turn)) * scale
        self.at.append((a * k + c * s, b * k + d * s, -a * s + c * k, -b * s + d * k, a * x + c * y + e, b * x + d * y + f)); return self
    def __enter__(self): return self
    def __exit__(self, *_): self.at.pop()
    def to(self, x, y): a, b, c, d, e, f = self.at[-1]; return a * x + c * y + e, b * x + d * y + f
    def size(self): a, b, *_ = self.at[-1]; return math.hypot(a, b)

    def noise(self, wave):
        parts = [(self.rnd.uniform(.6, 1.4) / wave * k, self.rnd.uniform(0, 6.3), 1 / k) for k in (1, 2.3)]
        return lambda s: sum(a * math.sin(6.283 * f * s + p) for f, p, a in parts) / 1.4
    def smooth(self, pts, closed=False):
        n = len(pts); out = []
        for i in range(n if closed else n - 1):
            p = [pts[(i + k) % n] if closed else pts[min(max(i + k, 0), n - 1)] for k in (-1, 0, 1, 2)]
            for t in (j / 10 for j in range(10)):
                out.append(tuple(.5 * (2 * p[1][k] + (p[2][k] - p[0][k]) * t + (2 * p[0][k] - 5 * p[1][k] + 4 * p[2][k] - p[3][k]) * t * t + (3 * p[1][k] - p[0][k] - 3 * p[2][k] + p[3][k]) * t ** 3) for k in (0, 1)))
        return out + [pts[0] if closed else pts[-1]]
    def stroke(self, pts, color="black", width=2.6, shake=1.0, curve=False, closed=False, taper=True, step=4):
        if curve: pts = self.smooth(pts, closed)
        elif closed: pts = list(pts) + [pts[0]]
        pts = [self.to(*p) for p in pts]; width *= self.size() ** .5; walk = [(pts[0], 0.)]
        for a, b in zip(pts, pts[1:]):  # even steps along the way
            d = math.dist(a, b); n = max(1, int(d / step)); s = walk[-1][1]; walk += [((a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n), s + d * k / n) for k in range(1, n + 1)]
        total = walk[-1][1] or 1; far = shake * min(1.7, .5 + total * .004); wx, wy, press = self.noise(90), self.noise(90), self.noise(60); path = []
        for (x, y), s in walk: path.append((x + far * wx(s), y + far * wy(s), width * (1 + .22 * press(s)) * (min(1, .45 + s / 9, .3 + (total - s) / 9) if taper else 1)))
        keep = [0]  # only the points a smooth line needs
        for i in range(2, len(path)):
            a, b = path[keep[-1]], path[i]; d = math.hypot(b[0] - a[0], b[1] - a[1]) or 1
            if d > 24 or any(abs((q[0] - a[0]) * (b[1] - a[1]) - (q[1] - a[1]) * (b[0] - a[0])) / d > .22 for q in path[keep[-1] + 1:i]): keep.append(i - 1)
        path = [path[i] for i in keep + [len(path) - 1]]; left, right = [], []
        for i, (x, y, w) in enumerate(path):
            a, b = path[max(0, i - 1)], path[min(len(path) - 1, i + 1)]; d = math.hypot(b[0] - a[0], b[1] - a[1]) or 1; nx, ny = -(b[1] - a[1]) / d * w / 2, (b[0] - a[0]) / d * w / 2; left.append((x + nx, y + ny)); right.append((x - nx, y - ny))
        ring = left + right[::-1]; m = [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in zip(ring, ring[1:] + ring[:1])]; f = lambda p: f"{p[0]:.1f} {p[1]:.1f}".replace(".0 ", " ").removesuffix(".0")
        self.body.append(f'<path fill="{self.ink[color]}" d="M{f(m[-1])}' + "".join(f"Q{f(p)} {f(q)}" for p, q in zip(ring, m)) + 'z"/>')
    def line(self, x1, y1, x2, y2, color="black", width=2.6, **k):
        d = math.dist((x1, y1), (x2, y2)) or 1; bow = self.rnd.uniform(-1, 1) * min(2.2, .012 * d) / d; self.stroke([(x1, y1), ((x1 + x2) / 2 - (y2 - y1) * bow, (y1 + y2) / 2 + (x2 - x1) * bow), (x2, y2)], color, width, **k)
    def circle(self, x, y, r, color="black", width=2.6, ry=None, start=None):
        a = self.rnd.uniform(-2.2, -1.2) if start is None else start; n = 14; ry = ry or r  # the end runs a little over the beginning, as by hand
        self.stroke([(x + r * (1 + .02 * k / n) * math.cos(a + 6.55 * k / n), y + ry * (1 + .02 * k / n) * math.sin(a + 6.55 * k / n)) for k in range(n + 1)], color, width, curve=True)
    def box(self, x, y, w, h, color="black", width=2.6, round=0, over=3):
        if round:
            q = round * .3; p = [(x + round, y), (x + w - round, y), (x + w - q, y + q), (x + w, y + round), (x + w, y + h - round), (x + w - q, y + h - q), (x + w - round, y + h), (x + round, y + h), (x + q, y + h - q), (x, y + h - round), (x, y + round), (x + q, y + q)]
            dense = []
            for i, (a, b) in enumerate(zip(p, p[1:] + p[:1])): dense += [a] + ([(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for t in (.12, .5, .88)] if i % 3 == 0 else [])
            self.stroke(dense, color, width, curve=True, closed=True, taper=False)
        else:
            for a, b in (((x - over, y), (x + w + over, y)), ((x + w, y - over), (x + w, y + h + over)), ((x + w + over, y + h), (x - over, y + h)), ((x, y + h + over), (x, y - over))): self.line(*a, *b, color, width)
    def fill(self, pts, color="red", gap=6, width=2.2, turn=-55):
        """zigzag inside a polygon, without lifting the pen where the shape allows"""
        k, s = math.cos(math.radians(-turn)), math.sin(math.radians(-turn)); q = [(x * k - y * s, x * s + y * k) for x, y in pts]; back = lambda x, y: (x * k + y * s, -x * s + y * k)
        y = min(p[1] for p in q) + gap * .6; end = max(p[1] for p in q); way, run = 1, []
        def done():
            if len(run) > 1: self.stroke(run, color, width, shake=.8)
            run.clear()
        while y < end:
            cut = sorted(a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]) for a, b in zip(q, q[1:] + q[:1]) if (a[1] <= y) != (b[1] <= y)); spans = [(a + 1.5, b - 1.5) for a, b in zip(cut[::2], cut[1::2]) if b - a > 4]
            if len(spans) != 1: done()
            for a, b in spans:
                a, b = a + self.rnd.uniform(-1, 1.5), b + self.rnd.uniform(-1.5, 1); ends = [back(a, y), back(b, y)][::way]
                if len(spans) == 1: run.extend(ends)
                else: self.stroke(ends, color, width, shake=.8)
            way = -way; y += gap * self.rnd.uniform(.85, 1.15)
        done()
    def text(self, x, y, text, size=28, color="black", anchor="start", loose=1.0):
        w = self.hand.width(text, size); x -= {"start": 0, "middle": w / 2, "end": w}[anchor]; out = []
        for c in text:
            d, adv = self.hand.glyph(c)
            if d:
                g = self.used.setdefault(c, f"g{len(self.used)}"); a, b, c_, d_, e, f = self.at[-1]; r = math.radians(self.rnd.uniform(-1.6, 1.6) * loose); k = size / self.hand.upm * self.rnd.uniform(1 - .02 * loose, 1 + .02 * loose); X, Y = self.to(x, y + self.rnd.uniform(-.022, .022) * size * loose); co, si = math.cos(r) * k, math.sin(r) * k
                m = (a * co + c_ * si, b * co + d_ * si, a * si - c_ * co, b * si - d_ * co); out.append(f'<use href="#{g}" transform="matrix({" ".join(f"{v:.4f}" for v in m)} {X:.1f} {Y:.1f})"/>')
            x += adv * size / self.hand.upm
        self.body.append(f'<g fill="{self.ink[color]}">' + "".join(out) + "</g>"); return w
    def arrow(self, pts, color="black", width=2.4, head=11):
        self.stroke(pts, color, width, curve=True); (x0, y0), (x, y) = pts[-2:]; a = math.atan2(y - y0, x - x0)
        for t in (2.55, -2.6): self.line(x, y, x + head * math.cos(a + t), y + head * math.sin(a + t), color, width)
    def save(self, path):
        defs = "".join(f'<path id="{g}" d="{self.hand.glyph(c)[0]}"/>' for c, g in self.used.items()); t = self.title.replace("&", "&amp;").replace("<", "&lt;")
        open(path, "w", encoding="utf-8", newline="\n").write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" role="img"><title>{t}</title><defs>{defs}</defs>\n' + "\n".join(self.body) + "\n</svg>\n")
