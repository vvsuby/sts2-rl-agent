"""The six key cards as doodles, each in a box of about 180 x 140 around (0, 0)."""
import math

def dominate(p):  # a figure standing on something that has given up
    p.stroke([(-62, 62), (-58, 40), (-34, 28), (4, 27), (36, 30), (58, 44), (62, 62)], curve=True); p.line(-74, 63, 76, 62)
    for x in (30, 44): p.line(x - 4, 42, x + 4, 50, width=2.2); p.line(x + 4, 42, x - 4, 50, width=2.2)
    p.stroke([(34, 57), (40, 54), (46, 58)], curve=True, width=2.2)
    p.circle(-14, -44, 13); p.line(-14, -31, -12, 0); p.stroke([(-12, 0), (-22, 12), (-31, 27), (-39, 27)]); p.stroke([(-12, 0), (4, 8), (7, 26), (15, 27)])
    p.stroke([(-14, -22), (-32, -14), (-20, -4)], curve=True); p.stroke([(-14, -22), (10, -34), (18, -58)], curve=True); p.fill([(12, -72), (26, -72), (28, -58), (14, -56)], gap=4); p.box(12, -72, 15, 15, "red", round=4)
    for x, y in ((-62, -30), (54, -26), (72, -8)): p.arrow([(x, y), (x + 1, y + 16), (x, y + 32)], "red", 2.4, 9)

def barricade(p):
    for x in (-46, 44): p.stroke([(x - 8, -56), (x + 8, -57), (x + 9, 62), (x - 8, 62)], closed=True)
    for y, t in ((-40, -4), (-4, 3), (32, -2)):
        with p.push(0, y, t):
            q = [(-80, -13), (79, -12), (82, 12), (-78, 13)]; p.body.append(paper(p, q)); p.stroke(q, closed=True); p.stroke([(-66, -2), (-20, -4), (30, 0), (66, -3)], curve=True, width=1.6, color="grey"); p.stroke([(-40, 6), (0, 4), (44, 7)], curve=True, width=1.6, color="grey")
            for x in (-46, 44): p.circle(x, 0, 3.4, "red", 3)
    p.line(-84, 63, 86, 62)

def feel_no_pain(p):
    p.circle(0, 4, 50, ry=54)
    for x in (-19, 19): p.line(x - 9, -4, x + 9, -4, width=3.4)
    p.line(-15, 28, 16, 27, width=3)
    for x, y, a in ((-48, -28, 205), (46, -34, -38), (52, 22, 14)):
        k, s = math.cos(math.radians(a)), math.sin(math.radians(a)); q = lambda d, e: (x + d * k - e * s, y + d * s + e * k)
        p.stroke([q(-9, 0), q(40, 0)], "red"); [p.stroke([q(d, 0), q(d + 9, e)], "red", 2.2) for d in (28, 36) for e in (-7, 7)]
    p.stroke([(-10, -50), (-16, -62), (-6, -72), (-4, -62), (4, -78), (10, -64), (14, -56), (8, -50)], curve=True, width=2.2)

def demon_form(p):
    p.stroke([(-34, -18), (-38, 8), (-24, 40), (0, 58), (24, 40), (38, 8), (34, -18), (0, -30)], curve=True, closed=True)
    for m in (-1, 1):
        horn = [(m * 32, -18), (m * 60, -34), (m * 62, -72), (m * 44, -52), (m * 16, -28)]; p.stroke(horn, curve=True)
        eye = [(m * 7, 6), (m * 27, -6), (m * 24, 10)]; p.fill(eye, gap=3.5, width=2.4); p.stroke(eye, "red", 2.4, closed=True)
    p.stroke([(-19, 26), (-12, 33), (-6, 26), (0, 34), (6, 26), (12, 33), (19, 26)], width=2.4)
    for x, y in ((-76, 44), (74, 46)): p.arrow([(x, y), (x + 1, y - 18), (x, y - 38)], "red", 2.8, 11)

def rupture(p):
    heart = [(0, -26), (-20, -52), (-52, -44), (-56, -10), (-34, 22), (0, 52), (34, 22), (56, -10), (52, -44), (20, -52)]; p.fill(p.smooth(heart, True), gap=8, width=2); p.stroke(heart, curve=True, closed=True, width=3)
    crack = [(0, -28), (12, -12), (-8, 0), (10, 16), (-4, 30), (1, 50)]; p.body.append(paper(p, [(x - 4, y) for x, y in crack] + [(x + 5, y) for x, y in crack[::-1]])); p.stroke(crack, width=3)
    for x, y, r in ((-62, 34, 1), (64, 26, .8), (48, 54, .7)): p.stroke([(x, y - 13 * r), (x - 8 * r, y + 4 * r), (x, y + 12 * r), (x + 8 * r, y + 4 * r)], "red", 2.4, curve=True, closed=True)

def perfected_strike(p):
    with p.push(-6, 6, -45):
        p.stroke([(-26, -7), (62, -7), (82, 0), (62, 8), (-26, 7)]); p.line(-20, 0, 58, 0, "grey", 1.6); p.stroke([(-28, -22), (-24, 0), (-28, 22)], curve=True, width=4)
        p.stroke([(-30, -5), (-58, -5), (-58, 6), (-30, 6)]); [p.line(x, -5, x - 5, 6, width=2) for x in (-36, -44, -52)]; p.circle(-65, 0, 6)
    for a in range(-100, 80, 30): k, s = math.cos(math.radians(a)), math.sin(math.radians(a)); r = 34 if a % 60 else 24; p.line(56 + 11 * k, -56 + 11 * s, 56 + r * k, -56 + r * s, "red", 3)

def paper(p, pts): return f'<path fill="{p.ink["paper"]}" d="M' + "L".join(f"{x:.1f} {y:.1f}" for x, y in (p.to(*q) for q in pts)) + 'z"/>'

DOODLE = {"DOMINATE": dominate, "BARRICADE": barricade, "FEEL_NO_PAIN": feel_no_pain, "DEMON_FORM": demon_form, "RUPTURE": rupture, "PERFECTED_STRIKE": perfected_strike}
