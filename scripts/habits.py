"""Where a player loses runs again and again: the rooms, the card rewards and the fights of many runs at once.

    python scripts/habits.py                       every Ironclad run in the game's folder
    python scripts/habits.py RUN.run DIR ...       these
    python scripts/habits.py --study CARDS.jsonl.gz    how far the network's opinion alone would have told the mistakes

Rooms: the chance to win after every floor is how often the agent still wins the run from there. For a player who does as well as the agent
it neither rises nor falls on average, so what it loses over the rooms of one kind is what the player lost there.
Cards: the key card of a run is the one its record names, or else the one of KEYS its final deck holds (the first to come if there are
several); a run without one is judged by wins alone. For every card reward the network is asked twice what it would take: without the key card named ("plain") and with it
("goal"). Where one of the two differs from the player, the player's choice and theirs are each played to the end in the same worlds.
Fights: the agent fights each of them from the player's state before it. Single results are noisy; what is listed is what comes
out clearly over all runs.
"""
import argparse
import gzip
import json
import os
import sys

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from review import HISTORY, STYLE, bare, fights, history, kinds_of, options, play_on, playable, recorded, rewards  # noqa: E402

KEYS = "RUPTURE BODY_SLAM FEEL_NO_PAIN DEMON_FORM PERFECTED_STRIKE JUGGLING VICIOUS BARRICADE SECOND_WIND BURNING_PACT OFFERING DOMINATE".split()  # of docs/PROMISE_TEST.md
ASKED = 8  # worlds in which the network is asked


def key_card(states: list[dict]) -> str | None:
    if states[-1]["key_card"]:  # runs of the agent, see check_review.py; the game does not ask
        return states[-1]["key_card"]
    held = {bare(c["id"]) for c in states[-1]["deck"]}
    came = [(min(s["floor"] for s in states if any(bare(c["id"]) == k for c in s["deck"])), k) for k in KEYS if k in held]
    return min(came)[1] if came else None


def told(runs: list[tuple], ascension: int) -> tuple[list[tuple], set[str]]:
    """(name, won, states) of each run, without the cards the installed game does not have; the cards it has."""
    kinds = kinds_of({c["id"] for _, r in runs for s in history(r) for c in [*s["deck"], *(x["card"] for x in s["offered"])]}, "OVERGROWTH", ascension)
    out = [(name, bool(r["win"]), history(r, lambda i: kinds.get(i) == "Rare")) for name, r in runs]
    for _, _, states in out:
        playable(states, lambda c: c["id"] in kinds)
    return out, set(kinds)


def where(runs: list[tuple], play, tries: int = 12) -> list[dict]:
    """How the chance to win changed over the rooms of each kind, summed over a run, the mean of all runs. "start": the chance after the first floor."""
    got = {}
    for r in play([{"id": (i, s["floor"]), "at": s, "k": k, "card": key_card(states), "ways": {0: {}}} for k in range(tries) for i, (_, _, states) in enumerate(runs) for s in states[:-1]]):
        if not r["err"]:
            got.setdefault(r["id"], []).append(r["won"][0])
    rows, rooms = [], []
    for i, (_, won, states) in enumerate(runs):
        chance = [np.mean(got[i, s["floor"]]) if (i, s["floor"]) in got else None for s in states[:-1]] + [float(won)]
        if None in chance:
            continue
        rows.append({"start": chance[0]})
        for s, a, b in zip(states[1:], chance, chance[1:]):
            room = "ancient" if s["kind"] == "ancient" else s["rooms"][0]
            rows[-1][room] = rows[-1].get(room, 0) + b - a
            rooms.append(room)
    out = [{"room": k, "met": rooms.count(k) or len(rows), "change": m, "error": e} for k in ["start", *sorted(set(rooms))] for m, e in [mean([r.get(k, 0) for r in rows])]]
    return out[:1] + sorted(out[1:], key=lambda o: o["change"])


def decisions(runs: list[tuple], known: set[str]) -> list[tuple]:
    """(run, won, key card, state) of every card reward in the records that can be judged."""
    out = [(name, won, key_card(states), at) for name, won, states in runs for at in rewards(states) if all(c["id"] in known for c in at["cards"])]
    print(f"{len(runs)} runs, {len(out)} card rewards", flush=True)
    return out


def weak_spots(runs: list[tuple], play, tries: int = 12) -> list[dict]:
    """The agent fights every fight of *runs* from the player's state before it: by enemy, the HP and the runs it cost the player and the agent."""
    fs, hp = [at for _, _, states in runs for at in fights(states)], {}
    for r in play([{"id": i, "at": at, "k": k, "card": None} for k in range(tries) for i, at in enumerate(fs)]):
        if not r["err"]:
            hp.setdefault(r["id"], []).append(r["hp"])
    met = {}
    for i, left in hp.items():
        at, left = fs[i], np.array(left)
        met.setdefault((at["next"]["room"], bare(at["next"]["id"])), []).append((at["hp"] - at["next"]["hp"], at["hp"] - left.mean(), at["next"]["hp"] == 0, (left == 0).mean()))
    out = []
    for (room, enemy), rows in met.items():
        lost, agent, died, agent_died = np.array(rows, float).T
        d = lost - agent
        out.append({"enemy": enemy, "room": room, "met": len(rows), "lost": float(lost.mean()), "agent": float(agent.mean()), "more": float(d.sum()),
                    "error": float(d.std(ddof=1) * len(d) ** 0.5) if len(d) > 1 else None, "died": int(died.sum()), "agent_died": float(agent_died.sum())})
    return sorted(out, key=lambda o: -o["more"])


def study(found: list[tuple], worlds: int, play) -> list[dict]:
    asked = {}
    for r in play([{"id": (i, goal), "at": at, "k": k, "card": key if goal else None, "ask": True, "ways": {}}
                   for k in range(ASKED) for i, (_, _, key, at) in enumerate(found) for goal in ((0, 1) if key else (0,))]):
        if not r["err"]:
            asked.setdefault(r["id"], []).append(r["p"])
    rows, jobs = {}, []
    for i, (run, win, key, at) in enumerate(found):
        if (i, 0) not in asked or key and (i, 1) not in asked:
            continue
        p = [np.mean(asked[i, g], 0) for g in ((0, 1) if key else (0, 0))]
        mine = len(at["cards"]) if at["picked"] is None else at["picked"]
        rows[i] = {"run": run, "win": win, "key": key, **{k: at[k] for k in ("floor", "act", "kind")}, "cards": [bare(c["id"]) for c in at["cards"]], "has": any(bare(c["id"]) == key for c in at["deck"]),
                   "mine": mine, "plain": int(p[0].argmax()), "goal": int(p[1].argmax()), "p_plain": p[0].round(5).tolist(), "p_goal": p[1].round(5).tolist(), "value": {}, "won": {}, "with": {}}
        tried = sorted({mine, rows[i]["plain"], rows[i]["goal"]})
        if len(tried) > 1:
            jobs += [{"id": i, "at": at, "k": 100_000 + k, "card": key, "ways": {j: options(at)[j] for j in tried}} for k in range(worlds)]
    print(f"{len({j['id'] for j in jobs})} of {len(rows)} choices differ from the network's; {sum(len(j['ways']) for j in jobs)} runs to finish", flush=True)
    for r in play(sorted(jobs, key=lambda j: j["k"])) if jobs else ():
        if not r["err"]:
            for what in ("value", "won", "with"):
                for j, x in r[what].items():
                    rows[r["id"]][what].setdefault(j, []).append(round(float(x), 4))
    return list(rows.values())


wants = lambda r: r["key"] and (r["has"] or r["key"] in r["cards"])
won = lambda r, j, goal=True: np.array(r["won"][str(j)]) * (np.array(r["with"][str(j)]) if goal and wants(r) else 1)
more = lambda r, a, b, goal=True: float((won(r, a, goal) - won(r, b, goal)).mean()) if a != b else 0.0


def mean(x: list[float], runs: list | None = None) -> tuple[float, float]:
    """In points, with its standard error. runs: the run every value belongs to, because the choices of one run are not independent of each other."""
    x = np.asarray(x, float)
    g = np.unique(np.arange(len(x)) if runs is None else runs, return_inverse=True)[1]
    s, n = np.bincount(g, x - x.mean()), int(g.max()) + 1
    return 100 * float(x.mean()), 100 * float(s @ s * n / (n - 1)) ** 0.5 / len(x) if n > 1 else 100.0


def shrunk(groups: dict[str, list[float]]) -> dict[str, tuple[float, float]]:
    """The mean of each group, drawn toward the mean of all as far as its own noise calls for, and its standard error: the largest of many noisy
    means are too large (empirical Bayes; the spread between the groups after DerSimonian and Laird)."""
    n, x = np.array([len(g) for g in groups.values()]), np.array([np.mean(g) for g in groups.values()])
    noise = max(sum(((np.array(g) - m) ** 2).sum() for g, m in zip(groups.values(), x)) / max(n.sum() - len(n), 1), 1e-9) / n
    w = 1 / noise
    spread = max((w @ (x - w @ x / w.sum()) ** 2 - len(n) + 1) / max(w.sum() - w @ w / w.sum(), 1e-9), 0)
    w, own = 1 / (noise + spread), spread / (noise + spread)
    m = w @ x / w.sum()
    return dict(zip(groups, zip((m + own * (x - m)).tolist(), ((own * noise + (1 - own) ** 2 / w.sum()) ** 0.5).tolist())))


def habits(rows: list[dict], least: int = 5) -> dict:
    """The rewards in which the network, told the key card, would have chosen otherwise, by the card taken and by the card passed over: how often,
    and by how many points the other choice was better on average. "a run": the same summed over a run."""
    taken, passed, runs = {}, {}, {r["run"]: 0.0 for r in rows}
    for r in rows:
        if r["goal"] != r["mine"] and r["won"]:
            d, called = more(r, r["goal"], r["mine"]), [*r["cards"], ""]  # "": no card
            taken.setdefault(called[r["mine"]], []).append(d), passed.setdefault(called[r["goal"]], []).append(d)
            runs[r["run"]] += d

    def clear(groups):
        groups = {c: x for c, x in groups.items() if len(x) >= least}
        return sorted(([c, len(groups[c]), 100 * m, 100 * e] for c, (m, e) in (shrunk(groups) if groups else {}).items() if m > 2 * e), key=lambda o: -o[2])
    return {"rewards": len(rows), "other": sum(map(len, taken.values())), "a run": mean(list(runs.values())), "taken": clear(taken), "passed": clear(passed)}


def read(path: str) -> None:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [{**r, "won": {str(k): v for k, v in r["won"].items()}} for r in map(json.loads, f)]
    pct = lambda f, g: "{:+.1f} +-{:.1f}".format(*mean([f(r) for r in g], [r["run"] for r in g]))
    print(f"{len(rows)} card rewards of {len({r['run'] for r in rows})} runs; {sum(bool(wants(r)) for r in rows)} with the key card in the deck or on offer")
    for who in ("plain", "goal"):
        other = [r for r in rows if r[who] != r["mine"] and r["won"]]
        print(f"{who}: the network would choose otherwise in {len(other) / len(rows):.0%}; its choice wins {pct(lambda r: more(r, r[who], r['mine']), other)} points more often there")
        p = lambda r: r["p_" + who][r["mine"]]
        other.sort(key=p)
        for i in range(4) if len(other) > 19 else ():  # quarters, by the probability the network gave to the player's choice
            g = other[i * len(other) // 4:(i + 1) * len(other) // 4]
            print(f"    the player's choice had {p(g[0]):.1%} to {p(g[-1]):.1%}: {len(g)} rewards, {pct(lambda r: more(r, r[who], r['mine']), g)} points")
    kept = lambda r, a, b: float((won(r, a, False) * np.array(r["with"][str(a)]) - won(r, b, False) * np.array(r["with"][str(b)])).mean()) if a != b else 0.0
    for what, of in (("wins", lambda r, a, b: more(r, a, b, False)), ("wins with the key card in the deck", kept)):
        a_run = {r["run"]: 0.0 for r in rows}
        for r in rows:
            a_run[r["run"]] += of(r, r["goal"], r["mine"])
        print("summed over a run, the choices the network makes for the key card would have added {:+.1f} +-{:.1f} points of".format(*mean(list(a_run.values()))), what)
    # what the key card changes: the offers of a first copy, those of another copy, and rewards without it
    apart = [r for r in rows if r["plain"] != r["goal"] and r["won"]]
    parts = {"in all": apart, "first copy on offer": [r for r in apart if r["key"] in r["cards"] and not r["has"]], "another copy on offer": [r for r in apart if r["key"] in r["cards"] and r["has"]],
             "not on offer": [r for r in apart if r["key"] not in r["cards"]]}
    print(f"the key card changes the network's choice in {len(apart)} of {sum(bool(r['key']) for r in rows)} rewards. The choice made for it, in points of wins and of wins with the key card in the deck:")
    for name, g in parts.items():
        if len(g) > 1:
            print(f"    {name}, {len(g)}: {pct(lambda r: more(r, r['goal'], r['plain'], False), g)}, {pct(lambda r: kept(r, r['goal'], r['plain']), g)}")
    # how far each cheap sign follows the measured difference; two halves of the worlds tell how reliable that is itself
    a, b, p, v = [], [], [], []
    for r in rows:
        for j in r["won"]:
            if int(j) != r["mine"]:
                d = won(r, j) - won(r, r["mine"])
                a.append(d[::2].mean()), b.append(d[1::2].mean())
                p.append(np.log(r["p_goal"][int(j)] + 1e-3) - np.log(r["p_goal"][r["mine"]] + 1e-3)), v.append(np.mean(r["value"][j]) - np.mean(r["value"][str(r["mine"])]))
    if len(a) > 20:
        d, c = (np.array(a) + b) / 2, lambda x, y: np.corrcoef(x, y)[0, 1]
        full = max(2 * c(a, b) / (1 + c(a, b)), 1e-3)
        print(f"{len(a)} pairs of choices: true differences spread by {100 * max(np.cov(a, b)[0, 1], 0) ** 0.5:.1f} points; reliability of the measurement {full:.2f}")
        for name, x in (("log probability", p), ("value estimate", v)):
            print(f"    {name}: correlation {c(x, d):.2f} with the measured difference, {c(x, d) / full ** 0.5:.2f} without its noise")


TEXT = {"lang": "en", "title": "Habits over {runs} runs", "about": "Ironclad, Ascension {ascension}. Judged by the rules of the installed version.",
        "sum": "In {other} of {rewards} card rewards the agent would have chosen otherwise. Its choices would have added {d:.0f} points (±{e:.0f}) to the chance to win over a run.",
        "rooms": "Where the chance to win went", "way": "After the first floor the agent would have won {start:.0f}% of these runs. The player won {end:.0f}%.",
        "monster": "Monsters", "elite": "Elites", "boss": "Bosses", "event": "Events", "shop": "Shops", "rest_site": "Rest sites", "treasure": "Treasure rooms", "ancient": "Ancients",
        "rows": "{met} rooms", "change": "{change:+.0f} points a run (±{error:.0f})",
        "taken": "Cards taken too often", "passed": "Cards passed over too often", "fights": "Fights", "enemies": "Enemies with the largest difference", "none": "No card", "nothing": "Nothing clear.",
        "times": "{n} times", "points": "{d:.0f} points (±{e:.0f})", "met": "{met} fights", "lost": "HP lost {lost:.1f}, agent {agent:.1f} (±{e:.1f})", "died": "died {died} times, agent {agent_died:.1f}",
        "notes": ["Rooms: how much the chance to win rose or fell over all rooms of a kind, added up over a run. For a player who does as well as the agent these numbers are zero on average. "
                  "A room counts with everything in it, also the card taken after a fight.",
                  "Cards: only rewards in which the agent, told the key card, would have chosen otherwise are counted. The points are how much more often runs were won with the agent's choice. "
                  "A card is listed if this came up at least five times and the difference is more than twice its standard error. The largest of many uncertain numbers "
                  "are too large, so each of them is drawn toward the average of all cards.",
                  "Fights: the agent fought every fight from the same state before it. The number in brackets is the standard error of the difference in HP. With few fights the difference to a single enemy is uncertain."]}


def page(rooms: list[dict], cards: dict, foes: list[dict], runs: int, ascension: int, card, enemy, text: dict = TEXT) -> str:
    """The habits as one HTML page. *card*, *enemy*: an id -> what to call it."""
    import html
    esc, row = html.escape, lambda *cells: '<div class="habit">' + "".join(f"<span>{html.escape(c)}</span>" for c in cells) + "</div>"
    group = lambda name: f"<h2>{esc(text[name])}</h2>" + ("".join(row(card(c) if c else text["none"], text["times"].format(n=n), text["points"].format(d=d, e=e)) for c, n, d, e in cards[name]) or f"<p>{esc(text['nothing'])}</p>")
    line = lambda name, o: row(name, text["met"].format(**o), text["lost"].format(e=o["error"] / o["met"], **o) + (", " + text["died"].format(**o) if o["died"] or o["agent_died"] > 0.5 else ""))
    kinds = []
    for room in ("monster", "elite", "boss"):
        g = [o for o in foes if o["room"] == room]
        n = sum(o["met"] for o in g)
        if n:
            kinds.append(line(text[room], {"met": n, **{k: sum(o[k] * o["met"] for o in g) / n for k in ("lost", "agent")}, **{k: sum(o[k] for o in g) for k in ("died", "agent_died")}, "error": sum((o["error"] or 0) ** 2 for o in g) ** 0.5}))
    most = sorted((o for o in foes if o["met"] >= 5 and o["more"] > o["error"]), key=lambda o: -o["more"] / o["error"])[:6]
    title = text["title"].format(runs=runs)
    return (f'<!DOCTYPE html><html lang={text["lang"]}><meta charset=utf-8><meta name=viewport content="width=device-width"><title>{esc(title)}</title><style>{STYLE}'
            '.habit{display:grid;grid-template-columns:minmax(9em,16em) 9em 1fr;gap:12px;padding:7px 0;border-top:1px solid var(--line);font-variant-numeric:tabular-nums}.habit span:nth-child(2){color:var(--soft)}</style>'
            f'<h1>{esc(title)}</h1><p>{esc(text["sum"].format(d=cards["a run"][0], e=cards["a run"][1], **{k: cards[k] for k in ("other", "rewards")}))}</p><p class=soft>{esc(text["about"].format(ascension=ascension))}</p>'
            + (f'<h2>{esc(text["rooms"])}</h2><p>{esc(text["way"].format(start=rooms[0]["change"], end=sum(o["change"] for o in rooms)))}</p>' + "".join(row(text[o["room"]], text["rows"].format(**o), text["change"].format(**o)) for o in rooms[1:]) if rooms else "")
            + group("taken") + group("passed") + f'<h2>{esc(text["fights"])}</h2>' + "".join(kinds) + f'<h2>{esc(text["enemies"])}</h2>'
            + ("".join(line(enemy(o["enemy"]), o) for o in most) or f"<p>{esc(text['nothing'])}</p>")
            + "<ul>" + "".join(f"<li>{esc(n)}</li>" for n in text["notes"]) + "</ul></html>")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="*", default=[HISTORY], help=".run files or folders of them"), ap.add_argument("--ascension", type=int, default=10)
    ap.add_argument("--worlds", type=int, default=12, help="runs for each card compared"), ap.add_argument("--tries", type=int, default=12, help="runs after each floor and tries of each fight")
    ap.add_argument("--ckpt", default="models/ironclad_a10.pt"), ap.add_argument("--engines", type=int, default=44), ap.add_argument("--out", default="output/reviews"), ap.add_argument("--study"), ap.add_argument("--no-rooms", action="store_true", help="leave out the rooms, the longest part")
    a = ap.parse_args()
    if a.study:
        return read(a.study)
    from battle_log import _table
    import eval_rules as er
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("STS2_REUSE_RUNS", "500")
    er.at_home(os.getcwd())
    runs = [(os.path.splitext(os.path.basename(p))[0], r) for p, r in recorded(a.runs) if r["ascension"] == a.ascension and not r["was_abandoned"]]
    if not runs:
        raise SystemExit(f"No finished single-player Ironclad run at Ascension {a.ascension} found.")
    play = lambda jobs: er.on_gpu(a.ckpt, jobs, a.ascension, set(), a.engines, play_on) if a.engines else play_on(iter(jobs), a.ascension, set(), er.own_model(a.ckpt))
    runs, known = told(runs, a.ascension)
    foes, rooms, rows = weak_spots(runs, play, a.tries), [] if a.no_rooms else where(runs, play, a.tries), study(decisions(runs, known), a.worlds, play)
    os.makedirs(a.out, exist_ok=True)
    with gzip.open(os.path.join(a.out, "habits_cards.jsonl.gz"), "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
    cards, called = habits([{**r, "won": {str(k): v for k, v in r["won"].items()}, "with": {str(k): v for k, v in r["with"].items()}} for r in rows]), {k: _table(k) for k in ("cards", "encounters")}
    with open(os.path.join(a.out, "habits.json"), "w", encoding="utf-8") as f:
        json.dump({"runs": len(runs), "ascension": a.ascension, "rooms": rooms, "cards": cards, "enemies": foes}, f, indent=1)
    name = os.path.join(a.out, "habits.html")
    with open(name, "w", encoding="utf-8") as f:
        f.write(page(rooms, cards, foes, len(runs), a.ascension, lambda i: called["cards"].get(i + ".title", i), lambda i: called["encounters"].get(i + ".title", i)))
    print(os.path.abspath(name))


if __name__ == "__main__":
    main()
