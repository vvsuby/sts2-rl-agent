"""scripts/promise_table.py finds what was put into made-up runs; scripts/eval_promise.py goes on behind a power cut."""
import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HOLD_OUT = ROOT / "configs" / "promise_hold_out.json"


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


table = script("promise_table")


def made_up(share, groups, new, gain=lambda c: 0.4, rng=1):
    """Every card is played in 10% of the fights without a promise, in *gain* more with one; a new card gains only *share* of that."""
    none = {s: {"won": 0, "floor": 1, "deck": [], "plays": {c: 1 for g in groups for c in g}, "fights": 10} for s in range(40)}
    runs, rng = {}, np.random.default_rng(rng)
    for c in (c for g in groups for c in g):
        for s in range(40):
            p = 0.1 + gain(c) * (share if c in new else 1.0)
            runs[s, c, "own"] = {"won": 0, "floor": 1, "deck": [f"CARD.{c}"] * int(rng.random() < p), "plays": {c: int(rng.binomial(10, p))}, "fights": 10, "held_at": None}
    return runs, none


def test_new_cards_against_trained_ones(capsys):
    h = json.load(open(HOLD_OUT, encoding="utf-8"))
    assert len(h["held_out"]) == 16 and sum(map(len, h["groups"])) == 82
    for share in (1.0, 0.25):
        table.hold_out(*made_up(share, h["groups"], set(h["held_out"])), HOLD_OUT, 300)
        by_use = capsys.readouterr().out.splitlines()[0]
        ratio, low = float(by_use.split("ratio ")[1].split()[0]), float(by_use.split("as this in ")[1].split("%")[0])
        assert abs(ratio - share) < 0.15 and (low > 1 if share == 1 else low < 1), by_use


def test_new_cards_that_a_promise_helps_more_by_themselves(capsys):
    """The 16 cards happen to be those whose use a promise raises most: read alone, a mark half understood looks well understood; against the final network it does not."""
    h = json.load(open(HOLD_OUT, encoding="utf-8"))
    gain = lambda c: 0.5 if c in h["held_out"] else 0.25
    pupil, final = made_up(0.5, h["groups"], set(h["held_out"]), gain), made_up(1.0, h["groups"], set(), gain, rng=2)
    alone, _ = table.hold_out(*pupil, HOLD_OUT, 300)
    fair, half_or_less = table.hold_out(*pupil, HOLD_OUT, 300, final)
    assert alone > 0.8 and abs(fair - 0.5) < 0.1 and half_or_less > 0.05
    unknown = pupil[0], {s: r | {"plays": None} for s, r in pupil[1].items()}
    capsys.readouterr()
    table.hold_out(*unknown, HOLD_OUT, 50)
    assert "by use: not known" in capsys.readouterr().out


def test_decks_that_hold_what_goes_with_the_promised_card(capsys):
    deck = lambda s, share: ["CARD.A+", *(["CARD.B"] if s % 10 < share else []), "CARD.C"]
    runs = {(s, "A", "own"): {"won": 1, "deck": deck(s, 8)} for s in range(100)} | {(s, "D", "own"): {"won": 1, "deck": ["CARD.D"]} for s in range(100)}
    none = {s: {"won": 0, "deck": deck(s, 2)} for s in range(200)}
    out = table.partners(runs, none, {"A": {"B": 0.5, "R:C": 1.0}, "D": {"B": 1.0}})  # D is in no deck without a promise
    assert list(out) == ["A"] and np.allclose(out["A"], [(100, 80, 0.8, 100), (200, 20, 0.2, 0)])
    assert "+0.60 [+0.50, +0.70]" in capsys.readouterr().out
    # the same runs under two conditions: three seeds, one of them with two cards; a deck without the card is left out
    held = lambda card, cond, *deck, relics=(): {"card": card, "cond": cond, "deck": ["CARD." + c for c in deck], "relic_names": relics}
    runs = {(1, "A", "own"): held("A", "own", "A", "B", "B"), (1, "A", "off"): held("A", "off", "A", "B"), (1, "E", "own"): held("E", "own", "E"), (1, "E", "off"): held("E", "off", "E"),
            (2, "A", "own"): held("A", "own", "A+", relics=["RELIC.C"]), (2, "A", "off"): held("A", "off", "A"), (3, "A", "own"): held("A", "own", "A", "B"), (3, "A", "off"): held("A", "off", "B")}
    n, more, error = table.beside(runs, {"A": {"B": 0.5, "R:C": 1.0}, "E": {"B": 1.0}})["off"]
    assert n == 3 and np.allclose([more, error], [2 / 3, (2 / 9) ** 0.5 / 3])


def test_shared_errors_and_sure_costs():
    assert table.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005}) == {"d": 0.02, "a": 0.03, "c": 0.06, "b": 0.06}
    shrunk, sure = table.costly({"DEAR": (-8.0, 1.0), "FREE": (0.0, 1.0), "LUCK": (-1.5, 1.0), "GOOD": (3.0, 1.0), "NEVER": (0.0, 0.0)})
    assert sure == ["DEAR"] and -8 < shrunk["DEAR"] < -7 and abs(shrunk["NEVER"]) < 1e-6


def test_the_pair_that_steers_best():
    at = lambda use, wins: {"use": np.array([use]), "wins": np.array([wins])}
    m = {"own": at(15.0, -1.5), "steer:4:0": at(12.0, -1.0), "steer:4:1": at(14.0, -2.5), "steer:8:1": at(18.0, -2.0), "steer:16:1": at(20.0, -1.8)}
    assert table.pair(m) == ("steer:4:0", "steer:16:1") and abs(table.line(m, "steer:4:0", "steer:16:1")[0] + 1.3) < 1e-9
    assert table.pair({**m, "own": at(11.0, 0.0)}) is None


def test_the_last_word(tmp_path, capsys, monkeypatch):
    """All of it from files, as after A-test: 82 cards, own keeps 80% and costs 2 points, on keeps all and costs 10, off is played less; the pupil's new cards answer as well as the others."""
    h, rng = json.load(open(HOLD_OUT, encoding="utf-8")), np.random.default_rng(3)
    cards, how = [c for g in h["groups"] for c in g], {"own": (0.8, 0.5, 2), "on": (1.0, 0.5, 10), "off": (1.0, 0.3, 10), "steer:4:0": (0.5, 0.3, 5), "steer:8:1": (0.9, 0.6, 9)}

    def write(name, conds, seeds):
        with gzip.open(tmp_path / name, "wt", encoding="utf-8") as f:
            for s in range(seeds):
                w = rng.random()
                row = lambda card, cond, held, use, p: f.write(json.dumps({"seed": s, "card": card, "cond": cond, "won": int(w < p), "floor": 9, "err": None, "fights": 10, "offers": [], "held_at": 3 if held else None,
                                                                           "deck": [card] * int(held), "plays": {card: int(rng.binomial(10, use))} if held else {}}) + "\n")
                row("", "none", False, 0, 0.6)
                for c in cards:
                    can, u = rng.random() < 0.5, rng.random()
                    for cond in conds:
                        keep, use, lose = how[cond]
                        row(c, cond, can and u < keep, use, 0.6 - lose / 100 * (can and u < keep))
    write("test.gz", list(how), 60), write("pupil.gz", ["own"], 40), write("dev.gz", ["own"], 40)
    monkeypatch.setattr("sys.argv", ["promise_table.py", str(tmp_path / "test.gz"), "--curve", "steer:4:0,steer:8:1", "--hold-out", str(HOLD_OUT), "--tests", str(tmp_path / "pupil.gz"), "--against", str(tmp_path / "dev.gz"), "--draws", "300"])
    table.main()
    out = capsys.readouterr().out
    assert all(f"{t} holds" in out for t in ("T2", "T3", "T4", "T5")) and "82 of 82 cards are kept" in out and "at most 3" in out and "T1: the cost of own less" in out, out


def test_a_cut_file_goes_on(tmp_path):
    there, path = script("eval_promise").there, tmp_path / "runs.jsonl.gz"
    assert there(str(path)) == []
    lines = lambda a, b: "".join(json.dumps({"seed": i, "x": "y" * (i % 50)}) + "\n" for i in range(a, b)).encode()
    first, second = gzip.compress(lines(0, 5000)), gzip.compress(lines(5000, 10000))
    path.write_bytes(first + second)
    assert len(there(str(path))) == 10000 and path.read_bytes() == first + second  # a whole file is left alone
    for cut in (1, 5, len(second) // 2, len(second) - 3):
        path.write_bytes(first + second[:cut])
        rows = there(str(path))
        assert 4500 < len(rows) < 10001 and [r["seed"] for r in rows] == list(range(len(rows)))
        with gzip.open(path, "at", encoding="utf-8") as f:
            f.write('{"seed": -1}\n')
        assert len(there(str(path))) == len(rows) + 1
