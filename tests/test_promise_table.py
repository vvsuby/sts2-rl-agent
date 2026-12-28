"""The new-card test (T4) of scripts/promise_table.py finds what was put into made-up runs."""
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("promise_table", ROOT / "scripts" / "promise_table.py")
table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(table)


def made_up(share, groups, new):
    """Every card is played in 10% of the fights without a promise, in 50% with one; a new card gains only *share* of that."""
    none = {s: {"won": 0, "floor": 1, "deck": [], "plays": {c: 1 for g in groups for c in g}, "fights": 10} for s in range(40)}
    runs, rng = {}, np.random.default_rng(1)
    for c in (c for g in groups for c in g):
        for s in range(40):
            p = 0.1 + 0.4 * (share if c in new else 1.0)
            runs[s, c, "own"] = {"won": 0, "floor": 1, "deck": [f"CARD.{c}"] * int(rng.random() < p), "plays": {c: int(rng.binomial(10, p))}, "fights": 10, "held_at": None}
    return runs, none


def test_new_cards_against_trained_ones(tmp_path, capsys):
    h = json.load(open(ROOT / "configs" / "promise_hold_out.json", encoding="utf-8"))
    assert len(h["held_out"]) == 16 and sum(map(len, h["groups"])) == 82
    for share in (1.0, 0.25):
        table.hold_out(*made_up(share, h["groups"], set(h["held_out"])), ROOT / "configs" / "promise_hold_out.json", 300)
        by_use = capsys.readouterr().out.splitlines()[0]
        ratio, low = float(by_use.split("ratio ")[1].split()[0]), float(by_use.split("as this in ")[1].split("%")[0])
        assert abs(ratio - share) < 0.15 and (low > 1 if share == 1 else low < 1), by_use
