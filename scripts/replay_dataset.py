"""Behaviour-cloning samples for the token policy from verified replays.

Each replay is rebuilt on the engine (replay_to_bc.replay_run); every player
decision becomes one sample: the entity view (sts2_env.game.entities) and the
index of the player's action among the legal candidates.  A multi-card
selection becomes one toggle per card plus the confirm, as the environment
plays it.  A replay that diverges keeps the samples up to its last map move
before the divergence (each map move checks the HP still matches).

    python scripts/replay_dataset.py data/replays/*.ndjson --out data/bc_human.pt
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_to_bc as rb  # noqa: E402

from sts2_env.game.entities import encode_entities  # noqa: E402
from sts2_env.game.env import AGENT_DECISIONS, legal_actions  # noqa: E402


def samples(ev: list[dict], name: str, stats: Counter) -> list[dict]:
    asc, char = ev[0]["ascension"], ev[0]["character"]
    out: list[dict] = []
    last_map = 0

    def add(s, selected, want):
        legal = legal_actions(s, selected)
        a = next((k for k, v in legal.items() if v == want), None)
        if a is None:  # masked (e.g. a pointless move) or beyond the layout
            stats[f"unmapped {s.get('decision')}:{want.get('action', 'toggle')}"] += 1
            return
        e = encode_entities(s, legal, selected, asc)
        e["label"] = int(list(e["cand_action"]).index(a))
        e["replay"], e["character"], e["decision"] = name, char, s.get("decision")
        out.append(e)

    def on_step(s, cmd):
        nonlocal last_map
        if cmd.get("cmd") != "action" or s.get("decision") not in AGENT_DECISIONS:
            return
        if cmd["action"] == "select_map_node":
            last_map = len(out)
        if s["decision"] == "card_select" and int(s.get("max_select") or 1) > 1 and cmd["action"] == "select_cards":
            picks = [int(x) for x in str(cmd["args"]["indices"]).split(",") if x != ""]
            for k in range(len(picks)):
                add(s, frozenset(picks[:k]), {"toggle": picks[k]})
            add(s, frozenset(picks), {"cmd": "action", "action": "select_cards",
                                      "args": {"indices": ",".join(map(str, sorted(picks)))}})
        else:
            add(s, frozenset(), cmd)

    _, err = rb.replay_run(ev, on_step=on_step)
    stats["complete" if err is None else "diverged"] += 1
    return out if err is None else out[:last_map]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("replays", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data, stats = [], Counter()
    for path in a.replays:
        ev, retries = rb.drop_retries(rb.load(path))
        why = rb.reject_reason(ev)
        if why:
            stats[f"skip: {why}"] += 1
            continue
        got = samples(ev, Path(path).stem, stats)
        print(f"{Path(path).name}: {len(got)} samples (retries dropped: {retries})", flush=True)
        data += got
    torch.save(data, a.out)
    print(f"{len(data)} samples -> {a.out}; {dict(stats)}")


if __name__ == "__main__":
    main()
