"""Fight every encounter on the engine and report what breaks.

Each encounter gets a fresh engine: start_run, the player at 999 HP, enter_room combat with that
encounter, then random legal plays (cards and potions before ending the turn) until the fight ends.
Reported per encounter: ok (the fight ended), engine error (with the game frame that threw),
stuck (no end within the step limit) or crash (the engine died or timed out).

    python scripts/audit_encounters.py [--encounters KAISER_CRAB_BOSS ...] [--workers 8] [--out audit.json]
"""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from audit_events import first_frame  # noqa: E402


def encounter_ids() -> list[str]:
    from sts2_env.game.client import find_cli_dir
    with open(find_cli_dir() / "localization_eng" / "encounters.json", encoding="utf-8") as f:
        keys = json.load(f)
    # names with no encounter model, and The Architect: the run's closing event, a 9,999 HP
    # dialogue fight its event ends (TheArchitect.WinRun), not a fight to win
    skip = {"DEPRECATED_ENCOUNTER", "FLYCONID_WEAK", "GENERIC", "NEOW", "NEOW_CHOICE", "OVERGROWTH_WILDLIFE",
            "THE_ARCHITECT_EVENT_ENCOUNTER"}
    return sorted({k.split(".")[0] for k in keys} - skip)


def run_case(case: tuple[str, int]) -> dict:
    logging.disable(logging.WARNING)
    from sts2_env.game.client import GameClient
    from sts2_env.game.env import legal_actions
    enc, max_steps = case
    rng = random.Random(enc)
    out = {"encounter": enc}
    c = GameClient()
    try:
        c.start()
        c.request({"cmd": "start_run", "character": "Ironclad", "seed": "7", "ascension": 10})
        c.request({"cmd": "set_player", "hp": 999, "max_hp": 999})
        s = c.request({"cmd": "enter_room", "type": "combat", "encounter": enc})
        if s.get("type") == "error":
            return out | {"result": "enter_failed", "message": s.get("message"), "where": first_frame(s)}
        out["enemies"] = [e.get("name") for e in s.get("enemies") or []]
        for step in range(max_steps):
            d = s.get("decision")
            if d not in ("combat_play", "card_select"):
                return out | {"result": "ok", "end": d, "steps": step}
            legal = [v for v in legal_actions(s).values() if "toggle" not in v]
            plays = [v for v in legal if v.get("action") != "end_turn"]
            if d == "card_select":
                n = max(int(s.get("min_select") or 0), 1)
                cmd = {"cmd": "action", "action": "select_cards", "args": {"indices": ",".join(map(str, range(n)))}}
            elif plays and rng.random() < 0.9:
                cmd = rng.choice(plays)
            else:
                cmd = next(v for v in legal if v.get("action") == "end_turn")
            s = c.request(cmd)
            if s.get("type") == "error":
                return out | {"result": "error", "message": s.get("message"), "where": first_frame(s),
                              "action": cmd.get("action"), "steps": step}
        return out | {"result": "stuck", "decision": s.get("decision"), "steps": max_steps}
    except Exception as exc:  # engine death, timeout
        return out | {"result": "crash", "message": repr(exc)}
    finally:
        c.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--encounters", nargs="*")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=1500)
    p.add_argument("--out")
    a = p.parse_args()
    encs = a.encounters or encounter_ids()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        results = pool.map(run_case, [(e, a.max_steps) for e in encs])
    print(f"{len(results)} encounters: " + ", ".join(f"{k} {v}" for k, v in Counter(r["result"] for r in results).items()))
    for r in results:
        if r["result"] != "ok":
            print(f"  {r['encounter']}: {r['result']} {r.get('message', '')[:140]} {r.get('where', '')} {r.get('decision', '')}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
