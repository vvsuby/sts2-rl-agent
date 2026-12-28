"""Press every first-page option of every event on the engine and report what breaks.

Each (event, option) gets a fresh engine: start_run, enter_room event, choose the option,
then follow the event with the first legal choice (card selections take the first cards,
the Crystal Sphere digs the first hidden cell)
until it hands back the map. Reported per case: ok, engine error (with the game frame that
threw), no-op (the engine accepted the option and nothing changed), or stuck.

    python scripts/audit_events.py [--events AMALGAMATOR CRYSTAL_SPHERE] [--workers 8] [--out audit.json]
"""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def event_ids() -> list[str]:
    from sts2_env.game.client import find_cli_dir
    with open(find_cli_dir() / "localization_eng" / "events.json", encoding="utf-8") as f:
        keys = json.load(f)
    not_events = {"ERROR", "PROCEED", "MOCK_EVENT_MODEL"}  # localization entries without an event model
    return sorted({k.split(".")[0] for k in keys if k.endswith(".title") and k.count(".") == 1} - not_events)


def first_frame(resp: dict) -> str:
    """The innermost game frame of the engine's stack trace (where it threw)."""
    for line in (resp.get("stack_trace") or "").splitlines():
        line = line.strip()
        if line.startswith("at MegaCrit"):
            return line[3:].split(" in ")[0]
    return ""


def run_case(case: tuple[str, int | None]) -> dict:
    logging.disable(logging.WARNING)
    from sts2_env.game.client import GameClient
    from sts2_env.game.env import legal_actions
    event, option = case
    out = {"event": event, "option": option}
    c = GameClient()
    try:
        c.start()
        c.request({"cmd": "start_run", "character": "Ironclad", "seed": "7", "ascension": 10})
        s = c.request({"cmd": "enter_room", "type": "event", "event": event})
        if s.get("type") == "error":
            return out | {"result": "enter_failed", "message": s.get("message")}
        if option is None:  # list the options only
            return out | {"result": "options", "options": [o.get("title") for o in s.get("options") or []],
                          "locked": [bool(o.get("is_locked")) for o in s.get("options") or []],
                          "decision": s.get("decision")}
        path = []
        cmd = {"cmd": "action", "action": "choose_option", "args": {"option_index": option}}
        for _ in range(30):
            before = s
            s = c.request(cmd)
            path.append(cmd.get("action"))
            if s.get("type") == "error":
                return out | {"result": "error", "message": s.get("message"), "where": first_frame(s), "path": path}
            if cmd.get("action") == "choose_option" and s.get("decision") == before.get("decision") == "event_choice" \
                    and all(s.get(k) == before.get(k) for k in ("options", "player")):
                return out | {"result": "no_op", "path": path, "title": (before.get("options") or [{}])[0].get("title")}
            d = s.get("decision")
            if d not in ("event_choice", "card_select", "card_reward", "bundle_select", "crystal_sphere", "potion_reward", "rewards", "unknown"):
                return out | {"result": "ok", "end": d, "path": path}
            if d == "card_select":
                n = max(int(s.get("min_select") or 0), 1)
                cmd = {"cmd": "action", "action": "select_cards", "args": {"indices": ",".join(map(str, range(n)))}}
            else:
                legal = [v for v in legal_actions(s).values() if "toggle" not in v]
                cmd = legal[0] if legal else {"cmd": "action", "action": "proceed"}
        return out | {"result": "stuck", "path": path, "decision": s.get("decision")}
    except Exception as exc:  # engine death, timeout
        return out | {"result": "crash", "message": repr(exc)}
    finally:
        c.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--events", nargs="*")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out")
    a = p.parse_args()
    events = a.events or event_ids()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        listing = pool.map(run_case, [(e, None) for e in events])
        # a locked option is greyed out in the game: the player cannot pick it
        cases = [(r["event"], k) for r in listing if r["result"] == "options"
                 for k in range(len(r["options"])) if not r["locked"][k]]
        results = pool.map(run_case, cases)
    titles = {r["event"]: r.get("options") for r in listing}
    for r in results:
        r["title"] = (titles.get(r["event"]) or [None] * (r["option"] + 1))[r["option"]]
    locked = sum(sum(r["locked"]) for r in listing if r["result"] == "options")
    bad = [r for r in results if r["result"] != "ok"] + [r for r in listing if r["result"] != "options"]
    print(f"{len(events)} events, {len(results)} options ({locked} locked skipped): " + ", ".join(f"{k} {v}" for k, v in Counter(r["result"] for r in results).items()))
    for r in bad:
        print(f"  {r['event']}[{r['option']}] {r.get('title')}: {r['result']} {r.get('message', '')[:120]} {r.get('where', '')}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"listing": listing, "results": results}, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
