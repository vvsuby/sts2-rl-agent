"""List and download Slay the Spire 2 run replays from Spire Codex (https://spire-codex.com).

Replays are recorded by players with the Spire Codex mod and shared publicly.
Player tokens are hashed on arrival and never stored; the raw files stay out
of git (see .gitignore) and can be fetched again with this script.

    python scripts/codex_replays.py list v0.111.1 data/replays/list_v0.111.1.json
    python scripts/codex_replays.py fetch data/replays/list_v0.111.1.json data/replays/v0.111.1 --ascension 10 --wins
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import urllib.request

API = "https://spire-codex.com/api"
HEADERS = {"User-Agent": "sts2-research-probe/0.1"}
VANILLA = {"IRONCLAD", "SILENT", "DEFECT", "NECROBINDER", "REGENT"}


def get(url: str, timeout: float = 120) -> bytes:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=timeout) as r:
                return r.read()
        except Exception as exc:  # network hiccup or rate limit: back off
            print(f"  retry {attempt + 1}: {str(exc)[:80]}", flush=True)
            time.sleep(20 * (attempt + 1))
    raise RuntimeError(f"gave up on {url}")


def cmd_list(a) -> None:
    rows, page = [], 1
    while page <= a.max_pages:
        j = json.loads(get(f"{API}/replays?build_id={a.build}&limit=50&page={page}"))
        if not j.get("runs"):
            break
        for r in j["runs"]:
            tok = r.get("player_token") or ""
            rows.append({"hash": r["run_hash"], "uploader": hashlib.sha256(tok.encode()).hexdigest()[:10] if tok else None,
                         "character": r.get("character"), "ascension": r.get("ascension"), "win": r.get("win"),
                         "abandoned": r.get("was_abandoned"), "mode": r.get("game_mode"), "floors": r.get("floors_reached"),
                         "run_time": r.get("run_time"), "build": r.get("build_id"), "players": r.get("player_count")})
        page += 1
        time.sleep(a.sleep)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rows, f)
    print(f"{a.build}: {page - 1} pages, {len(rows)} replays -> {a.out}")


def cmd_fetch(a) -> None:
    with open(a.list, encoding="utf-8") as f:
        rows = json.load(f)
    pick = [r for r in rows
            if r["character"] in VANILLA and r["mode"] == "standard" and (r["players"] or 1) == 1
            and (a.ascension is None or r["ascension"] == a.ascension) and (not a.wins or r["win"])]
    pick = pick[:a.limit] if a.limit else pick
    os.makedirs(a.out, exist_ok=True)
    got = 0
    for r in pick:
        path = os.path.join(a.out, f"{r['build']}_{r['hash']}.ndjson")
        if os.path.exists(path):
            continue
        data = get(f"{API}/runs/{r['hash']}/replay", timeout=300)
        with open(path, "wb") as f:
            f.write(data)
        got += 1
        print(f"  {got}/{len(pick)} {os.path.basename(path)} {len(data) // 1024} KB", flush=True)
        time.sleep(a.sleep)
    print(f"fetched {got}, {len(pick)} selected")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list", help="page through the public replay list of one build")
    p.add_argument("build")
    p.add_argument("out")
    p.add_argument("--max-pages", type=int, default=400)
    p.add_argument("--sleep", type=float, default=1.5)
    p = sub.add_parser("fetch", help="download the replays a list selects")
    p.add_argument("list")
    p.add_argument("out")
    p.add_argument("--ascension", type=int)
    p.add_argument("--wins", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--sleep", type=float, default=1.5)
    a = ap.parse_args()
    {"list": cmd_list, "fetch": cmd_fetch}[a.cmd](a)


if __name__ == "__main__":
    main()
