"""Plays the same run in the headless engine and in the real game, and compares the whole state after every action.

The network decides from what the headless engine shows. Every command it gives goes to the real game as well: the mod
in real_game/ listens on this computer and carries it out on the game's own screens. Then both sides write out their
state as text lines (real_game/Fingerprint.cs). A line that only one side has is a rule the engine has wrong, or a fault
of the mod. The engine needs the fingerprint command (patches/, real_game/README.md).

    python scripts/real_game.py --launch --seeds 777 778    starts the game itself: without Steam, with its own data folder
    python scripts/real_game.py --launch --seeds 1002160:RUPTURE --pace 2    a run around a key card, slow and with captions
    python scripts/real_game.py --seeds 777                 the game runs already
    python scripts/real_game.py --fake --seeds 777          a second engine in the game's place, to test this script
"""

from __future__ import annotations

import argparse
import difflib
import json
import logging
import math
import os
import shlex
import socket
import socketserver
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from sts2_env.game.client import GameClient, GameEngineError  # noqa: E402

PORT = 5127
MOD = "real_game"  # the mod's id: the name of its manifest, dll and folder
GAME_DIR = os.environ.get("STS2_GAME_DIR") or "C:/Program Files (x86)/Steam/steamapps/common/Slay the Spire 2"  # as setup_sts2_cli.sh


class Difference(Exception):
    """The two states are not the same."""


# ------------------------------------------------------------------ the two sides

class RealGame:
    """The line to the mod: a JSON object per command, a JSON object per answer."""

    def __init__(self, port: int = PORT, wait: float = 0, running=lambda: True):
        end = time.monotonic() + wait
        while True:
            try:
                self._sock = socket.create_connection(("127.0.0.1", port), timeout=5)
                break
            except OSError:
                if time.monotonic() > end or not running():
                    raise
                time.sleep(1)
        self._sock.settimeout(900)  # the mod itself gives up after two minutes on the game's clock, which a recording slows down
        self._lines = self._sock.makefile("rb")

    def request(self, cmd: dict) -> dict:
        self._sock.sendall(json.dumps(cmd).encode() + b"\n")
        line = self._lines.readline()
        if not line:
            raise ConnectionError("the game ended the connection")
        return json.loads(line)


def compare(engine: list[str], game: list[str]) -> list[str]:
    """The lines that only one side has, in order: "-" the engine's, "+" the game's."""
    if engine == game:
        return []
    return [x for x in difflib.unified_diff(engine, game, "engine", "game", n=0, lineterm="") if not x.startswith("@@")]


class Mirror(GameClient):
    """The env's engine client. A command that moves the run also goes to the real game, and the states are compared."""

    def __init__(self, game: RealGame, out: Path, **kw):
        super().__init__(**kw)
        self.game, self.out = game, out
        self.new_run("")

    def new_run(self, name: str) -> None:
        self.folder, self.actions, self.differences, self.late, self.floor = self.out / name, [], 0, 0, 0
        self.more: dict = {}  # what the next command tells the game only: the pace of the run, a caption
        (self.folder / "captions.txt").unlink(missing_ok=True)

    def request(self, cmd: dict) -> dict:
        answer = super().request(cmd)
        if cmd["cmd"] not in ("start_run", "action"):
            return answer
        more, self.more = self.more, {}
        if answer.get("type") != "error":
            self.actions.append(cmd)
            real = self.game.request({**cmd, **more})
            if real.get("frame") is not None:  # where to find the choice in a film (--write-movie)
                self.folder.mkdir(parents=True, exist_ok=True)
                with open(self.folder / "captions.txt", "a", encoding="utf-8", newline="\n") as f:
                    f.write(f"{real['frame']}\t{self.floor}\t{more['say']} {more['others']}\n")
            engine = super().request({"cmd": "fingerprint"})
            if "fingerprint" not in engine:
                raise SystemExit(f"The engine in STS2_CLI_DIR has no fingerprint command, scripts/setup_sts2_cli.sh builds one that has: {engine}")
            engine, game = engine["fingerprint"], self.state()
            if real.get("type") == "error":
                game = [f"error = {real.get('message')}", *game]
            elif game != engine:  # does the game still move? Then the mod answered too early, and no rule differs
                for _ in range(5):
                    time.sleep(1)
                    self.game.request({"cmd": "settle"})
                    game = self.state()
                    if game == engine:
                        self.late += 1
                        break
            if diff := compare(engine, game):
                self.differences += 1
                self.report(engine, game, diff)
                first = next((x for x in diff if x.startswith("+error = ")), diff[2])
                raise Difference(f"action {len(self.actions) - 1}, {json.dumps(cmd)}: {first}")
        return answer

    def state(self) -> list[str]:
        return self.game.request({"cmd": "fingerprint"}).get("fingerprint", [])

    def report(self, engine: list[str], game: list[str], diff: list[str]) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        n = len(self.actions) - 1  # start_run is number 0
        name = f"action{n:04d}"
        last = [f"{i}: {json.dumps(self.actions[i])}" for i in range(max(0, n - 4), n + 1)]
        for part, lines in (("engine", engine), ("game", game), ("diff", ["The last actions:", *last, "", *diff])):
            (self.folder / f"{name}_{part}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


# ------------------------------------------------------------------ in the game's place: a second engine

def fake_game(engine: GameClient, port: int = 0) -> socketserver.TCPServer:
    """Serves an engine by the mod's protocol (port 0: any free one, see server_address)."""
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            for line in self.rfile:
                cmd = json.loads(line)
                if cmd["cmd"] == "start_run":
                    engine.start()  # one process plays one run
                answer = {"type": "hello", "game": "a second engine"} if cmd["cmd"] == "hello" else engine.request(cmd)
                self.wfile.write(json.dumps(answer).encode() + b"\n")

    server = socketserver.TCPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


# ------------------------------------------------------------------ the real game

def write_settings(appdata: Path) -> None:
    """The settings a new data folder starts with: only this mod, no intro, a small window without sound, the fastest animations."""
    user = appdata / "SlayTheSpire2" / "default" / "1"  # what the game uses without Steam
    settings = {
        "schema_version": 8, "language": "eng", "skip_intro_logo": True, "seen_ea_disclaimer": True,
        "fullscreen": False, "window_size": {"X": 1280, "Y": 720}, "fps_limit": 500, "limit_fps_in_background": False,
        "vsync": "off", "msaa": 0, "volume_master": 0, "volume_bgm": 0, "volume_sfx": 0, "volume_ambience": 0,
        "mod_settings": {"mods_enabled": True, "mod_list": [{"id": MOD, "source": "mods_directory", "is_enabled": True}]},
    }
    prefs = {"schema_version": 2, "fast_mode": "instant", "screenshake": 0, "upload_data": False}
    for path, data in ((user / "settings.save", settings), (user / "modded/profile1/saves/prefs.save", prefs)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def launch(game_dir: Path, appdata: Path, port: int, more: list[str]) -> subprocess.Popen:
    """Starts the game without Steam (no achievements, cloud, statistics or Workshop mods) and with a data folder of its
    own, so that neither the player's saves nor the player's settings are read or written."""
    if not (game_dir / "mods" / MOD / f"{MOD}.dll").exists():
        raise SystemExit(f"The mod is not in {game_dir / 'mods' / MOD} (real_game/README.md).")
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            raise SystemExit(f"Port {port} is taken: is a game from an earlier call still open?")
    write_settings(appdata)
    return subprocess.Popen([str(game_dir / "SlayTheSpire2.exe"), "--force-steam=off", *more], cwd=game_dir,
                            env={**os.environ, "APPDATA": str(appdata), "STS2_REAL_GAME_PORT": str(port)})


# ------------------------------------------------------------------ the run

def caption(state: dict, legal: dict, actions, logits: list[float]) -> dict:
    """What the agent does next and how sure it is, and what else it thought of (as on the page of scripts/battle_log.py, but of
    moves that read the same, such as two equal cards, one is named: the agent chooses a single card, not a kind of card)."""
    from battle_log import label
    names = [label(state, legal[int(k)]).replace(" #C{Count}", "").replace("? (column", "unknown room (column") for k in actions]
    best = max(range(len(logits)), key=logits.__getitem__)  # of equal ones the first, as argmax
    weight = [math.exp(x - logits[best]) for x in logits]
    share = {}
    for name, w in zip(names, weight):
        share[name] = max(share.get(name, 0), w / sum(weight))
    order = [names[best]] + sorted((name for name in share if name != names[best]), key=lambda name: -share[name])[:2]
    words = [f"{name} {share[name]:.0%}" for name in order]
    while len("".join(words)) > 100 and len(words) > 1:  # one line of the picture
        words.pop()
    return {"say": words[0], "others": f"({', '.join(words[1:])})" if words[1:] else ""}


def play(model, env, seed: str, card: str = "", pace: float = 0) -> dict:
    """One run, the network's best move each time (as scripts/battle_log.py). ``card``: the key card."""
    import numpy as np
    from train_entity import collate
    mirror, start, info, stop = env._client, time.time(), {}, None
    mirror.new_run(f"{seed}_{card}" if card else seed)
    mirror.more = {"pace": pace}
    try:
        env.reset(options={"run_seed": seed, "commit": [card] if card else []})
        done = False
        while not done:
            mirror.floor = env.total_floor
            e = env.entities()
            if len(e["cand_action"]) == 0:
                action, mirror.more = int(np.flatnonzero(env.action_masks())[0]), {}
            else:
                logits = model(collate([e]))[0][0]
                action = int(e["cand_action"][int(logits.argmax())])
                if pace:
                    mirror.more = caption(env._state, env._legal(), e["cand_action"], logits.tolist())
            _, _, won, cut, info = env.step(action)
            done = won or cut
    except Difference as exc:
        stop = str(exc)
        mirror.close()
    return {"seed": seed, "card": card or None, "won": bool(info.get("player_won")), "floor": info.get("floor") or mirror.floor,
            "actions": len(mirror.actions) - 1, "differences": mirror.differences, "late": mirror.late,
            "minutes": round((time.time() - start) / 60, 1),
            "stopped": stop or info.get("engine_error") or ("no progress in a fight" if info.get("stalled") else None),
            "kinds": Counter(c["action"] for c in mirror.actions[1:])}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", required=True, metavar="SEED[:CARD]", help="with a key card (scripts/battle_log.py --cards) if one is named")
    p.add_argument("--pace", type=float, default=0, metavar="SECONDS",
                   help="for people who look on: normal animations, and this time before every action, half of it in fights, with a caption")
    p.add_argument("--ckpt", default="models/ironclad_a10.pt")
    p.add_argument("--ascension", type=int, default=10)
    p.add_argument("--rewards", default="configs/rewards_promise_clear.json", help="as the checkpoint was trained with")
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--out-dir", default="output/real_game", help="what differed, one folder per seed; runs.jsonl")
    p.add_argument("--fake", action="store_true", help="a second engine instead of the game")
    p.add_argument("--launch", action="store_true", help="start the game, and close it at the end")
    p.add_argument("--game-dir", default=GAME_DIR)
    p.add_argument("--game-args", default="", help='more arguments for the game, e.g. --game-args="--gpu-index 1"')
    a = p.parse_args()
    for k in ("STS2_TOKENS", "STS2_LEAN"):  # as battle_log.py: the decisions are the same without them
        os.environ.pop(k, None)
    runs = [s.partition(":")[::2] for s in a.seeds]
    if any(card for _, card in runs):
        from battle_log import find_card
        runs = [(seed, card and find_card(card)) for seed, card in runs]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = None
    if a.fake:
        a.port = fake_game(GameClient(timeout=60)).server_address[1]
    elif a.launch:
        started = launch(Path(a.game_dir), (out / "appdata").resolve(), a.port, shlex.split(a.game_args))
    game = None
    try:
        game = RealGame(a.port, wait=300 if a.launch else 0, running=lambda: started is None or started.poll() is None)
        print(f"the other side: {game.request({'cmd': 'hello'})}", flush=True)
        import torch
        from battle_log import make_env
        from train_entity import load
        logging.disable(logging.WARNING)
        torch.set_num_threads(1)
        model, env = load(a.ckpt).eval(), make_env(a)
        env._client, env.prefetch_reset = Mirror(game, out, timeout=60), False
        done = []
        with torch.no_grad():
            for seed, card in runs:
                r = play(model, env, seed, card, a.pace)
                done.append(r)
                with open(out / "runs.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(r) + "\n")
                print(f"seed {seed}{card and ' ' + card}: {'won' if r['won'] else 'not won'}, floor {r['floor']}, {r['actions']} actions, "
                      f"{r['differences']} differences, {r['minutes']} min" + (f", {r['late']} late answers" if r["late"] else "")
                      + (f"; stopped: {r['stopped']}" if r["stopped"] else ""), flush=True)
        env.close()
        print(f"{len(done)} runs, {sum(r['won'] for r in done)} won, {sum(r['actions'] for r in done)} actions, "
              f"{sum(r['differences'] for r in done)} differences")
    finally:
        if started is not None:  # only the game this script started
            try:
                if game is not None:
                    game.request({"cmd": "quit"})
            except (OSError, ValueError):
                pass  # gone before it could answer
            try:
                started.wait(30 if game is not None else 0)
            except subprocess.TimeoutExpired:
                started.kill()


if __name__ == "__main__":
    main()
