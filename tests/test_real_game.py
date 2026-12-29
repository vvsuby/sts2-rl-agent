"""scripts/real_game.py: the comparison and the protocol, with a stub on both sides (no engine, no game, no torch)."""

import socket
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import real_game  # noqa: E402


class Purse:
    """In an engine's place: a run whose whole state is its gold. ``behind``: so many fingerprints still show the old one."""

    def __init__(self):
        self.gold, self.shown, self.behind, self.fails, self.got = 0, 0, 0, False, []

    def start(self):
        pass

    def request(self, cmd):
        self.got.append(cmd)
        if cmd["cmd"] == "start_run":
            self.gold = 99
        elif cmd["cmd"] == "action":
            if cmd["args"]["gold"] > self.gold:
                return {"type": "error", "message": "not enough gold"}
            self.gold -= cmd["args"]["gold"]
            if self.fails:
                return {"type": "error", "message": "TimeoutException: nothing to decide"}
        elif cmd["cmd"] == "fingerprint":
            self.shown, self.behind = (self.shown, self.behind - 1) if self.behind else (self.gold, 0)
            return {"type": "fingerprint", "fingerprint": ["decision = shop", f"run.gold = {self.shown}"]}
        return {"type": "decision", "decision": "shop", "frame": 1234 if "say" in cmd else None}


@pytest.fixture
def sides(monkeypatch, tmp_path):
    engine, game = Purse(), Purse()
    monkeypatch.setattr(real_game.GameClient, "__init__", lambda self: None)
    monkeypatch.setattr(real_game.GameClient, "request", lambda self, cmd: engine.request(cmd))
    monkeypatch.setattr(real_game.time, "sleep", lambda s: None)
    server = real_game.fake_game(game)
    mirror = real_game.Mirror(real_game.RealGame(server.server_address[1]), tmp_path)
    mirror.new_run("777")
    mirror.request({"cmd": "start_run", "seed": "777"})
    yield mirror, engine, game
    mirror.game._sock.shutdown(socket.SHUT_RDWR)  # the server ends with its client
    server.shutdown()
    server.server_close()


def pay(gold):
    return {"cmd": "action", "action": "buy", "args": {"gold": gold}}


def test_compare_shows_only_what_one_side_has():
    assert real_game.compare(["a = 1", "b = 2"], ["a = 1", "b = 2"]) == []
    assert real_game.compare(["a = 1", "deck[] = x", "deck[] = x"], ["a = 1", "deck[] = x"])[2:] == ["-deck[] = x"]


def test_equal_runs_go_on_and_a_refused_action_stays_at_home(sides):
    mirror, engine, game = sides
    mirror.request(pay(9))
    assert mirror.request(pay(1000))["type"] == "error"  # the env then sends another one; the game must not see this
    assert (engine.gold, game.gold, len(mirror.actions), mirror.differences) == (90, 90, 2, 0)


def test_a_difference_is_reported_at_its_action(sides):
    mirror, _, game = sides
    mirror.request(pay(9))
    game.gold += 1
    with pytest.raises(real_game.Difference, match="action 2, .*-run.gold = 80"):
        mirror.request(pay(10))
    report = (mirror.folder / "action0002_diff.txt").read_text()
    assert "2: " in report and "-run.gold = 80\n+run.gold = 81\n" in report


def test_an_error_of_the_mod_is_a_difference(sides):
    mirror, _, game = sides
    game.fails = True
    with pytest.raises(real_game.Difference, match="nothing to decide"):
        mirror.request(pay(9))


def test_a_game_that_still_moves_is_no_difference(sides):
    mirror, _, game = sides
    mirror.request(pay(9))
    game.behind = 1
    mirror.request(pay(10))
    assert (mirror.differences, mirror.late) == (0, 1)


def test_a_caption_goes_to_the_game_only_and_once(sides):
    mirror, engine, game = sides
    said = {"say": "buy it 83%", "others": "(leave 17%)"}
    mirror.more, mirror.floor = said, 8
    mirror.request(pay(1))
    mirror.request(pay(2))
    assert [c for c in game.got if c["cmd"] == "action"] == [{**pay(1), **said}, pay(2)]
    assert [c for c in engine.got if c["cmd"] == "action"] == mirror.actions[1:] == [pay(1), pay(2)]
    assert (mirror.folder / "captions.txt").read_text() == "1234\t8\tbuy it 83% (leave 17%)\n"


def test_a_caption_names_the_move_and_the_next_best(monkeypatch):
    monkeypatch.setitem(sys.modules, "battle_log", types.SimpleNamespace(label=lambda state, cmd: state[cmd]))
    say = lambda state: real_game.caption(state, {7: "a", 8: "b", 9: "c"}, [7, 8, 9], [0.0, 2.0, 0.0])  # noqa: E731
    assert say({"a": "skip", "b": "take Rupture", "c": "take Anger"}) == {"say": "take Rupture 79%", "others": "(skip 11%, take Anger 11%)"}
    assert say({"a": "x" * 90, "b": "take Rupture", "c": "skip"}) == {"say": "take Rupture 79%", "others": ""}
    assert say({"a": "Strike", "b": "Strike", "c": "? (column 2)"}) == {"say": "Strike 79%", "others": "(unknown room (column 2) 11%)"}
