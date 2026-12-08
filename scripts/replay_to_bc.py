"""Turn a Spire Codex run replay into behaviour-cloning steps on the game engine.

The run is restarted from the replay's seed and acts, and each choice the player
made is sent through STS2GameEnv; every (observation, action mask, action) on
the way is one BC sample.  Replaying stops at the first point where the engine
does not offer what the player saw (a card not in hand, a different shop, HP or
gold off at a map choice), so only states the game really reached are kept.

    python scripts/replay_to_bc.py replay.ndjson [...] --out data/bc_human
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sts2_env.game.client import GameClient, GameEngineError  # noqa: E402
from sts2_env.game.env import AGENT_DECISIONS  # noqa: E402

VANILLA = {"IRONCLAD", "SILENT", "DEFECT", "NECROBINDER", "REGENT"}


def load(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def reject_reason(ev: list[dict]) -> str | None:
    """Why this replay cannot be trusted as plain expert play, or None."""
    h = ev[0]
    if h.get("t") != "header":
        return "no header"
    if h.get("character") not in VANILLA:
        return "modded character"
    if h.get("game_mode") != "standard" or h.get("modifiers"):
        return "not a standard run"
    if (h.get("player_count") or 1) > 1:
        return "multiplayer"
    if any(m.get("affects_gameplay") for m in h.get("mods") or []):
        return "gameplay mod"
    if h.get("full_console") or any(e["t"] == "console" for e in ev):
        return "console"
    return None  # reloads: replay_run drops the thrown-away attempts (drop_retries)


def drop_retries(ev: list[dict]) -> tuple[list[dict], int]:
    """(events without the attempts a reload threw away, number dropped). A reload (resume / remap)
    restarts the room it left from the same RNG state, so only the last attempt counts."""
    out: list[dict] = []
    skip_to, dropped = -1, 0
    for i, e in enumerate(ev):
        if i < skip_to:
            continue
        if e["t"] in ("resume", "remap"):
            j = next((j for j in range(i + 1, len(ev)) if ev[j]["t"] == "room"), len(ev))
            if j < len(ev):
                key = (ev[j].get("floor"), ev[j].get("coord"))
                k = next((k for k in range(len(out) - 1, -1, -1) if out[k]["t"] == "room"
                          and (out[k].get("floor"), out[k].get("coord")) == key), None)
                if k is not None:
                    del out[k:]
                    dropped += 1
            skip_to = j
            continue
        out.append(e)
    return out, dropped


def player_actions(ev: list[dict]) -> list[tuple]:
    """The player's choices in order; each tuple ends with its event index."""
    out: list[tuple] = []
    foes: dict[int, list] = {}  # cid -> [id, max_hp, alive], in combat order
    in_shop = False
    last_coord = None
    last_exit = 0  # HP is compared before the effects of entering the next room
    held: list[str] = []  # potions the player holds
    in_fight = False
    hand: dict[int, str] = {}  # card instance -> id, in hand order: tells copies apart (cost can differ)
    by_s = {x.get("s"): x for x in ev}  # purchase_id is a sequence number, not a list index

    def rank(c):
        """Which copy of its card *c* is, in hand order (None: not known to be in hand)."""
        return [k for k, v in hand.items() if v == hand[c]].index(c) if c in hand else None

    def target(cid):
        """(enemy slot or None, [(id, max_hp)] of the living enemies right now)."""
        alive = [(c, f) for c, f in foes.items() if f[2]]
        idx = next((k for k, (c, _) in enumerate(alive) if c == cid), None) if cid is not None else None
        return idx, [(f[0], f[1]) for _, f in alive]

    for i, e in enumerate(ev):
        t, dt = e["t"], e.get("decision_type")
        if t == "combat_start":
            foes = {x["cid"]: [x["id"], x.get("max_hp"), True] for x in sorted(e.get("enemies") or [], key=lambda x: x["i"])}
        elif t == "spawn" and e.get("side") == "enemy":
            foes[e["cid"]] = [e["id"], e.get("max_hp"), True]
        elif t == "death" and e.get("tgt_cid") in foes:
            foes[e["tgt_cid"]][2] = False
        elif t in ("max_hp", "hp") and e.get("dst_cid") in foes:  # e.g. Waterfall Giant rises after "death"
            f = foes[e["dst_cid"]]
            f[1] = e.get("max_hp", f[1])
            f[2] = f[2] or (e.get("hp") or 0) > 0
        elif t == "outcome" and dt == "event" and e.get("outcome") == "chosen":
            out.append(("event", e.get("option_id"), e.get("option_index"), i))
        elif t == "act":
            last_coord = None
        elif t == "room_exit":
            last_exit = i
        if t == "room":  # map moves come from room entries: single-path moves have no decision
            # Act 1 starts inside Neow; later acts' ancients are picked on the map.
            if (e.get("point_type") != "ancient" or e.get("act", 1) > 1) and e.get("coord") != last_coord:
                out.append(("map", e["coord"], last_exit))
            last_coord = e.get("coord")
        elif t == "acquire" and e.get("source") == "reward" and "option_index" in e:
            out.append(("reward", e["id"], i))
        elif t == "outcome" and dt == "card_reward" and e.get("outcome") == "skip":
            out.append(("reward_skip", i))
        elif t == "decision" and dt == "deck_select_remove" and in_shop:
            out.append(("remove", i))
        elif t == "pick" and not (not e["cards"] and _reopened(ev, i)):
            # Which copy: deck picks by option order, hand picks by hand order.
            opts = next((x.get("options") or [] for x in reversed(ev[:i]) if x["t"] == "decision"
                         and x.get("decision_id") == e["decision_id"]), []) if "decision_id" in e else []
            out.append(("select", [(c["id"], c.get("up", 0),
                                    [o.get("option_id") for o in opts[:c["option_index"]]].count(c["id"])
                                    if opts and "option_index" in c else rank(c.get("c"))) for c in e["cards"]], i))
        elif t == "decision" and dt == "rest":  # the "rest" event is logged after a smith's pick
            done = next((x for x in ev[i:] if x["t"] == "rest" and x.get("decision_id") == e.get("decision_id")), None)
            if done:
                out.append(("rest", done["option"], i))
        elif t == "outcome" and dt in ("treasure", "relic_reward"):
            out.append((dt, e.get("option_id"), e.get("outcome"), i))
        elif t == "shop":
            in_shop = True
        elif t == "buy_start" and e.get("kind") != "removal_service":
            # Newer replays log the buy after picks it triggers (Royal Stamp): emit it here.
            if any(x["t"] == "buy" and x.get("purchase_id") == e["s"] for x in ev[i:]):
                out.append(("buy", e["kind"], e["id"], i))
        elif t == "buy" and e.get("kind") != "removal_service" and by_s.get(e.get("purchase_id"), e)["t"] != "buy_start":
            out.append(("buy", e["kind"], e["id"], i))  # removal: see deck_select_remove
        elif t == "room_exit" and in_shop:
            in_shop = False
            out.append(("leave", i))
        elif t == "room_exit" and e.get("kind") == "restsite":  # leaving with options left (Miniature Tent)
            out.append(("rest_leave", i))
        elif t == "play" and not e.get("auto") and e.get("play_index", 0) == 0:
            out.append(("play", e["id"], e.get("up", 0), rank(e["c"]), *target(e.get("target_cid")), i))
        elif t == "end_turn" and e.get("side") == "player":
            out.append(("end_turn", i))
        elif t == "potion_start":
            out.append(("potion", e["id"], *target(e.get("target_cid")), i))
        # Potions: the engine drops a reward potion when slots are full, where the player
        # discards one first and takes it. A sync step after each drop / out-of-fight gain
        # makes the engine hold what the player held.
        in_fight = (in_fight or t == "combat_start") and t != "combat_end"
        if t in ("combat_start", "combat_end"):
            hand.clear()
        elif t in ("play", "discard", "exhaust"):
            hand.pop(e["c"], None)
        elif t == "flush":
            for c in e.get("flushed_c") or []:
                hand.pop(c, None)
        elif t == "draw" or (t == "generate" and _to_hand(ev, i)):
            hand.pop(e["c"], None)
            hand[e["c"]] = e["id"]
        if t in ("potion_used", "potion_dropped") and e.get("id") in held:
            held.remove(e["id"])
        if t == "potion_got":
            held.append(e["id"])
        if t == "potion_dropped" or (t == "potion_got" and not in_fight):
            out.append(("potion_sync", tuple(held), i))
    return out


def _to_hand(ev: list[dict], i: int) -> bool:
    """Generated card *i* went to the hand: it leaves play before anyone draws it."""
    c = ev[i]["c"]
    nxt = next((x for x in ev[i + 1:] if x.get("c") == c or c in (x.get("flushed_c") or []) + (x.get("retained_c") or [])
                or x["t"] == "combat_end"), {})
    return nxt.get("t") in ("play", "discard", "exhaust", "flush")


def _reopened(ev: list[dict], i: int) -> bool:
    """Pick *i* is a cancel and the player opened the same choice again (e.g. a card removal reward)."""
    prev = next((x for x in reversed(ev[:i]) if x["t"] == "decision"), {})
    nxt = next((x for x in ev[i + 1:] if x["t"] in ("decision", "room_exit")), {})
    return nxt.get("t") == "decision" and nxt.get("decision_type") == prev.get("decision_type")


def _bare(card_id: str | None) -> str:
    return (card_id or "").split(".", 1)[-1]


class Diverged(Exception):
    pass


def replay_run(ev: list[dict], client: GameClient | None = None, verbose: bool = False,
               on_step=None) -> tuple[list[dict], str | None]:
    """Replay *ev* on the engine; return (commands sent, divergence reason or None).

    The commands, with the replay's seed and acts, rebuild every state the
    player saw: training code replays them to make observations in any layout.
    """
    ev = drop_retries(ev)[0]
    h = ev[0]
    acts = [e["name"] for e in ev if e["t"] == "act"][:3]
    own = client is None
    client = client or GameClient()
    client.start()
    sent: list[dict] = []
    todo = player_actions(ev)
    k, s, last_end = 0, {}, None
    fights = iter(e for e in ev if e["t"] == "combat_start")  # for -v RNG drift check
    try:
        start = {"cmd": "start_run", "character": h["character"].title(),
                 "seed": h["seed"], "ascension": h["ascension"], "acts": acts}
        if h.get("unlock_state"):  # pools depend on it; older replays lack it (= all unlocked)
            start["unlock"] = h["unlock_state"]
        s = _resolve(client, client.request(start))
        while s.get("decision") != "game_over":
            if k >= len(todo):
                return sent, None  # player left the run here (e.g. after the act 3 boss)
            k += 1
            if s.get("decision") == "card_reward" and todo[k - 1][0] not in ("reward", "reward_skip", "potion_sync"):
                # Taken later (e.g. after a card removal reward): do it now, the order does not matter.
                j = next((j for j in range(k, len(todo)) if todo[j][0] in ("reward", "reward_skip", "map")), None)
                if j is not None and todo[j][0] != "map":
                    todo.insert(k - 1, todo.pop(j))
            if s.get("decision") == "card_reward" and todo[k - 1][0] not in ("reward", "reward_skip", "potion_sync"):
                k -= 1  # the player left this card reward untaken
                cmd = {"cmd": "action", "action": "skip_card_reward"}
            elif s.get("decision") == "combat_play" and todo[k - 1][0] not in ("play", "potion", "end_turn", "select", "potion_sync"):
                # A fight that ends during end-of-turn effects logs no end_turn: end it here.
                if sent and sent[-1].get("action") == "end_turn" and s is last_end:
                    raise Diverged(f"fight still on after end_turn, replay moved on to {todo[k - 1][0]}")
                k -= 1
                cmd, last_end = {"cmd": "action", "action": "end_turn"}, s
            else:
                cmd = _translate(s.get("decision"), s, todo[k - 1], ev)
            if verbose > 1:
                print(f"    {k - 1} {s.get('decision')} {str(todo[k - 1])[:90]} -> {cmd and cmd.get('action')} {cmd and cmd.get('args')}")
            if cmd is None:  # replay step the engine did by itself (e.g. auto-taken relic)
                continue
            if on_step:
                on_step(s, cmd)  # the state the player decided in, and what they did
            r = client.request(cmd)
            if r.get("type") == "error":
                raise Diverged(f"engine rejected {cmd}: {r.get('message')}"
                               + (f"\n{r['stack_trace']}" if verbose and r.get("stack_trace") else ""))
            sent.append(cmd)
            if cmd["cmd"] == "set_player":  # not a decision: the engine stays where it was
                s = {**s, "player": r.get("player")}
                continue
            s = _resolve(client, r)
            if verbose and cmd.get("action") == "select_map_node" and s.get("decision") == "combat_play":
                _check_rng(client, next(fights, None))
        return sent, None
    except (Diverged, GameEngineError) as exc:
        if verbose:
            print(f"  diverged at step {k - 1}/{len(todo)} {todo[k - 1] if 0 < k <= len(todo) else None}: {exc}")
            print("  engine:", json.dumps({x: s.get(x) for x in ("decision", "enemies", "player_powers", "round", "energy", "relics", "potions", "context", "hand", "cards", "options", "choices")}, ensure_ascii=False)[:1500])
        return sent, f"{type(exc).__name__}: {exc}"
    finally:
        if own:
            client.close()


def _check_rng(client, fight):
    """Print RNG streams whose counters differ from the replay's at this fight's start."""
    if fight is None:
        return
    eng = client.request({"cmd": "get_rng"})
    diff = {k: (eng.get(k), v) for k, v in fight.get("rng_state", {}).items() if eng.get(k) != v}
    print(f"    rng @{fight.get('combat_id')}: " + (f"engine,replay {diff}" if diff else "same"))


def _sync_potions(s, want):
    """discard_potion when the engine holds one the player dropped; set_player when it lacks one."""
    slots = {p["index"]: _bare(p["id"]) for p in (s.get("player") or {}).get("potions") or [] if p}
    extra = Counter(slots.values()) - Counter(want)
    lack = Counter(want) - Counter(slots.values())
    if not extra and not lack:
        return None
    if not lack and sum(extra.values()) == 1:
        drop = next(i for i, p in slots.items() if p in extra)
        return {"cmd": "action", "action": "discard_potion", "args": {"potion_index": drop}}
    for i, p in list(slots.items()):
        if extra[p] > 0:
            extra[p] -= 1
            del slots[i]
    free = (i for i in range(10) if i not in slots)
    for p in lack.elements():
        slots[next(free)] = p
    return {"cmd": "set_player", "potions": [slots.get(i) for i in range(max(slots) + 1)] if slots else []}


def _resolve(client, r: dict) -> dict:
    """Proceed through decisions the player has no say in, as STS2GameEnv does."""
    for _ in range(20):
        if r.get("type") == "error":
            raise GameEngineError(r.get("message"))
        if r.get("decision") in AGENT_DECISIONS:
            return r
        r = client.request({"cmd": "action", "action": "proceed"})
    raise GameEngineError(f"engine stayed on {r.get('decision')!r}")


def _translate(d, s, act, ev):
    """Engine command for replay step *act* at decision *d*; None skips the step."""
    kind = act[0]
    if kind == "potion_sync":
        return _sync_potions(s, act[1])
    if kind in ("treasure", "relic_reward") and d != "treasure":
        return None
    if kind == "select" and d != "card_select":  # a forced pick (one candidate) the engine made itself
        return None
    if kind == "rest_leave":
        return {"cmd": "action", "action": "leave_room"} if d == "rest_site" else None
    if d == "combat_play":
        if kind in ("play", "potion"):
            _check_enemies(s, act[-2])
        if kind == "play":
            _, cid, up, nth, tgt, _, _ = act
            copies = [c for c in s.get("hand") or [] if _bare(c.get("id")) == cid]
            for c in copies[nth:nth + 1] + copies if nth is not None else copies:
                if bool(c.get("upgraded")) == bool(up) and c.get("can_play"):
                    cmd = {"cmd": "action", "action": "play_card", "args": {"card_index": c["index"]}}
                    if c.get("target_type") == "AnyEnemy":
                        cmd["args"]["target_index"] = _target(s, tgt, act[-2])
                    return cmd
            raise Diverged(f"{cid}+{up} not playable in hand")
        if kind == "end_turn":
            return {"cmd": "action", "action": "end_turn"}
        if kind == "potion":
            _, pid, tgt, _, _ = act
            for p in (s.get("player") or {}).get("potions") or []:
                if _bare(p.get("id")) == pid:
                    args = {"potion_index": p["index"]}
                    if p.get("target_type") == "AnyEnemy":
                        args["target_index"] = _target(s, tgt, act[-2])
                    return {"cmd": "action", "action": "use_potion", "args": args}
            raise Diverged(f"potion {pid} not held")
    if d == "card_select" and kind == "select":
        picks = act[1]
        cards = s.get("cards") or []
        hi = int(s.get("max_select") or 1)
        chosen: list[int] = []
        for pid, up, nth in picks:
            copies = [(c.get("index", j), int(bool(c.get("upgraded")))) for j, c in enumerate(cards)
                      if _bare(c.get("id")) == pid]
            k = next((x for x, u in (copies[nth:nth + 1] if nth is not None else []) + copies
                      if x not in chosen and u == int(bool(up))), None)
            if k is None:
                raise Diverged(f"{pid}+{up} not among selectable cards")
            chosen.append(k)
        return {"cmd": "action", "action": "select_cards", "args": {"indices": ",".join(map(str, chosen))}}  # pick order = deck order
    if d == "map_select" and kind == "map":
        col, row = map(int, act[1].split(","))
        _check_hp(s, ev, act[-1])
        return {"cmd": "action", "action": "select_map_node", "args": {"col": col, "row": row}}
    if d == "event_choice" and kind == "event":
        for o in s.get("options") or []:
            if o.get("text_key") == act[1]:
                return {"cmd": "action", "action": "choose_option", "args": {"option_index": o["index"]}}
        raise Diverged(f"event option {act[1]} not offered")
    if d == "card_reward":
        _check_hp(s, ev, act[-1])
    if d == "card_reward" and kind == "reward":
        for j, c in enumerate(s.get("cards") or []):
            if _bare(c.get("id")) == act[1]:
                return {"cmd": "action", "action": "select_card_reward", "args": {"card_index": c.get("index", j)}}
        raise Diverged(f"reward card {act[1]} not offered")
    if d == "card_reward" and kind == "reward_skip":
        return {"cmd": "action", "action": "skip_card_reward"}
    if d == "rest_site" and kind == "rest":
        for o in s.get("options") or []:
            if (o.get("option_id") or "").lower() == act[1].lower():
                return {"cmd": "action", "action": "choose_option", "args": {"option_index": o["index"]}}
        raise Diverged(f"rest option {act[1]} not offered")
    if d == "shop":
        if kind == "leave":
            return {"cmd": "action", "action": "leave_room"}
        if kind == "remove":
            return {"cmd": "action", "action": "remove_card"}
        if kind == "buy":
            _, what, iid, _ = act
            key = {"card": ("cards", "buy_card", "card_index"), "relic": ("relics", "buy_relic", "relic_index"),
                   "potion": ("potions", "buy_potion", "potion_index")}.get(what)
            if key:
                for item in s.get(key[0]) or []:
                    if _bare(item.get("id")) == iid:
                        return {"cmd": "action", "action": key[1], "args": {key[2]: item["index"]}}
            raise Diverged(f"shop has no {what} {iid}; engine: "
                           + str([(_bare(x.get("id")), x.get("cost"), x.get("is_stocked")) for x in s.get(key[0] if key else "cards") or []]))
    raise Diverged(f"replay step {kind} does not fit engine decision {d}")


def _target(s, tgt, expected) -> int:
    """Engine index of replay enemy slot *tgt*: same max HP, same rank among equal max HPs
    (summoned enemies can be listed in another order)."""
    if tgt is None:
        raise Diverged("targeted play without a living enemy target")
    want = expected[tgt][1]
    rank = sum(1 for _, m in expected[:tgt] if m == want)
    hits = [j for j, x in enumerate(s.get("enemies") or []) if x.get("max_hp") == want]
    return hits[rank]


def _check_enemies(s, expected) -> None:
    """The engine's living enemies must be the replay's (max HP is rolled, so it is a fingerprint)."""
    got = sorted(x.get("max_hp") or 0 for x in s.get("enemies") or [])
    if got != sorted(m or 0 for _, m in expected):
        raise Diverged(f"enemies max_hp engine {got} vs replay {expected}")


def _replay_hp(ev, i) -> int | None:
    """Player HP just before event *i*: "hp" events are absolute, damage comes in "hit"/"hp_loss"."""
    hp, prev = None, None
    for e in ev[:i]:
        t = e["t"]
        if t in ("hp", "max_hp") and e.get("dst") == "player" and "hp" in e:
            hp = e["hp"]
        elif hp is not None and t == "hit" and e.get("dst") == "player":
            hp -= e.get("dmg") or 0
        elif hp is not None and t == "hp_loss" and not (
                prev and prev["t"] == "hp" and prev.get("src") == "loss" and prev.get("d") == -(e.get("dmg") or 0)):
            hp -= e.get("dmg") or 0
        prev = e
    return hp


def _check_hp(s, ev, i):
    p = s.get("player") or {}
    hp = _replay_hp(ev, i)
    mx = next((e["max_hp"] for e in reversed(ev[:i]) if e["t"] == "max_hp" and e.get("dst") == "player"), None)
    if mx is not None and p.get("max_hp") != mx:
        raise Diverged(f"max_hp engine {p.get('max_hp')} vs replay {mx}")
    if hp is not None and p.get("hp") != hp:
        raise Diverged(f"hp engine {p.get('hp')}/{p.get('max_hp')} vs replay {hp}/{mx}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("replays", nargs="+")
    ap.add_argument("--out", help="write one JSON line per replay here")
    ap.add_argument("-v", "--verbose", action="count", default=0)
    a = ap.parse_args()
    out = open(a.out, "a", encoding="utf-8") if a.out else None
    for path in a.replays:
        ev, retries = drop_retries(load(path))
        why = reject_reason(ev)
        if why:
            print(f"{Path(path).name}: skip ({why})")
            continue
        sent, err = replay_run(ev, verbose=a.verbose)
        n_player = len(player_actions(ev))
        print(f"{Path(path).name}: {'complete' if err is None else 'diverged'}, {len(sent)} commands"
              + (f" ({err})" if err else ""))
        if out:
            h = ev[0]
            out.write(json.dumps({
                "replay": Path(path).stem, "build_id": h.get("build_id"), "character": h["character"],
                "ascension": h["ascension"], "seed": h["seed"],
                "acts": [e["name"] for e in ev if e["t"] == "act"][:3],
                "complete": err is None, "error": err, "retries": retries, "player_steps": n_player, "commands": sent,
            }) + "\n")
    if out:
        out.close()


if __name__ == "__main__":
    main()
