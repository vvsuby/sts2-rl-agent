"""Turn a Spire Codex run replay into behaviour-cloning steps on the game engine.

The run is restarted from the replay's seed and acts, and each choice the player
made is sent through STS2GameEnv; every (observation, action mask, action) on
the way is one BC sample.  Replaying stops at the first point where the engine
does not offer what the player saw (a card not in hand, a different shop, HP or
gold off at a map choice), so only states the game really reached are kept.

    python scripts/replay_to_bc.py replay.ndjson [...] --out data/bc_human

Needs an engine with `set_player deck_order` / `relic_order` (sts2-cli-1228 on): a
player takes rewards in any order, the deck's order decides every shuffle and the
relics' order what Toy Box melts, so both are put into the recording's order at
each map move.  What only the engine asks (`potion_reward` with a full belt, the
Fake Merchant's shop) is answered as the recording went on.  With -v the RNG
counters and the first hand of every fight and, before every card, the enemies'
and the player's numbers are compared with the recording and printed if they differ.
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
    """(events without what a reload threw away, number of reloads). A reload (resume / remap) goes back to the
    game's last save: the start of the room, or after a won fight its reward screen (same RNG state: only what
    the player does after it counts). A marker that leads to neither is no reload: the mod starts its log anew when
    a death is prevented (Fairy in a Bottle), and the fight goes on."""
    out: list[dict] = []
    skip_to, dropped = -1, 0
    for i, e in enumerate(ev):
        if i < skip_to:
            continue
        if e["t"] in ("resume", "remap"):
            j = next((j for j in range(i + 1, len(ev)) if ev[j]["t"] == "room"), len(ev))
            key = (ev[j].get("floor"), ev[j].get("coord")) if j < len(ev) else None
            rooms = [k for k in range(len(out)) if out[k]["t"] == "room"]
            here = [k for k in rooms if rooms and (out[k].get("floor"), out[k].get("coord")) == (out[rooms[-1]].get("floor"), out[rooms[-1]].get("coord"))]
            won = next((k for k in range(len(out) - 1, rooms[-1] if rooms else -1, -1) if out[k]["t"] == "combat_end"), None)
            if here and key == (out[here[0]].get("floor"), out[here[0]].get("coord")):
                leave = next((k for k in range(j, len(ev)) if ev[k]["t"] == "room_exit"), len(ev))
                asked = ({x.get("decision_id") for x in out[rooms[-1]:] if x["t"] == "decision" and x.get("decision_type") == "event"}
                         - {x.get("decision_id") for x in out[rooms[-1]:] if x["t"] == "outcome"})  # its first page, logged in front of the marker
                if ev[j].get("kind") == "event" and not asked and not any(x["t"] == "decision" and x.get("decision_type") == "event" for x in ev[i:leave]):
                    continue  # an Ancient's room is saved once more when its choice is made: it opens finished
                # the room starts again; here[0]: where the player came in (a fight inside an event is a room too)
                while here[0] > 0 and out[here[0] - 1]["t"] == "decision" and out[here[0] - 1].get("decision_type") == "event":
                    here[0] -= 1  # an event's first page is logged in front of its room
                del out[here[0]:]
                out.extend(x for x in ev[i + 1:j] if x["t"] == "deck")  # the loaded deck: its cards are new instances
                dropped += 1
                skip_to = j
            elif won is not None:  # the reward screen opens again
                cut = next((k for k in range(won, len(out)) if out[k]["t"] in REWARD_EVENTS), len(out))
                dropped += cut < len(out)
                del out[cut:]
            elif e["t"] == "resume":
                out.append(e)  # no reload: its hp and gold are the player's
            continue
        out.append(e)
    return out, dropped


REWARD_EVENTS = {"decision", "outcome", "resolve", "gold", "potion_got", "relic", "acquire"}


def player_actions(ev: list[dict]) -> list[tuple]:
    """The player's choices in order; each tuple ends with its event index."""
    out: list[tuple] = []
    foes: dict[int, list] = {}  # cid -> [id, max_hp, alive], in combat order
    in_shop, last_shop = False, 0
    last_coord, epilogue = None, False
    last_exit = 0  # HP is compared before the effects of entering the next room
    held: list[str] = []  # potions the player holds
    in_fight = False
    hand: dict[int, str] = {}  # card instance -> id, in hand order: tells copies apart (cost can differ)
    pile: list[int] = []  # the draw pile's instances, the next card first, as far as the replay tells
    disc: list[int] = []  # the discard pile's, in the order they went in
    name: dict[int, str] = {}  # instance of the deck or of this fight -> id
    by_s = {x.get("s"): x for x in ev}  # purchase_id is a sequence number, not a list index
    rewards: dict[int, tuple] = {}  # card rewards open in this room: decision -> the ids of its cards
    offered: dict[int, int] = {}  # card instance in one of them -> its decision

    def rank(c):
        """Which copy of its card *c* is: in hand order, or in the order of the draw pile (the engine lists a
        choice from that pile by rarity and id, equal cards in the pile's order). None: not known."""
        if c in hand:
            return [k for k, v in hand.items() if v == hand[c]].index(c)
        where = pile if c in pile else disc if c in disc else None  # the engine lists a pile's equal cards in its order
        return [k for k in where if name.get(k) == name.get(c)].index(c) if where else None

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
        elif t == "outcome" and dt == "event" and e.get("outcome") == "chosen" and not epilogue:
            out.append(("event", e.get("option_id"), e.get("option_index"), i))
        elif t == "act":
            last_coord = None
        elif t == "room_exit":
            last_exit = i
        if t == "room":  # map moves come from room entries: single-path moves have no decision
            rewards.clear()
            epilogue = e.get("id") == "THE_ARCHITECT"  # after the last boss: the engine reports the victory there
            # Act 1 starts inside Neow; later acts' ancients are picked on the map.
            if (e.get("point_type") != "ancient" or e.get("act", 1) > 1) and e.get("coord") != last_coord:
                out.append(("map", e["coord"], last_exit))
            last_coord = e.get("coord")
        elif t == "decision" and dt == "card_reward":
            opts = e.get("options") or []
            rewards[e["decision_id"]] = tuple(o.get("option_id") for o in opts)
            offered.update((o.get("instance_id"), e["decision_id"]) for o in opts)
        elif t == "acquire":
            # A pick from an open card reward. By the card's instance: the mod's "source" is the room's (event, shop,
            # granted), and a copy (Reflections) is logged as a pick from the old reward of its original. Else by
            # decision and index: an egg relic taken first upgrades the reward's cards into new instances.
            did = offered.get(e.get("c"))
            if did not in rewards and "option_index" in e:
                ids = rewards.get(e.get("decision_id")) or ()
                did = e["decision_id"] if e["option_index"] < len(ids) and ids[e["option_index"]] == e["id"] else None
            if did in rewards:
                out.append(("reward", e["id"], rewards.pop(did), i))
        elif t == "decision" and dt == "deck_select_remove" and in_shop:
            if next((x for x in ev[i + 1:] if x["t"] == "pick"), {}).get("cards"):  # opened and closed again: no purchase
                out.append(("remove", i))
        elif t == "pick" and e.get("selector") not in ("Picker", "VakuuCardSelector") and not (not e["cards"] and _reopened(ev, i)):
            # Which copy: deck picks by option order, hand picks by hand order (last entry: picked from the hand).
            opts = next((x.get("options") or [] for x in reversed(ev[:i]) if x["t"] == "decision"
                         and x.get("decision_id") == e["decision_id"]), []) if "decision_id" in e else []
            out.append(("select", [(c["id"], c.get("up", 0),
                                    [o.get("option_id") for o in opts[:c["option_index"]]].count(c["id"])
                                    if opts and "option_index" in c else rank(c.get("c")),
                                    not (opts and "option_index" in c) and c.get("c") in hand) for c in e["cards"]], i))
        elif t == "decision" and dt == "rest":  # the "rest" event is logged after a smith's pick
            done = next((x for x in ev[i:] if x["t"] == "rest" and x.get("decision_id") == e.get("decision_id")), None)
            if done:
                out.append(("rest", done["option"], i))
        elif t == "outcome" and dt in ("treasure", "relic_reward"):
            out.append((dt, e.get("option_id"), e.get("outcome"), i))
        elif t == "shop":
            in_shop, last_shop = True, i
        elif t == "buy_start" and e.get("kind") != "removal_service":
            # Newer replays log the buy after picks it triggers (Royal Stamp): emit it here.
            if any(x["t"] == "buy" and x.get("purchase_id") == e["s"] for x in ev[i:]):
                out.append(("buy", e["kind"], e["id"], i))
        elif t == "buy" and e.get("kind") != "removal_service" and by_s.get(e.get("purchase_id"), e)["t"] != "buy_start":
            at = len(out)  # older replays: the buy is logged after what it triggers too (picks, Orrery's rewards)
            while at and out[at - 1][0] in ("select", "reward") and out[at - 1][-1] > last_shop:
                at -= 1
            out.insert(at, ("buy", e["kind"], e["id"], i))  # removal: see deck_select_remove
        elif t == "room_exit" and in_shop:
            in_shop = False
            out.append(("leave", i))
        elif t == "room_exit" and e.get("kind") == "restsite":  # leaving with options left (Miniature Tent)
            out.append(("rest_leave", i))
        elif t == "play" and not e.get("auto") and e.get("play_index", 0) == 0:
            out.append(("play", e["id"], e.get("up", 0), rank(e["c"]), *target(e.get("target_cid")), i))
        elif t == "end_turn" and e.get("side") == "player":
            out.append(("end_turn", i))
        elif t == "potion_start" and e["id"] != "FAIRY_IN_A_BOTTLE":  # that one drinks itself at death
            out.append(("potion", e["id"], *target(e.get("target_cid")), i))
        elif t == "sphere_dig":  # Crystal Sphere; replays of the mod before v1.4 do not log the digs
            out.append(("dig", e["x"], e["y"], e["tool"].lower(), i))
        # Potions: the engine drops a reward potion when slots are full, where the player
        # discards one first and takes it. A sync step after each drop / out-of-fight gain
        # makes the engine hold what the player held.
        in_fight = (in_fight or t == "combat_start") and t != "combat_end"
        if t == "deck":
            name.update((c["c"], c["id"]) for c in e["cards"])
        elif t == "draw_order":
            pile = list(e["order_c"])
            name.update(zip(e["order_c"], (name.get(c) for c in e["order_deck_c"])))
        elif t == "shuffle":
            pile = list(e["order_c"])
        elif t == "transform" and e.get("from_c") in pile:
            pile[pile.index(e["from_c"])] = e["to_c"]
        if "c" in e and "id" in e:
            name[e["c"]] = e["id"]
        if t == "draw" and e["c"] in pile:
            pile.remove(e["c"])
        if t in ("combat_start", "shuffle"):
            disc.clear()
        for c in [e.get("c")] * (t in ("draw", "exhaust", "play", "discard")) + [x.get("c") for x in e.get("cards") or [] if t == "pick"]:
            if c in disc:
                disc.remove(c)  # it leaves the discard pile (a pick from it goes elsewhere), or comes in again below
        if t == "discard" or t == "play" and e.get("result_pile") == "discard":
            disc.append(e["c"])
        elif t == "flush":
            disc.extend(e.get("flushed_c") or [])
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
        bought = t == "potion_got" and ev[i + 1:i + 2] and ev[i + 1]["t"] == "buy" and ev[i + 1].get("id") == e["id"]  # the buy brings it
        if t == "potion_dropped" or (t == "potion_got" and not in_fight and not bought):
            out.append(("potion_sync", tuple(held), i))
    return out


def _to_hand(ev: list[dict], i: int) -> bool:
    """Generated card *i* went to the hand: it leaves play before anyone draws it."""
    c = ev[i]["c"]
    nxt = next((x for x in ev[i + 1:] if (x.get("c") == c and x["t"] not in ("enchant", "upgrade", "cost"))
                or c in (x.get("flushed_c") or []) + (x.get("retained_c") or []) or x["t"] == "combat_end"), {})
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
    acts = list(dict.fromkeys(e["name"] for e in ev if e["t"] == "act"))[:3]
    own = client is None
    client = client or GameClient()
    client.start()
    sent: list[dict] = []
    todo = player_actions(ev)
    offers = Counter(tuple(o.get("option_id") for o in e.get("options") or [])
                     for e in ev if e["t"] == "decision" and e.get("decision_type") == "card_reward")
    k, s, last_end = 0, {}, None
    fights = iter(i for i, e in enumerate(ev) if e["t"] == "combat_start")  # for -v: the fight's start compared
    fight, before = None, {}  # (act, floor) of the fight the engine is in; the RNG counters in front of it
    told = {}  # the fight whose first wrong number / hand -v has printed
    late = (None, None)  # a pick moved behind its end of turn, and the round it belongs to
    early = False  # a potion of this room's reward screen was drunk before its turn (potion_reward)
    try:
        start = {"cmd": "start_run", "character": h["character"].title(),
                 "seed": h["seed"], "ascension": h["ascension"], "acts": acts}
        if h.get("unlock_state"):  # pools depend on it; older replays lack it (= all unlocked)
            start["unlock"] = h["unlock_state"]
        s = _resolve(client, client.request(start))
        won = any(e["t"] == "room" and e.get("id") == "THE_ARCHITECT" for e in ev)  # the epilogue after the last boss
        lost = ev[-1]["t"] == "end" and ev[-1].get("terminal_reason") == "death"
        while s.get("decision") != "game_over":
            if k >= len(todo):
                if won or lost:
                    raise Diverged(f"the replay {'wins' if won else 'dies'} here, the engine is at {s.get('decision')}")
                return sent, None  # the player left the run here
            k += 1
            if todo[k - 1][0] == "map" and s.get("round") is not None \
                    and (s.get("context") or {}).get("floor") == int(todo[k - 1][1].split(",")[1]) + 1:
                continue  # the second boss of the last act (ascension 10): the engine walks into its room by itself
            if s.get("decision") == "potion_reward":  # a potion on offer and the belt full (engines from 12-28 on)
                k -= 1
                n = len(todo)
                cmd = _potion_reward(s, todo, k)
                early = early or len(todo) < n  # the player drank for it after the cards: HP is ahead until the next room
            elif s.get("decision") == "shop" and todo[k - 1][0] == "map":  # the Fake Merchant: an event in the replay
                k -= 1
                cmd = {"cmd": "action", "action": "leave_room"}
            elif s.get("decision") == "card_reward" and todo[k - 1][0] not in ("potion_sync", "potion"):
                # The reward on the engine's screen: several are open at once and the player takes them in any
                # order (the pick comes later in the replay) or leaves them (no pick before the next room).
                shown = tuple(_bare(c.get("id")) for c in s.get("cards") or [])
                if offers[shown] < 1:
                    raise Diverged(f"card reward {shown} is none of the replay's")
                offers[shown] -= 1
                end = next((j for j in range(k - 1, len(todo)) if todo[j][0] == "map"), len(todo))
                j = next((j for j in range(k - 1, end) if todo[j][0] == "reward" and todo[j][2] == shown), None)
                if j is None:
                    k -= 1
                    cmd = {"cmd": "action", "action": "skip_card_reward"}
                else:
                    todo.insert(k - 1, todo.pop(j))
                    cmd = _translate("card_reward", s, todo[k - 1], ev, check_hp=j == k - 1 and not early)
            elif s.get("decision") == "combat_play" and todo[k - 1][0] not in ("play", "potion", "end_turn", "select", "potion_sync"):
                # A fight that ends during end-of-turn effects logs no end_turn: end it here.
                if last_end == k:  # once: the engine's enemy has outlived the replay's
                    raise Diverged(f"fight still on after end_turn, replay moved on to {todo[k - 1][0]}")
                last_end = k
                k -= 1
                cmd = {"cmd": "action", "action": "end_turn"}
            else:
                if s.get("decision") == "combat_play" and [x[0] for x in todo[k - 1:k + 1]] == ["select", "end_turn"] and todo[k - 1][1] \
                        and any(e["t"] == "play" and e.get("auto") for e in ev[todo[k - 2][-1] if k > 1 else 0:todo[k - 1][-1]]):
                    # asked while the turn ends (Stampede plays Headbutt): behind the end of turn, for this round only
                    todo[k - 1:k + 1] = todo[k], todo[k - 1]
                    late = (todo[k], s.get("round"))
                if todo[k - 1] is late[0] and s.get("round") != late[1]:
                    continue  # the engine did not ask while that turn ended (a card Cascade played asked, with one answer)
                if s.get("decision") == "map_select" and todo[k - 1][0] == "map":
                    early = False
                    order = _deck_order(s, ev, todo[k - 1][-1])
                    if order is not None:  # the same cards, taken in another order than the engine hands them out
                        gone = len((s.get("player") or {}).get("deck") or []) - len(order)
                        if gone and verbose:  # the engine takes a stolen card back by itself (Thieving Hopper)
                            print(f"    step {k - 1}: {gone} card(s) the player left are taken out of the engine's deck")
                        sent.append({"cmd": "set_player", "deck_order": order})
                        s = {**s, "player": client.request(sent[-1]).get("player")}
                        if _deck_order(s, ev, todo[k - 1][-1]) is not None:
                            raise Diverged("the engine cannot reorder the deck (set_player deck_order)")
                    order = _relic_order(s, ev, todo[k - 1][-1])
                    if order:  # several relic rewards at once, taken in another order than the engine takes them
                        sent.append({"cmd": "set_player", "relic_order": order})
                        s = {**s, "player": client.request(sent[-1]).get("player")}
                # (not before an end of turn: the replay logs the hand's flush and other end-of-turn effects in front of it)
                if verbose and s.get("decision") == "combat_play" and todo[k - 1][0] in ("play", "potion"):
                    for what, odd in zip(("numbers", "hand"), _check_numbers(s, ev, todo[k - 1][-1])):
                        if odd and told.get(what) != fight:
                            told[what] = fight
                            print(f"    {what} at step {k - 1} {todo[k - 1][0]} (event {todo[k - 1][-1]}): {odd}")
                cmd = _translate(s.get("decision"), s, todo[k - 1], ev)
            if verbose > 1:
                print(f"    {k - 1} {s.get('decision')} {str(todo[k - 1])[:90]} -> {cmd and (cmd.get('action') or cmd)} {cmd and cmd.get('args') or ''}")
            if cmd is None:  # replay step the engine did by itself (e.g. auto-taken relic)
                continue
            if on_step:
                on_step(s, cmd)  # the state the player decided in, and what they did
            if verbose and fight is None and cmd.get("action") in ("select_map_node", "choose_option"):
                before = client.request({"cmd": "get_rng"})  # this step may begin a fight
            r = client.request(cmd)
            if r.get("type") == "error":
                raise Diverged(f"engine rejected {cmd}: {r.get('message')}"
                               + (f"\n{r['stack_trace']}" if verbose and r.get("stack_trace") else ""))
            sent.append(cmd)
            if cmd["cmd"] == "set_player":  # not a decision: the engine stays where it was
                s = {**s, "player": r.get("player")}
                continue
            s = _resolve(client, r)
            ctx = s.get("context") or {}
            now = (ctx.get("act"), ctx.get("floor")) if s.get("round") is not None else None
            if verbose and now and now != fight:  # a fight began (from the map, or inside an event)
                _check_start(client, s, ev, next(fights, None), before)
            fight = now
        left = [x for x in todo[k:] if x[0] != "potion_sync"]
        if left or bool(s.get("victory")) != won:  # e.g. the player died in the engine alone
            raise Diverged(f"the engine's run is over (victory: {s.get('victory')}) with {len(left)} replay steps left"
                           f"; the replay {'wins' if won else 'does not win'}")
        return sent, None
    except (Diverged, GameEngineError) as exc:
        if verbose:
            print(f"  diverged at step {k - 1}/{len(todo)} {todo[k - 1] if 0 < k <= len(todo) else None}: {exc}")
            print("  engine:", json.dumps(_brief(s), ensure_ascii=False)[:3000])
        return sent, f"{type(exc).__name__}: {exc}"
    finally:
        if own:
            client.close()


def _brief(s: dict) -> dict:
    """The engine's state in a few lines, for -v."""
    def card(c):
        return _bare(c.get("id")) + "+" * bool(c.get("upgraded")) + ("" if c.get("can_play", True) else "(x)")
    p = s.get("player") or {}
    out = {"decision": s.get("decision"), "context": {k: v for k, v in (s.get("context") or {}).items() if k != "boss"},
           "hp": f"{p.get('hp')}/{p.get('max_hp')}", "block": p.get("block"), "gold": p.get("gold"),
           "potions": [_bare(x.get("id")) for x in p.get("potions") or [] if x],
           "round": s.get("round"), "energy": s.get("energy"),
           "powers": {x.get("name"): x.get("amount") for x in s.get("player_powers") or []},
           "hand": [card(c) for c in s.get("hand") or []], "cards": [card(c) for c in s.get("cards") or []],
           "select": (s.get("min_select"), s.get("max_select")) if s.get("decision") == "card_select" else None,
           "options": [o.get("text_key") or o.get("option_id") for o in s.get("options") or []],
           "choices": [(c.get("col"), c.get("row"), c.get("type")) for c in s.get("choices") or []],
           "enemies": [(e.get("name"), e.get("hp"), e.get("max_hp"), e.get("block"), e.get("move_id"),
                        {x.get("name"): x.get("amount") for x in e.get("powers") or []}) for e in s.get("enemies") or []],
           "relics": [_bare(r.get("id")) if isinstance(r, dict) else r for r in p.get("relics") or []]}
    return {k: v for k, v in out.items() if v not in (None, [], {})}


def _check_start(client, s, ev, i, before):
    """Print what differs from the replay at the start of the fight at event *i*: the counters of the RNG
    streams, the enemies (their max HP is rolled) and the cards drawn. The replay notes its counters after the
    room is set up and before the first turn's own effects: each must lie between the engine's in front of the
    room and its at the first decision. Of the first hand only the drawn cards are compared (cards made at the
    start, or drawn by a card the game plays itself, are not all in the replay's list)."""
    if i is None:
        return print("    a fight the replay does not have")
    eng = client.request({"cmd": "get_rng"})
    diff = {k: (before.get(k), eng.get(k), v) for k, v in ev[i].get("rng_state", {}).items()
            if not (before.get(k) or 0) <= v <= (eng.get(k) or 0)}
    foes = sorted(x.get("max_hp") or 0 for x in s.get("enemies") or []), sorted(x.get("max_hp") or 0 for x in ev[i].get("enemies") or [])
    first = next((j for j in range(i, len(ev)) if ev[j]["t"] in ("play", "end_turn", "potion_start", "pick")), i)
    drawn = Counter(ev[j]["id"] for j in range(i, first) if ev[j]["t"] == "draw")
    lack = sorted((drawn - Counter(_bare(c.get("id")) for c in s.get("hand") or [])).elements())
    print(f"    rng @{ev[i].get('combat_id')}: " + (f"engine before,engine,replay {diff}" if diff else "same")
          + ("" if foes[0] == foes[1] else f"; enemies engine,replay {foes}")
          + (f"; the replay draws {lack}, the engine's hand is {sorted(_bare(c.get('id')) for c in s.get('hand') or [])}"
             if lack and s.get("decision") == "combat_play" else ""))


def _check_numbers(s, ev, i) -> tuple:
    """(numbers, hand): where the engine's fight differs from the replay's just before event *i*, None where it
    does not. Numbers: (max HP, HP, block) of the living enemies, the player's HP and block. For -v only: it finds
    the first number that is off, where the replay itself goes on until a card cannot be played. The hand is a
    weaker witness: the replay does not say where every card made in a fight goes."""
    a = next((j for j in range(i - 1, -1, -1) if ev[j]["t"] == "combat_start"), None)
    if a is None:
        return None, None
    foes = {x["cid"]: [x.get("max_hp"), x.get("hp"), 0] for x in ev[a].get("enemies") or []}
    block, hand = 0, {}
    for j in range(a, i):
        e = ev[j]
        t = e["t"]
        if t in ("play", "discard", "exhaust"):
            hand.pop(e["c"], None)
        elif t == "flush":
            for c in e.get("flushed_c") or []:
                hand.pop(c, None)
        elif t == "draw" or (t == "generate" and _to_hand(ev, j)):
            hand[e["c"]] = e["id"]
        if t == "spawn" and e.get("side") == "enemy":
            foes[e["cid"]] = [e.get("max_hp"), e.get("hp"), 0]
        elif t == "hit" and e.get("dst_cid") in foes:
            foes[e["dst_cid"]][1] -= e.get("dmg") or 0
            foes[e["dst_cid"]][2] = max(0, foes[e["dst_cid"]][2] - (e.get("blocked") or 0))
        elif t == "hit" and e.get("dst") == "player":
            block = max(0, block - (e.get("blocked") or 0))
        elif t in ("hp", "max_hp") and e.get("dst_cid") in foes:
            f = foes[e["dst_cid"]]
            f[0], f[1] = e.get("max_hp", f[0]), e.get("hp", f[1])
        elif t == "block" and e.get("src") == "player":
            block = e.get("left", block)
        elif t == "block" and e.get("src_cid") in foes:
            foes[e["src_cid"]][2] = e.get("left", 0)
        elif t in ("death", "escape") and e.get("tgt_cid") in foes and not e.get("removal_prevented"):
            foes[e["tgt_cid"]][1] = 0
    p = s.get("player") or {}
    want = sorted(tuple(f) for f in foes.values() if (f[1] or 0) > 0), _replay_hp(ev, i), block
    have = sorted((x.get("max_hp"), x.get("hp"), x.get("block") or 0) for x in s.get("enemies") or []), p.get("hp"), p.get("block") or 0
    cards = sorted(_bare(c.get("id")) for c in s.get("hand") or []), sorted(hand.values())
    return (None if have == want else f"enemies (max HP, HP, block), HP, block: engine {have}, replay {want}",
            None if cards[0] == cards[1] else f"engine {cards[0]}, replay {cards[1]}")


def _potion_reward(s, todo, k) -> dict:
    """What the replay's player did with the potion on offer while the belt was full. Taken, if their belt holds it
    when they leave the room: for the potion they drank or threw away for it (todo[k:]; a drink is used up here)."""
    new = _bare((s.get("potion") or {}).get("id"))
    held = {p["index"]: _bare(p["id"]) for p in (s.get("player") or {}).get("potions") or [] if p}
    end = next((j for j in range(k, len(todo)) if todo[j][0] == "map"), len(todo))
    belts = [x[1] for x in todo[k:end] if x[0] == "potion_sync"]
    gone = Counter(held.values()) + Counter([new]) - Counter(belts[-1] if belts else ())
    if not belts or new not in belts[-1] or not gone - Counter([new]):
        return {"cmd": "action", "action": "skip_potion"}
    drunk = next((j for j in range(k, end) if todo[j][0] == "potion" and todo[j][1] in gone), None)
    out = todo.pop(drunk)[1] if drunk is not None else next(p for p in gone.elements() if p in held.values())
    return {"cmd": "action", "action": "take_potion", "args": {"potion_index": next(i for i, p in held.items() if p == out)}}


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
        if r.get("decision") in AGENT_DECISIONS or r.get("decision") == "potion_reward":
            return r
        r = client.request({"cmd": "action", "action": "proceed"})
    raise GameEngineError(f"engine stayed on {r.get('decision')!r}")


def _translate(d, s, act, ev, check_hp=True):
    """Engine command for replay step *act* at decision *d*; None skips the step."""
    kind = act[0]
    if kind == "potion_sync":
        return _sync_potions(s, act[1])
    if kind in ("treasure", "relic_reward") and d != "treasure":
        return None
    if d == "crystal_sphere":
        if kind != "dig":
            raise Diverged("Crystal Sphere: the replay does not say where the player dug")
        return {"cmd": "action", "action": "crystal_sphere_click", "args": {"x": act[1], "y": act[2], "tool": act[3]}}
    if d == "bundle_select" and kind == "select":  # one pack of cards out of several (Scroll Boxes)
        want = sorted(_plain(c[0]) for c in act[1])
        for b in s.get("bundles") or []:
            if sorted(_plain(c.get("name")) for c in b.get("cards") or []) == want:  # the engine names them only
                return {"cmd": "action", "action": "select_bundle", "args": {"bundle_index": b["index"]}}
        raise Diverged(f"no pack holds {want}; engine: {[[c.get('name') for c in b.get('cards') or []] for b in s.get('bundles') or []]}")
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
            if (s.get("round") or 0) > (ev[act[-1]].get("round") or 0):
                return None  # the turn ended by itself (Void Form, Whispering Earring)
            return {"cmd": "action", "action": "end_turn"}
    if kind == "potion":  # also outside a fight: the reward screen, the map, a shop, an event, a rest site
        _, pid, tgt, _, _ = act
        for p in (s.get("player") or {}).get("potions") or []:
            if _bare(p.get("id")) == pid:
                args = {"potion_index": p["index"]}
                if p.get("target_type") == "AnyEnemy" and d == "combat_play":
                    args["target_index"] = _target(s, tgt, act[-2])
                return {"cmd": "action", "action": "use_potion", "args": args}
        raise Diverged(f"potion {pid} not held")
    if d == "card_select" and kind == "select":
        picks = act[1]
        cards = s.get("cards") or []
        hi = int(s.get("max_select") or 1)
        chosen: list[int] = []
        for pid, up, nth, *from_hand in picks:
            copies = [(c.get("index", j), int(bool(c.get("upgraded")))) for j, c in enumerate(cards)
                      if _bare(c.get("id")) == pid]
            if nth is not None and from_hand and from_hand[0]:
                # A choice can leave copies of the hand out (Snap: the ones that retain already; they sit in front).
                held = sum(_bare(c.get("id")) == pid for c in s.get("hand") or [])
                nth = max(nth - max(held - len(copies), 0), 0)
            k = next((x for x, u in (copies[nth:nth + 1] if nth is not None else []) + copies
                      if x not in chosen and u == int(bool(up))), None)
            if k is None:
                raise Diverged(f"{pid}+{up} not among selectable cards")
            chosen.append(k)
        return {"cmd": "action", "action": "select_cards", "args": {"indices": ",".join(map(str, chosen))}}  # pick order = deck order
    if d == "map_select" and kind == "map":
        col, row = map(int, act[1].split(","))
        _check_hp(s, ev, act[-1])
        gold = next((e["gold_on_hand" if e["t"] == "buy" else "gold"] for e in reversed(ev[:act[-1]])
                     if e["t"] in ("gold", "buy", "shop", "resume")), None)
        if gold is not None and (s.get("player") or {}).get("gold") != gold:
            raise Diverged(f"gold engine {(s.get('player') or {}).get('gold')} vs replay {gold}")
        return {"cmd": "action", "action": "select_map_node", "args": {"col": col, "row": row}}
    if d == "event_choice" and kind == "event":
        opts = s.get("options") or []
        same = [o for o in opts if o.get("text_key") == act[1]]
        # Several options can share a key (The Future of Potions: one per potion held): then the player's index
        # decides. An option without a key of its own is logged by its label in the player's language (Doll Room's
        # relics): the index again.
        for o in [o for o in (opts if ".options." not in act[1] else same) if o["index"] == act[2]] + same:
            return {"cmd": "action", "action": "choose_option", "args": {"option_index": o["index"]}}
        raise Diverged(f"event option {act[1]} not offered")
    if d == "card_reward" and kind == "reward":
        if check_hp:  # not for a pick taken out of its turn: potions drunk before it are still to come
            _check_hp(s, ev, act[-1])
        for j, c in enumerate(s.get("cards") or []):
            if _bare(c.get("id")) == act[1]:
                return {"cmd": "action", "action": "select_card_reward", "args": {"card_index": c.get("index", j)}}
        raise Diverged(f"reward card {act[1]} not offered")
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


def _plain(name) -> str:
    return "".join(ch for ch in (name or "").lower() if ch.isalnum())


def _deck_order(s, ev, i) -> list[int] | None:
    """Indices that put the engine's deck into the replay's order before event *i* (None: it is in that order).
    The order decides every shuffle, and a player takes rewards in an order the engine does not offer."""
    want = next(([(c["id"], bool(c.get("up")), _plain(c.get("enchantment"))) for c in e["cards"]]
                 for e in reversed(ev[:i]) if e["t"] == "deck"), None)
    have = [(_bare(c.get("id")), bool(c.get("upgraded")), _plain(c.get("enchantment")))
            for c in (s.get("player") or {}).get("deck") or []]
    if want is None or have == want:
        return None
    if Counter(want) - Counter(have):  # (cards the engine has too many go: a reward the player left, see replay_run)
        raise Diverged(f"deck: engine has {sorted((Counter(have) - Counter(want)).elements())}"
                       f" where the replay has {sorted((Counter(want) - Counter(have)).elements())}")
    left = list(range(len(have)))
    return [left.pop(next(n for n, j in enumerate(left) if have[j] == w)) for w in want]


def _relic_order(s, ev, i) -> list[int] | None:
    """Indices that put the engine's relics into the order the replay's player took them in before event *i* (None:
    nothing to do, or other relics: not compared). Toy Box melts its wax relics in the order of that list."""
    want = list(ev[0].get("starting_relics") or [])
    for e in ev[:i]:
        if e["t"] == "relic":
            want.append(e["id"])
        elif e["t"] == "relic_lost" and e.get("id") in want:
            want.remove(e["id"])
    have = [_bare(r.get("id")) for r in (s.get("player") or {}).get("relics") or []]
    if have == want or sorted(have) != sorted(want):
        return None
    left = list(range(len(have)))
    return [left.pop(next(n for n, j in enumerate(left) if have[j] == w)) for w in want]


def _replay_hp(ev, i) -> int | None:
    """Player HP just before event *i*: "hp" events are absolute, damage comes in "hit"/"hp_loss"."""
    hp, prev = None, None
    for e in ev[:i]:
        t = e["t"]
        if t in ("hp", "max_hp") and e.get("dst") == "player" and "hp" in e or t == "resume":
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
                "acts": list(dict.fromkeys(e["name"] for e in ev if e["t"] == "act"))[:3],  # a reload names its act again
                "complete": err is None, "error": err, "retries": retries, "player_steps": n_player, "commands": sent,
            }) + "\n")
    if out:
        out.close()


if __name__ == "__main__":
    main()
