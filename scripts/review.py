"""Review a finished run: what each choice and each fight cost, judged by the deck the player wanted.

    python scripts/review.py RUN.run --card Rupture

Reads the game's own record of a run (%APPDATA%/SlayTheSpire2/steam/<id>/profile1/saves/history/*.run, or Steam's copy of its cloud), rebuilds deck, relics,
potions, HP and gold after every floor, and lets the agent finish the run from there: once for each choice the player had, on the
same maps and with the same luck, many times. Judged are card rewards, the relics of the ancients, rest sites and fights, by how often
these runs are won, and by how often they are won with the key card in the deck. The numbers hold for the agent's play, not for the player's.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import random
import sys
import tempfile
from collections import Counter

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
FIGHTS = ("monster", "elite", "boss")
UNKNOWN = {"monster": 0.1, "treasure": 0.02, "shop": 0.03}  # what a "?" on the map may turn out to be, if not an event
UNREADY = {"ARCHAIC_TOOTH", "DUSTY_TOME", "SEA_GLASS"}  # the ancient's offer tells these relics which card they bring, the record does not
POTION = 5  # HP a potion counts for where fights are compared
SLOTS = {"RELIC.POTION_BELT": 2, "RELIC.ALCHEMICAL_COFFER": 4, "RELIC.PHIAL_HOLSTER": 1}  # potion slots a relic adds
bare = lambda x: str(x or "").split(".")[-1]


def steam() -> str:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
            return winreg.QueryValueEx(key, "SteamPath")[0]
    except (ImportError, OSError):
        return "C:/Program Files (x86)/Steam"


# the game's own folder, and Steam's copy of its cloud, where runs from a Steam Deck or another PC arrive
HISTORY = [os.path.join(*p, "profile1", "saves", "history") for p in ((os.environ.get("APPDATA", ""), "SlayTheSpire2", "steam", "*"), (steam(), "userdata", "*", "2868840", "remote"))]


# ---------------------------------------------------------------- the record

def recorded(places: list[str]):
    """(path, record) of every single-player Ironclad run in these files and folders, the newest first. A run that lies in two places comes once."""
    files = {os.path.basename(f): f for p in reversed(places) for f in ([p] if p.endswith(".run") else glob.glob(os.path.join(p, "*.run")))}
    for _, path in sorted(files.items(), reverse=True):
        with open(path, encoding="utf-8") as f:
            run = json.load(f)
        if len(run["players"]) == 1 and run["players"][0]["character"] == "CHARACTER.IRONCLAD" and any(run["map_point_history"]):
            yield path, run


def history(run: dict, rare=lambda i: False) -> list[dict]:
    """The player's state after every floor of a solo run. The record lists what changed on each floor, not what was held.
    *rare*: whether a card is of the rare kind; the odds of the next one depend on how long none was offered."""
    player = run["players"][0]
    floors = [(a, q) for a, act in enumerate(run["map_point_history"], 1) for q in act]
    stats = [q["player_stats"][0] for _, q in floors]
    changed = lambda s: s.get("cards_transformed") or []
    lost = [c for s in stats for c in (s.get("cards_removed") or []) + [t["original_card"] for t in changed(s)]]
    came = list(stats[0].get("cards_gained") or [])
    came += [t["final_card"] for t in changed(stats[0]) if all(c["id"] != t["final_card"]["id"] for c in came)]
    first = Counter(c["id"] for c in player["deck"] + lost if c.get("floor_added_to_deck") == 1) - Counter(c["id"] for c in came)  # less Neow's gifts
    deck = [{"id": i, "floor_added_to_deck": 1} for i in first.elements()]
    upgraded = {(c["id"], c.get("floor_added_to_deck")) for c in player["deck"] + lost if c.get("current_upgrade_level")}
    relics, potions, out = [{"id": "RELIC.BURNING_BLOOD", "floor_added_to_deck": 1}], [], []
    known = {r["id"]: r for r in player["relics"]}  # with the numbers a relic keeps
    added = lambda rs: sum(SLOTS.get(r["id"], 0) for r in rs)
    n = Counter()  # of this act: map points, rooms of each kind; of the run: cards removed in shops
    odds = {"rare": -0.05, "potion": 0.4, **UNKNOWN}  # the game's odds that grow until something comes
    grow = 0.005 if run["ascension"] >= 7 else 0.01

    def drop(c):
        same = [x for x in deck if x["id"] == c["id"]]
        if not same:
            return False
        level = c.get("current_upgrade_level") or 0
        deck.remove(min(same, key=lambda x: (x["floor_added_to_deck"] != c.get("floor_added_to_deck"), (x.get("current_upgrade_level") or 0) != level)))
        return True

    act = 0
    for f, ((a, q), s) in enumerate(zip(floors, stats), 1):
        if a != act:
            act, n = a, Counter(removed=n["removed"])
            odds.update(UNKNOWN)
        kinds = [r["room_type"] for r in q["rooms"]]
        n["points"] += 1
        n.update(["event"] if "event" in kinds else kinds)  # a fight that an event starts is none of the act's own
        front = None
        if s.get("ancient_choice"):  # what the player had when the ancient, who heals first, made the offer
            up, sums = s.get("max_hp_gained") or 0, lambda *of: sum(s.get(x) or 0 for x in of)
            front = {"deck": copy.deepcopy(deck), "relics": copy.deepcopy(relics), "potions": list(potions), "slots": player["max_potion_slot_count"] - added(player["relics"]) + added(relics),
                     "max_hp": s["max_hp"] - up + sums("max_hp_lost"), "hp": min((out[-1]["hp"] if out else 0) + sums("hp_healed") - up, s["max_hp"] - up + sums("max_hp_lost")),
                     "gold": s["current_gold"] - sums("gold_gained") + sums("gold_spent", "gold_lost")}
        gone = [t["original_card"] for t in changed(s)] + (s.get("cards_removed") or [])
        late = [c for c in gone if not drop(c)]  # came and went on the same floor
        new = [*(s.get("cards_gained") or [])]
        new += [t["final_card"] for t in changed(s) if all(c["id"] != t["final_card"]["id"] for c in new)]
        deck += [{**copy.deepcopy(c), "floor_added_to_deck": f} for c in new]
        for c in late:
            drop(c)
        for i in s.get("downgraded_cards") or []:
            i = i["id"] if isinstance(i, dict) else i
            x = next((x for x in deck if x["id"] == i and x.get("current_upgrade_level")), None)
            if x:
                x["current_upgrade_level"] -= 1
        for i in s.get("upgraded_cards") or []:
            i = i["id"] if isinstance(i, dict) else i
            same = [x for x in deck if x["id"] == i]
            if same:  # which of several copies: one that later shows an upgrade
                x = min(same, key=lambda x: (x.get("current_upgrade_level") or 0, (x["id"], x["floor_added_to_deck"]) not in upgraded))
                x["current_upgrade_level"] = (x.get("current_upgrade_level") or 0) + 1
        for e in s.get("cards_enchanted") or []:
            c = e["card"]
            same = [x for x in deck if x["id"] == c["id"]]
            if same:
                min(same, key=lambda x: (x["floor_added_to_deck"] != c.get("floor_added_to_deck"), bool(x.get("enchantment"))))["enchantment"] = c["enchantment"]
        for r in s.get("relics_removed") or []:
            relics = [x for x in relics if x["id"] != r]
        for c in s.get("relic_choices") or []:
            if c["was_picked"]:
                relics.append({**known.get(c["choice"], {"id": c["choice"]}), "floor_added_to_deck": f})
        potions += [c["choice"] for c in s.get("potion_choices") or [] if c["was_picked"]]
        spent = (s.get("potion_used") or []) + (s.get("potion_discarded") or [])
        for p in spent:
            if p in potions:
                potions.remove(p)
        n["removed"] += "shop" in kinds and bool(s.get("cards_removed"))
        slots = player["max_potion_slot_count"] - added(player["relics"]) + added(relics)
        if q["map_point_type"] == "unknown":
            odds.update({k: v if kinds[0] == k else odds[k] + v for k, v in UNKNOWN.items()})
        fight = next((r for r in q["rooms"][:1] if r["room_type"] in FIGHTS), None)
        if fight:
            odds["potion"] += -0.1 if s.get("potion_choices") else 0.1
            for c in (s.get("card_choices") or [])[::-1]:
                odds["rare"] = -0.05 if rare(c["card"]["id"]) else min(odds["rare"] + grow, 0.4)
        out.append({"floor": f, "act": a, "kind": q["map_point_type"], "rooms": kinds, "deck": copy.deepcopy(deck), "relics": copy.deepcopy(relics),
                    "potions": list(potions), "spent": spent, "slots": max(slots, len(potions)), "hp": s["current_hp"], "max_hp": s["max_hp"],
                    "gold": s["current_gold"], "counts": dict(n), "odds": dict(odds), "offered": s.get("card_choices") or [], "front": front,
                    "relics_offered": [(z["title"]["key"].split(".")[0] if z["title"].get("table") == "relics" else z["TextKey"], z["was_chosen"]) for z in s.get("ancient_choice") or []],
                    "rested": s.get("rest_site_choices") or [], "upgraded": [bare(i["id"] if isinstance(i, dict) else i) for i in s.get("upgraded_cards") or []],
                    "events": [r["model_id"] for _, x in floors[:f] for r in x["rooms"] if r["room_type"] == "event"],
                    "bosses": [r["model_id"] for b, x in floors for r in x["rooms"] if b == a and r["room_type"] == "boss"],
                    "points": [x["map_point_type"] for _, x in floors[:f]], "route": [x["map_point_type"] for b, x in floors if b == a], "lengths": [len(x) for x in run["map_point_history"]],
                    "first_act": bare(run["acts"][0]), "ascension": run["ascension"], "key_card": run.get("key_card"),
                    "fight": fight and {"id": fight["model_id"], "room": fight["room_type"], "turns": fight.get("turns_taken"), "damage": s.get("damage_taken") or 0, "used": len(s.get("potion_used") or [])}})
    return out


def rewards(states: list[dict]) -> list[dict]:
    """The card rewards that can be judged: the state before the choice, the cards, and which one was taken (None: skipped).
    ponytail: floors with two rewards at once (Prayer Wheel and the like) and the cards of shops and events are left out."""
    out = []
    for s in states:
        cards, picked = [c["card"] for c in s["offered"]], [i for i, c in enumerate(s["offered"]) if c["was_picked"]]
        if not (1 < len(cards) <= 5 and len(picked) < 2 and set(s["rooms"]) & set(FIGHTS)) or s["act"] == 3 and s["kind"] == "boss":
            continue
        deck = list(s["deck"])
        if picked:
            taken = next((c for c in deck[::-1] if c["id"] == cards[picked[0]]["id"] and c["floor_added_to_deck"] == s["floor"]), None)
            if taken is None:
                continue
            deck.remove(taken)
        out.append({**s, "deck": deck, "cards": cards, "picked": picked[0] if picked else None})
    return out


def ancients(states: list[dict]) -> list[dict]:
    """The three relics offered at the start of each act. Each of them, the one taken too, is obtained anew in the engine, and the agent makes the
    choices that come with it: the record shows a relic only as it was at the end of the run, when its charges were used up."""
    out = []
    for s in states:
        ways = [(i, taken, {k: s[k] for k in s["front"]} if i in UNREADY else {"do": ["relic", i]}) for i, taken in s["relics_offered"] if taken or i not in UNREADY]
        if len(ways) > 1 and any(taken for _, taken, _ in ways):
            out.append({**s, **s["front"], "labels": [["relic", i, 0] for i, _, _ in ways], "ways": [w for _, _, w in ways], "picked": [taken for _, taken, _ in ways].index(True)})
    return out


def rests(states: list[dict]) -> list[dict]:
    """What the player did at each rest site, against resting and against upgrading the card the agent would upgrade.
    ponytail: rest sites used twice (Miniature Tent) are left out, and so is what other relics allow there, unless the player did it."""
    out = []
    for a, b in zip(states, states[1:]):
        if b["kind"] == "rest_site" and len(b["rested"]) == 1:
            did = b["rested"][0]
            ways = [(["rest", did, (b["upgraded"] + [""])[0] if did == "SMITH" else ""], {**b, "next": None})]
            ways += [(["rest", x, ""], {"do": ["rest", x]}) for x in ("HEAL", "SMITH") if x == "SMITH" or did != "HEAL" and a["hp"] < a["max_hp"] - 4]
            out.append({**a, "floor": b["floor"], "kind": b["kind"], "next": {"id": None, "room": "rest_site"}, "labels": [x for x, _ in ways], "ways": [w for _, w in ways], "picked": 0})
    return out


def fights(states: list[dict]) -> list[dict]:
    """The state before every fight of the map, with the fight that came ("next") and how the player came out of it."""
    return [{**a, "floor": b["floor"], "next": {**b["fight"], "hp": b["hp"]}} for a, b in zip(states, states[1:]) if b["fight"]]


# ------------------------------------------------- the same state in the engine

def world(ask, seed: str, first: str, act: int, path: str, ascension: int = 10) -> dict:
    """A save of an untouched run that stands at the start of *act*: its map, fights, events and dice are what the player could not know."""
    def save():
        ask({"cmd": "write_continue_save", "path": path})
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    ask({"cmd": "start_run", "character": "Ironclad", "seed": seed, "ascension": ascension, "acts": [first, "HIVE", "GLORY"]})
    d = save()
    if act > 1:
        ask({"cmd": "load_save", "json": json.dumps({**d, "current_act_index": act - 1, "pre_finished_room": None})})
        d = save()
    return d


def put(base: dict, at: dict, rng: random.Random) -> dict:
    """The save *base* with the player of *at* (one of history()) in it, on the map after that floor."""
    d, act, behind = copy.deepcopy(base), at["act"], at["kind"] == "boss" and at["act"] < 3  # a boss is the last of an act: on to the next one
    rooms, n = d["acts"][act - 1 + behind]["rooms"], Counter() if behind else Counter(at["counts"])
    for of, count in (("normal_encounters", n["monster"]), ("elite_encounters", n["elite"]), ("events", n["event"]), ("boss_encounters", n["boss"])):
        rooms[of + "_visited"] = count
    if at["bosses"] and not behind:  # the player saw the act's boss on the map
        second = at["bosses"][1] if len(at["bosses"]) > 1 else rooms.get("second_boss_id")
        rooms["boss_id"], rooms["second_boss_id"] = at["bosses"][0], rooms["boss_id"] if second == at["bosses"][0] else second  # never the same twice
    m = d["acts"][act - 1 + behind].get("saved_map")
    d["visited_map_coords"] = []
    if not behind and m:
        points = {(p["coord"]["col"], p["coord"]["row"]): p for p in m["points"] + [m["start"], m["boss"], m.get("second_boss") or m["boss"]]}
        way = [m["start"]]  # which nodes the player went over is not in the record, but what they were is: one way of this map gets
        while way[-1].get("children"):  # the same rooms, also those still ahead, for the player saw them on the map
            c = rng.choice(sorted(way[-1]["children"], key=lambda c: c["col"]))
            way.append(points[c["col"], c["row"]])
        for p, kind in zip(way, at["route"]):
            p["type"] = kind
        gone = min(n["points"], len(way) - 1)
        d["visited_map_coords"] = [p["coord"] for p in way[:gone]]
        if at.get("next"):  # the one way on leads into this fight or this rest site
            of, kind = {"monster": "normal", "elite": "elite"}.get(at["next"]["room"]), at["next"]["room"]
            way[gone]["type"], way[gone - 1]["children"] = kind, [way[gone]["coord"]]
            if of:
                rooms[of + "_encounter_ids"][n[kind] % len(rooms[of + "_encounter_ids"])] = at["next"]["id"]
    d["pre_finished_room"] = None if behind or not m else {"encounter_id": None, "event_id": None, "is_pre_finished": False, "parent_event_id": None,
                                                           "reward_proportion": 0, "room_type": "map", "should_resume_parent_event": True}
    d["events_seen"] = sorted(set(at["events"]))
    entry = {"map_point_type": "monster", "player_stats": [dict(base["map_point_history"][0][0]["player_stats"][0])], "rooms": []}
    kinds, d["map_point_history"] = list(at["points"]), []
    for i in range(act + behind):
        k = at["lengths"][i] if i < act - 1 else len(kinds)
        d["map_point_history"].append([{**entry, "map_point_type": t} for t in kinds[:k]])
        kinds = kinds[k:]
    p = d["players"][0]
    p.update(current_hp=at["hp"], max_hp=at["max_hp"], gold=at["gold"], deck=at["deck"], relics=at["relics"], max_potion_slot_count=at["slots"],
             potions=[{"id": x, "slot_index": i} for i, x in enumerate(at["potions"])])
    p["extra_fields"] = {**(p.get("extra_fields") or {}), "card_shop_removals_used": at["counts"].get("removed", 0)}
    p["odds"].update(card_rarity_odds_value=at["odds"]["rare"], potion_reward_odds_value=at["odds"]["potion"])
    d["odds"].update({f"unknown_map_point_{k}_odds_value": v if behind else at["odds"][k] for k, v in UNKNOWN.items()})
    held = {r["id"] for r in at["relics"]}
    for bag in (p["relic_grab_bag"], d["shared_relic_grab_bag"]):
        for k, ids in bag["relic_id_lists"].items():
            bag["relic_id_lists"][k] = [i for i in ids if i not in held]
    return d


def options(at: dict) -> list[dict]:
    """What each choice changes: every card of the reward in the deck, then none. A state without a reward has the one option to go on."""
    return [{"deck": [*at["deck"], {**c, "floor_added_to_deck": at["floor"]}]} for c in at.get("cards", [])] + [{}]


def opinion(env, think, cards: list[dict], at: dict | None = None) -> list[float]:
    """The network's probability for each card of the reward and for none, asked on the map after it, where the engine stands."""
    s, route = dict(env._state), env._state.get("route_here")
    if at and at["kind"] == "boss":  # there the engine is an act further already
        s["context"], route = {**s["context"], "act": at["act"], "floor": at["counts"]["points"], "boss": {"id": bare(at["bosses"][0])}}, None
    env._set_state({**s, "decision": "card_reward", "cards": [{**c, "index": i} for i, c in enumerate(cards)], "can_skip": True})
    env._state["route_here"] = route
    e, legal, p = env.entities(), env._legal(), [0.0] * (len(cards) + 1)
    x = think(env, e)[0].astype(float)
    for i, q in zip(e["cand_action"], np.exp(x - x.max()) / np.exp(x - x.max()).sum()):
        cmd = legal[int(i)]
        p[cmd["args"]["card_index"] if cmd["action"] == "select_card_reward" else -1] += float(q)
    return p


def play_on(jobs, asc, rules, think):
    """eval_rules.on_gpu's worker. A job {at, k, card} is the run played to its end after each of options(at) in world *k*; "ways" names other
    changes of the state instead ({name: change}, None: the player is dead). A change may hold something to "do" first: obtain a relic, or
    go on to the rest site and rest or upgrade a card there. A state of fights() without "ways" is played to the end of that fight only."""
    from sts2_env.game.client import GameEngineError
    from sts2_env.game.env import STS2GameEnv
    env = STS2GameEnv(character_id="Ironclad", ascension_level=asc, max_acts=3, reuse_engine=True, flat_obs=False, stall_turns=20)
    here = tempfile.mkdtemp(prefix="review_")

    def play(on):
        """The agent's moves while *on*() holds or until the run is over: its first estimate of the state, the end, the potions after the last move."""
        value, info, bag = None, None, []
        while info is None and on():
            e, bag = env.entities(), [x["id"] for x in (env._state.get("player") or {}).get("potions") or [] if x.get("id")]
            if len(e["cand_action"]):
                x, v = think(env, e)
                value, a = float(v) if value is None else value, int(e["cand_action"][int(np.argmax(x))])
            else:
                a = int(np.flatnonzero(env.action_masks())[0])
            cmd = env._legal().get(a) or {}
            if cmd.get("action") in ("use_potion", "discard_potion"):
                x = next((x["id"] for x in env._state["player"]["potions"] if x.get("id") and x.get("index") == cmd["args"].get("potion_index")), None)
                bag.remove(x) if x in bag else None
            _, _, term, trunc, now = env.step(a)
            info = now if term or trunc else None
        return value, info, bag
    try:
        for job in jobs:
            at, k, card = job["at"], job["k"], job["card"]
            fight = bool(at.get("next")) and job.get("ways") is None
            out = {"id": job.get("id"), "floor": at["floor"], "k": k, "fight": fight, "won": {}, "with": {}, "value": {}, "err": None}

            def stand(change):
                x = {**at, **change}
                path = os.path.join(here, f"x_A{asc}_a{x['act']}_f{len(x['points'])}.save")
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(put(base, x, random.Random(k)), f)
                env.reset(options={"load_save": path, "run_seed": str(k), "commit": [card] if card else []})
                what, which = x.get("do") or (None, None)
                if what == "relic":
                    env._set_state(env._auto_resolve(_checked(env._client.request({"cmd": "obtain_relic", "relic": which}))))
                elif what == "rest":
                    env.step(next(iter(env._legal())))
                    at_site = {o["index"]: o["option_id"] for o in env._state["options"]}
                    held = lambda: Counter(bare(c["id"]) for c in env._state["player"]["deck"] if c.get("upgraded"))
                    old, a = held(), next((a for a, c in env._legal().items() if c["action"] == "choose_option" and at_site[c["args"]["option_index"]] == which), None)
                    if a is None:  # nothing left to upgrade
                        return None
                    env.step(a)
                    if which == "SMITH":
                        play(lambda: env._state["decision"] != "map_select")
                        out["smith"] = next(iter(held() - old), None)
                return env._state["player"]
            try:
                if not env._client.alive:
                    env.reset(options={"run_seed": "1"})
                base = world(lambda m: _checked(env._client.request(m)), str(7_000_000 + k), at["first_act"], at["act"] + (at["kind"] == "boss" and at["act"] < 3), os.path.join(here, "base.save"), asc)
                if fight:
                    stand({})
                    env.step(next(iter(env._legal())))
                    if not env._in_combat:
                        raise RuntimeError(f"no fight: {env._state.get('decision')}")
                    here_floor = env.total_floor  # the second of the two last bosses follows the first without a pause
                    _, info, bag = play(lambda: env._in_combat and env.total_floor == here_floor)  # the reward of the fight already holds the next potion
                    dead = info is not None and not info["player_won"]
                    out["hp"], out["potions"] = (0, []) if dead else (env._state["player"]["hp"], bag)
                    out["err"] = info and info["engine_error"]
                    yield out
                    continue
                ways = dict(enumerate(options(at))) if job.get("ways") is None else job["ways"]
                if job.get("ask"):
                    shown = [stand(change)["deck"][-1] for change in options(at)[:-1]]
                    stand({})
                    out["p"] = opinion(env, think, shown, at)
                for j, change in ways.items():
                    if change is None or stand(change) is None:
                        out["won"][j], out["with"][j] = False, False
                        continue
                    out["value"][j], info, _ = play(lambda: True)
                    held = {bare(c.get("id")) for c in ((env._state or {}).get("player") or {}).get("deck") or []}
                    out["won"][j], out["with"][j], out["err"] = bool(info["player_won"]), card in held, info["engine_error"] or out["err"]
            except (GameEngineError, RuntimeError, KeyError, IndexError, StopIteration) as x:
                out["err"] = repr(x)[:300]
                env._client.close()
            yield out
    finally:
        env.close()
        for f in glob.glob(os.path.join(here, "*")):
            os.remove(f)
        os.rmdir(here)


def _checked(r: dict) -> dict:
    if r.get("type") == "error":
        raise RuntimeError(r.get("message"))
    return r


def playable(states: list[dict], known) -> None:
    """Take the cards out of all decks that the installed game does not have."""
    for s in states:
        for x in (s, s["front"] or {}):
            if "deck" in x:
                x["deck"] = [c for c in x["deck"] if known(c)]


def success(r: dict, j: int, card: str | None) -> bool:
    return r["won"][j] and (r["with"][j] or not card)


def gap(rows: list[dict], j: int, i: int, card: str | None) -> tuple[float, float]:
    """How much more often the runs after choice *j* succeed than those after *i*, and its standard error; the worlds are the same."""
    d = np.array([success(r, j, card) - success(r, i, card) for r in rows if j in r["won"] and i in r["won"]], float)
    return (float(d.mean()), float(d.std(ddof=1) / len(d) ** 0.5)) if len(d) > 1 else (0.0, 1.0)


def settled(d: float, se: float) -> bool:
    """More runs would not change the verdict: surely costly, or hardly 3 points."""
    return d + se < 0.03 or d > 4 * se


def fought(at: dict, now: dict, tries: list[dict], goal: str | None) -> tuple[dict, dict | None]:
    """A fight of fights() against the agent's *tries* of it, and what to play on from to learn its cost (None: the agent did no better): way 0 is what
    the player was left with (*now*, the state after that floor), way 1, a function of the world, what the agent was."""
    f, hp, kept = at["next"], np.array([r["hp"] for r in tries]), Counter(at["potions"])
    kept.subtract(now["spent"])
    o = {**{k: at[k] for k in ("floor", "act", "hp", "max_hp")}, "enemy": bare(f["id"]), "room": f["room"], "turns": f["turns"], "used": f["used"], "goal": goal,
         "after": f["hp"], "agent": float(hp.mean()), "low": int(np.quantile(hp, .1)), "high": int(np.quantile(hp, .9)), "died": float((hp == 0).mean()), "runs": len(tries), "gap": None,
         "potions": sum((+kept).values()), "agent_potions": float(np.mean([len(r["potions"]) for r in tries]))}
    left = lambda hp, potions: hp and hp + POTION * potions  # nothing if dead
    o["as_bad"] = float(np.mean([left(r["hp"], len(r["potions"])) <= left(f["hp"], o["potions"]) for r in tries]))
    if not f["hp"]:  # it ended the run: all the agent still wins from the state before it was lost
        return o, {"at": at, 1: lambda k: {}}
    if hp.mean() - f["hp"] + POTION * (o["agent_potions"] - o["potions"]) < 5:
        return o, None
    won = Counter(now["potions"]) - +kept  # the player's state after the fight, with the agent's HP and potions in it
    swap = [{"hp": min(r["hp"], now["max_hp"]), "potions": [*r["potions"], *won.elements()][:now["slots"]]} if r["hp"] else None for r in tries]
    return o, {"at": {**now, "cards": []}, 1: lambda k: swap[k % len(swap)]}


def replay(o: dict, way: dict, k: int) -> dict:
    """The job that plays on after fight *o* in world *k*, from both ways of fought()."""
    return {"at": way["at"], "k": 200_000 + k, "ways": {0: {} if o["after"] else None, 1: way[1](k)}}


def review(run: dict, card: str | None, play, first: int = 60, again: int = 900, kinds: dict[str, str] | None = None, say=print) -> dict:
    """Judge the choices and the fights of *run*. *play*: jobs -> results of play_on(); *kinds*: the cards the game knows and their rarity.
    Every choice and every fight is tried in *first* worlds. Where the agent's way did better than the player's, the two are played
    again in up to *again* new worlds, and only these count: the best of several noisy numbers looks better than it is."""
    states = history(run, lambda i: (kinds or {}).get(i) == "Rare")
    cards_of = lambda deck: Counter((c["id"], c.get("current_upgrade_level") or 0) for c in deck)
    if off := cards_of(states[-1]["deck"]) - cards_of(run["players"][0]["deck"]):
        say(f"The record does not explain the whole final deck; rebuilt differently: {', '.join(bare(i) + '+' * n for i, n in off)}")
    known = lambda c: kinds is None or c["id"] in kinds
    playable(states, known)
    rs, fs = [at for at in rewards(states) if all(map(known, at["cards"]))], fights(states)
    for at in rs:
        at.update(labels=[["card", bare(c["id"]), c.get("current_upgrade_level") or 0] for c in at["cards"]] + [["none", "", 0]], ways=options(at),
                  picked=len(at["cards"]) if at["picked"] is None else at["picked"])
    rs = sorted([*rs, *ancients(states), *rests(states)], key=lambda at: at["floor"])
    judged = {at["floor"] for at in rs}
    between = [s for s in states[:-1] if s["floor"] not in judged]
    has = lambda s, more=(): bool(card) and any(bare(c["id"]) == card for c in [*s["deck"], *more])
    # while the key card is on offer or in the deck a run only counts if it is won with that card in the end; otherwise any win counts
    say(f"{len(rs)} choices, {len(fs)} fights: {(sum(len(at['ways']) for at in rs) + len(between)) * first} runs to finish, {len(fs) * first} fights")
    got, tries = {}, {}
    for r in play([{"at": at, "k": k, "card": card, "ask": k < 8 and "cards" in at, "ways": None if at.get("next") and "ways" not in at else dict(enumerate(at.get("ways", [{}])))}
                   for k in range(first) for at in [*rs, *between, *fs]]):
        (tries if r["fight"] else got).setdefault(r["floor"], []).append(r)
    errors = sum(bool(r["err"]) for x in (got, tries) for rows in x.values() for r in rows)
    got, tries = ({f: [r for r in rows if not r["err"]] for f, rows in x.items()} for x in (got, tries))
    share = lambda f, j=0: float(np.mean([r["won"][j] for r in got[f]]))
    out, more, taken = [], [], {}
    for at in rs:
        ok, want, mine, labels = got.get(at["floor"], []), card if has(at, at.get("cards", ())) else None, at["picked"], at["labels"]
        taken[at["floor"]] = mine
        if at["kind"] == "rest_site":  # the last way is left out if there was nothing to upgrade, or if it is what the player did
            smith = [["rest", "SMITH", x] for x, _ in Counter(r["smith"] for r in ok if r.get("smith")).most_common(1)]
            labels = labels[:-1] + [x for x in smith if x != labels[mine]]
        n = len(labels)
        if n < 2 or len(ok) < 2:
            continue
        rate = [float(np.mean([success(r, j, want) for r in ok])) for j in range(n)]
        best = max((j for j in range(n) if j != mine), key=lambda j: rate[j])
        out.append({**{k: at[k] for k in ("floor", "act", "kind", "hp", "max_hp", "gold")}, "size": len(at["deck"]), "goal": want, "has": has(at),
                    "options": labels, "picked": mine, "best": best, "runs": len(ok),
                    "success": rate, "won": [share(at["floor"], j) for j in range(n)], "value": [float(np.mean([r["value"][j] for r in ok])) for j in range(n)],
                    "agent": np.mean([r["p"] for r in ok if "p" in r], 0).round(4).tolist() if "cards" in at else [], "first_gap": gap(ok, best, mine, want), "gap": None})
        if rate[best] > rate[mine]:
            more.append((out[-1], best, mine, lambda k, at=at, ways={j: at["ways"][j] for j in (mine, best)}: {"at": at, "k": 100_000 + k, "ways": ways}))
    fights_seen = []
    for at in fs:
        if ok := tries.get(at["floor"]):
            o, way = fought(at, states[at["floor"] - 1], ok, card if has(states[at["floor"] - 1]) else None)
            fights_seen.append(o)
            if way and (at["floor"] < len(states) or not o["after"]):
                more.append((o, 1, 0, lambda k, o=o, way=way: replay(o, way, k)))
    rows, done = [[] for _ in more], 0
    for upto in (again // 9, again // 3, again * 2 // 3, again):  # after each part only what is still open goes on
        still = [i for i, (o, a, b, _) in enumerate(more) if not rows[i] or not settled(*gap(rows[i], a, b, o["goal"]))]
        if not still:
            break
        say(f"{len(still)} of them where the agent did better: {2 * len(still) * (upto - done)} more runs")
        for r in play([{**more[i][3](k), "card": card, "id": i} for k in range(done, upto) for i in still]):
            if not r["err"]:
                rows[r["id"]].append(r)
        done = upto
    for (o, a, b, _), ok in zip(more, rows):
        if ok:
            o["gap"], o["again"] = gap(ok, a, b, o["goal"]), len(ok)
            if "options" in o:
                for j in (a, b):
                    o["success"][j], o["won"][j] = float(np.mean([success(r, j, o["goal"]) for r in ok])), float(np.mean([r["won"][j] for r in ok]))
    return {"card": card, "build": run.get("build_id"), "ascension": run["ascension"], "win": run["win"], "floors": len(states), "acts": [len(a) for a in run["map_point_history"]],
            "first": first, "again": again, "errors": errors, "choices": out, "fights": fights_seen,
            # after every floor: how often the run is won, and how often with the key card in the deck
            "curve": [[f, *(float(np.mean([success(r, taken.get(f, 0), c) for r in got[f]])) for c in dict.fromkeys((None, card)))] for f in sorted(got) if got[f]]
            + [[len(states), *(float(run["win"] and (not c or has(states[-1]))) for c in dict.fromkeys((None, card)))]]}


def verdict(o: dict) -> str:
    """costly: the other way did better by more than the noise; luck: so it did, but in a fight that ends as badly in one of ten of the agent's own tries
    or more; close: maybe; fine: no other way did better."""
    d, se = o["gap"] or (0.0, 1.0)
    if d > 3 * se and d >= 0.03:
        return "luck" if o.get("as_bad", 0) >= 0.1 else "costly"
    return "close" if d > se else "fine"


# ---------------------------------------------------------------- the page

TEXT = {"lang": "en", "won": "won", "lost": "lost", "title": "{result} on floor {floors}", "with": "Key card {card}, ", "none": "No card",
        "summary": "{k} of {n} choices and {l} of {m} fights cost the run a clear part of its chances.", "summary_luck": "{h} more fights did too, but the agent often ends them as badly.",
        "about": "Ironclad, Ascension {ascension}, played on {build}.",
        "curve": "Chance to win", "curve2": "How often the agent still wins the run from the state after each floor. Red: the choices and fights that cost the most, up to where the better way would have led.", "curve3": "Dashed: how often it wins with {card} in the deck.",
        "floor": "Floor {floor}", "monster": "Fight", "elite": "Elite", "boss": "Boss", "unknown": "Fight", "ancient": "Ancient", "rest_site": "Rest site", "HEAL": "Rest", "SMITH": "Upgrade {card}", "state": "HP {hp}/{max_hp}, {size} cards",
        "taken": "taken", "agent": "agent {p:.0%}", "synergy": "synergy", "key": "key card", "worst": "What cost the most", "cards": "Card rewards", "fights": "Fights", "ancients": "Relics from the Ancients", "rests": "Rest sites",
        "say_costly": "{best} would have been better by {d:.0f} points (±{e:.0f}).", "say_close": "{best} may have been better: {d:+.0f} points (±{e:.0f}), within the noise.",
        "say_fine": "No other choice did better.", "wins": "Share of runs won", "wins_with": "Share of runs won with {card}",
        "fight": "HP {hp} before, {after} after. The agent keeps {agent:.0f} on average.", "fight_worse": "{as_bad:.0%} of its {runs} tries ended as badly.", "fight_potions": "Potions left: {potions}, agent {agent_potions:.1f}.", "fight_dead": "HP {hp} before. The agent survives {s:.0%} of its {runs} tries.",
        "fight_cost": "Cost: {d:.0f} points (±{e:.0f}).", "fight_luck": "This cost {d:.0f} points (±{e:.0f}), but a hard fight or bad luck is a likelier reason than a mistake.", "you": "you", "band": "agent, 8 of 10 tries", "fights2": "HP left after each fight: the player's (dot) and the agent's from the same state (bar: 8 of 10 tries, line: average).",
        "how": "How to read this", "notes": [
            "A point is one percent of runs won. Every number comes from the agent finishing the run many times: with the same maps and the same luck for each choice, {first} times each. Where the agent's way did better than the player's, both were played up to {again} more times with new luck, until the difference was clear, and only those runs count. A third option keeps the number of its first {first} runs.",
            "While {card} is on offer or in the deck, a run only counts if it is won with that card in the final deck. Otherwise any win counts.",
            "The numbers hold for the agent's play. A player who fights differently can be right to choose differently.",
            "The agent makes the choices that come with a relic, such as the cards to remove. At a rest site the card it would upgrade is listed if it is another one.",
            "One fight can go badly by bad luck alone. It only counts as costly if fewer than one in ten of the agent's tries from the same state ended as badly, with a potion worth 5 HP.",
            "The record of a run does not contain the moves of a fight, the map or the counters of relics. The map gets the rooms the player went through, everything else on it is new, and so are the enemies, events and rewards still to come.",
            "The ± is one standard error. Something counts as costly if the difference is at least 3 points and more than 3 times that error.",
            "The percentage after the word agent is the probability with which the network itself would have taken the card."]}

STYLE = """:root{--ink:#26262b;--soft:#6d6d75;--line:#dcdce0;--paper:#fff;--mine:#2b55b8;--bad:#c22f28;--bar:#c9d4ee}
@media(prefers-color-scheme:dark){:root{--ink:#e4e1d8;--soft:#9a9da6;--line:#33363d;--paper:#14161a;--mine:#7fa5f8;--bad:#f2796d;--bar:#34415f}}
body{font:16px/1.55 system-ui,"Segoe UI","Malgun Gothic",sans-serif;color:var(--ink);background:var(--paper);max-width:760px;margin:40px auto;padding:0 20px}
h1{font-size:30px;line-height:1.25;margin:0 0 6px}h2{font-size:20px;margin:44px 0 8px}p{margin:6px 0}.soft{color:var(--soft)}
svg{width:100%;height:auto;display:block;overflow:visible}svg text{font-size:12px;fill:var(--soft)}
article{border-top:1px solid var(--line);padding:16px 0 18px}article header{display:flex;gap:12px;align-items:baseline;flex-wrap:wrap}
article header b{font-size:17px}.say{margin:4px 0 10px}.say b{font-weight:400}.costly .say b,.costly .cost{color:var(--bad);font-weight:600}
.row{display:grid;grid-template-columns:minmax(9em,15em) 1fr 3.2em 6.5em;gap:10px;align-items:center;margin:5px 0;font-variant-numeric:tabular-nums}
.row i{display:block;height:12px;border-radius:0 4px 4px 0;background:var(--bar)}.row.mine i{background:var(--mine)}.row.mine .name{font-weight:600}
.fight{display:grid;grid-template-columns:4.6em minmax(8em,13em) 1fr 5em 5.5em;gap:10px;align-items:center;margin:7px 0;font-variant-numeric:tabular-nums}
.hp{display:block;position:relative;height:14px;background:linear-gradient(var(--line),var(--line)) 0 50%/100% 1px no-repeat}
.hp i{position:absolute;top:2px;height:10px;border-radius:4px;background:var(--bar)}.hp u{position:absolute;top:0;width:2px;height:14px;background:var(--soft)}
.hp b{position:absolute;top:2px;width:10px;height:10px;margin-left:-5px;border-radius:50%;background:var(--mine);box-shadow:0 0 0 2px var(--paper)}.costly .hp b{background:var(--bad)}
.tag{font-size:13px;color:var(--soft);font-weight:400;margin-left:6px}ul{padding-left:20px}li{margin:6px 0}
@media(max-width:560px){.row{grid-template-columns:1fr 3em;row-gap:2px}.row .track{grid-column:1/3;grid-row:2}.row .agent{display:none}
.fight{grid-template-columns:4.2em 1fr 4.6em}.fight .hp{grid-column:1/4;grid-row:2}.fight .cost{display:none}}"""


def label(o: dict, j: int, card, relic, text: dict = TEXT) -> str:
    """What to call the option *j* of a choice."""
    kind, i, more = o["options"][j]
    return (text["none"] if kind == "none" else card(i) + "+" * more if kind == "card" else relic(i) if kind == "relic" else
            text.get(i, i.title()).format(card=card(more) if more else "").strip())


def points_of(res: dict) -> list[list]:
    """The points of the curve. After a choice that was measured again its new numbers stand, which come from more runs."""
    again = {o["floor"]: o for o in res["choices"] if o["gap"]}
    return [[f, *((o["won"][o["picked"]], *([o["success"][o["picked"]]] if o["goal"] else v[1:])) if (o := again.get(f)) else v)] for f, *v in res["curve"]]


def page(res: dict, card=lambda i: i.replace("_", " ").title(), enemy=lambda i: i.replace("_", " ").title(), relic=lambda i: i.replace("_", " ").title(), text: dict = TEXT) -> str:
    """The review as one HTML page. *card*, *enemy*, *relic*: an id -> what to call it."""
    import html
    partners = set()
    if res["card"]:
        with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sts2_env", "game", "partners.json"), encoding="utf-8") as f:
            partners = set(json.load(f).get(res["card"], {}))
    esc, key = html.escape, card(res["card"]) if res["card"] else ""
    rs, fs = res["choices"], res["fights"]
    points = lambda o: {"d": 100 * o["gap"][0], "e": 100 * o["gap"][1]} if o["gap"] else {"d": 0.0, "e": 0.0}

    def reward(o: dict) -> str:
        v, rows = verdict(o), []
        for j in sorted(range(len(o["success"])), key=lambda j: -o["success"][j]):
            tags = [text["taken"]] * (j == o["picked"])
            if o["options"][j][0] == "card":
                tags += [text["key"]] * (o["options"][j][1] == res["card"]) + [text["synergy"]] * (o["options"][j][1] in partners)
            rows.append(f'<div class="row{" mine" if j == o["picked"] else ""}"><span class=name>{esc(label(o, j, card, relic, text))}' + "".join(f"<span class=tag>{esc(t)}</span>" for t in tags)
                        + f'</span><span class=track><i style="width:{max(100 * o["success"][j], 0.4):.1f}%"></i></span><span>{o["success"][j]:.0%}</span>'
                        + f'<span class="tag agent">{esc(text["agent"].format(p=o["agent"][j])) if o["agent"] else ""}</span></div>')
        what = text["wins_with"].format(card=key) if o["goal"] else text["wins"]
        return (f'<article class={v}><header><b>{esc(text["floor"].format(**o))}</b><span class=soft>{esc(text.get(o["kind"], text["unknown"]))}, {esc(text["state"].format(**o))}</span></header>'
                f'<p class=say><b>{esc(text["say_" + v].format(best=label(o, o["best"], card, relic, text), **points(o)))}</b></p>{"".join(rows)}<span class=tag style="margin:0">{esc(what)}</span></article>')

    def hp(o: dict) -> str:
        at = lambda x: f"{100 * x / o['max_hp']:.1f}%"
        return (f'<span class=hp title="{esc(text["you"])}: {o["after"]}, {esc(text["band"])}: {o["low"]}-{o["high"]}"><i style="left:{at(o["low"])};width:{at(max(o["high"] - o["low"], 1))}"></i>'
                f'<u style="left:{at(o["agent"])}"></u><b style="left:{at(o["after"])}"></b></span>')

    def fight(o: dict) -> str:
        v, say = verdict(o), text["fight"].format(**o) + " " + text["fight_worse"].format(**o) if o["after"] else text["fight_dead"].format(s=1 - o["died"], **o)
        if o["after"] and abs(o["agent_potions"] - o["potions"]) >= 0.5:
            say += " " + text["fight_potions"].format(**o)
        return (f'<article class={v}><header><b>{esc(text["floor"].format(**o))}</b><span class=soft>{esc(text[o["room"]])}, {esc(enemy(o["enemy"]))}</span></header>'
                f'<p class=say>{esc(say)} <b>{esc(text["fight_luck" if v == "luck" else "fight_cost"].format(**points(o)))}</b></p>{hp(o)}</article>')

    bad = sorted((o for o in rs + fs if verdict(o) in ("costly", "luck")), key=lambda o: -o["gap"][0])
    curve, marks = points_of(res), {o["floor"]: (1 + bool(o["goal"]), o["gap"][0]) for o in bad[::-1] if verdict(o) == "costly"}  # on the line that counts what the cost was counted in
    x, y = lambda f: 40 + 690 * (f - 1) / max(res["floors"] - 1, 1), lambda q: 190 - 170 * q
    grid = "".join(f'<path d="M40 {y(q):.0f}H730" stroke="var(--line)"/><text x=32 y={y(q) + 4:.0f} text-anchor=end>{q:.0%}</text>' for q in (0, .5, 1))
    grid += "".join(f'<text x={x(f):.0f} y=212>{esc(text["floor"].format(floor=f))}</text>' for f in [1 + sum(res["acts"][:i]) for i in range(len(res["acts"]))])
    path = lambda n: "M" + "L".join(f"{x(at[0]):.1f} {y(at[n]):.1f}" for at in curve)
    lines = "".join(f'<path d="{path(n)}" fill=none stroke="var(--mine)" stroke-width=2 {"stroke-dasharray=5,4" if n == 2 else ""} />' for n in range(1, len(curve[0])))
    dot = lambda at, n, r, ink: f'<circle cx={x(at[0]):.1f} cy={y(at[n]):.1f} r={r} fill="var({ink})" stroke="var(--paper)" stroke-width=1.5><title>{esc(text["floor"].format(floor=at[0]))}: {at[n]:.0%}</title></circle>'
    dots = "".join(dot(at, n, 3, "--mine") for at in curve for n in range(1, len(at)))
    for at in curve:
        if at[0] in marks:
            n, d = marks[at[0]]
            dots += f'<path d="M{x(at[0]):.1f} {y(at[n]):.1f}V{y(min(at[n] + d, 1)):.1f}m-5 0h10" fill=none stroke="var(--bad)" stroke-width=2 />' + dot(at, n, 5.5, "--bad")
    title = (text["with"].format(card=key) if key else "") + text["title"].format(result=text["won" if res["win"] else "lost"], floors=res["floors"])
    row = lambda o: (f'<div class="fight {verdict(o)}"><span>{esc(text["floor"].format(**o))}</span><span>{esc(enemy(o["enemy"]))}</span>{hp(o)}<span class=soft>{o["hp"]} → {o["after"]}</span>'
                     f'<span class=cost>{"-" + format(100 * o["gap"][0], ".0f") + " ±" + format(100 * o["gap"][1], ".0f") if o in bad else ""}</span></div>')
    count = lambda os, v="costly": sum(verdict(o) == v for o in os)
    parts = [("ancients", [o for o in rs if o["kind"] == "ancient"]), ("rests", [o for o in rs if o["kind"] == "rest_site"]), ("cards", [o for o in rs if o["kind"] not in ("ancient", "rest_site")])]
    return (f'<!DOCTYPE html><html lang={text["lang"]}><meta charset=utf-8><meta name=viewport content="width=device-width"><title>{esc(title)}</title><style>{STYLE}</style>'
            f'<h1>{esc(title[0].upper() + title[1:])}</h1><p>{esc(text["summary"].format(n=len(rs), k=count(rs), m=len(fs), l=count(fs)))}{esc(" " + text["summary_luck"].format(h=count(fs, "luck"))) if count(fs, "luck") else ""}</p><p class=soft>{esc(text["about"].format(**res))}</p>'
            f'<h2>{esc(text["curve"])}</h2><svg viewBox="0 0 740 220" role=img aria-label="{esc(text["curve"])}">{grid}{lines}{dots}</svg>'
            f'<p class=soft>{esc(text["curve2"] + (" " + text["curve3"].format(card=key) if key else ""))}</p>' + (f'<h2>{esc(text["worst"])}</h2>' + "".join(reward(o) if "options" in o else fight(o) for o in bad[:6]) if bad else "")
            + f'<h2>{esc(text["fights"])}</h2><p class=soft>{esc(text["fights2"])}</p>' + "".join(map(row, fs))
            + "".join(f"<h2>{esc(text[name])}</h2>" + "".join(map(reward, os)) for name, os in parts if os)
            + f'<h2>{esc(text["how"])}</h2><ul>' + "".join(f"<li>{esc(n.format(card=key, first=res['first'], again=res['again']))}</li>" for n in text["notes"] if key or "{card}" not in n) + "</ul></html>")


# ---------------------------------------------------------------- the program

def kinds_of(ids: set[str], first: str, ascension: int) -> dict[str, str]:
    """Which of these cards the game knows, and their rarity: read from a deck that holds them all."""
    from sts2_env.game.client import GameClient
    client = GameClient()
    client.start()
    try:
        with tempfile.TemporaryDirectory(prefix="review_") as here:
            d = world(lambda m: _checked(client.request(m)), "1", first, 1, os.path.join(here, "x.save"), ascension)
        d["players"][0]["deck"] = [{"id": i, "floor_added_to_deck": 1} for i in sorted(ids)]
        deck = _checked(client.request({"cmd": "load_save", "json": json.dumps(d)}))["player"]["deck"]
    finally:
        client.close()
    return {"CARD." + bare(c["id"]): c["rarity"] for c in deck if "DEPRECATED" not in c["id"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", help="a .run file, or 'last' for the newest Ironclad run")
    ap.add_argument("--card", help="the key card the deck was meant to be built around")
    ap.add_argument("--first", type=int, default=60, help="runs for each choice"), ap.add_argument("--again", type=int, default=900, help="most runs for each of the two that are compared again")
    ap.add_argument("--ckpt", default="models/ironclad_a10.pt"), ap.add_argument("--engines", type=int, default=44), ap.add_argument("--out", default="output/reviews")
    a = ap.parse_args()
    from battle_log import _table, find_card
    import eval_rules as er
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("STS2_REUSE_RUNS", "500")
    er.at_home(os.getcwd())
    path, run = next(recorded([a.run] if a.run != "last" else HISTORY), (None, None))
    if not run:
        raise SystemExit("No single-player Ironclad run found. The model only plays the Ironclad.")
    os.makedirs(a.out, exist_ok=True)
    states, names = history(run), {k: _table(k) for k in ("cards", "encounters", "relics")}
    kinds = kinds_of({c["id"] for s in states for c in [*s["deck"], *(x["card"] for x in s["offered"])]}, states[0]["first_act"], run["ascension"])
    play = lambda jobs: er.on_gpu(a.ckpt, jobs, run["ascension"], set(), a.engines, play_on) if a.engines else play_on(iter(jobs), run["ascension"], set(), er.own_model(a.ckpt))
    res = review(run, find_card(a.card) if a.card else None, play, a.first, a.again, kinds, lambda s: print(s, flush=True))
    name = os.path.join(a.out, os.path.splitext(os.path.basename(path))[0] + (f"_{res['card']}" if res["card"] else ""))
    with open(name + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    called = lambda table: lambda i: names[table].get(i + ".title", i)
    with open(name + ".html", "w", encoding="utf-8") as f:
        f.write(page(res, called("cards"), called("encounters"), called("relics")))
    for o in sorted(res["choices"] + res["fights"], key=lambda o: o["floor"]):
        d, se = o["gap"] or o.get("first_gap") or (0.0, 0.0)
        title = lambda j: label(o, j, called("cards"), called("relics"))
        what = (f"{title(o['picked'])} {o['success'][o['picked']]:.0%}, best other {title(o['best'])} {o['success'][o['best']]:.0%}" if "options" in o else
                f"{called('encounters')(o['enemy'])}: HP {o['hp']} -> {o['after']}, agent {o['agent']:.0f} ({o['low']}-{o['high']}), {o['as_bad']:.0%} as badly")
        print(f"floor {o['floor']:>2} {verdict(o):<7}{what} ({100 * d:+.1f} +-{100 * se:.1f} points)")
    if res["errors"]:
        print(f"{res['errors']} runs ended with an engine error and were left out.")
    print(os.path.abspath(name + ".html"))


if __name__ == "__main__":
    main()
