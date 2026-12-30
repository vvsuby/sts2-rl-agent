"""Rules that live in the game's screens, not in its rules code, pressed one by one on the engine: a headless engine lacks them
until its host adds them (12-24: five of them had made every win rate too high; 12-28: four choices were missing).

    python scripts/check_screens.py          (one engine, about a minute; needs STS2_CLI_DIR and STS2_DOTNET)

Prints one line per rule and ALL AS IN THE GAME, or exits with 1."""
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.disable(logging.WARNING)
from sts2_env.game.client import GameClient

c = GameClient()
bad = []


def do(action, **args):
    return ask({"cmd": "action", "action": action, "args": args})


def ask(cmd):
    r = c.request(cmd)
    if r.get("type") == "error":
        raise RuntimeError(f"{cmd}: {r.get('message')}")
    return r


def start(seed="7", **player):
    ask({"cmd": "start_run", "character": "Ironclad", "seed": seed, "ascension": 10})
    if player:
        ask({"cmd": "set_player", **player})


def names(things):
    return [str(x.get("id")).split(".")[-1] for x in things or []]


def fight(s=None):
    """Win a plain fight with a deck that cannot lose it (from the map *s*: the first room it leads to); the first decision after it."""
    ask({"cmd": "set_player", "deck": ["BLUDGEON"] * 12, "hp": 80, "max_hp": 80})
    return win(do("select_map_node", col=s["choices"][0]["col"], row=s["choices"][0]["row"]) if s else
               ask({"cmd": "enter_room", "type": "combat", "encounter": "SHRINKER_BEETLE_WEAK"}))


def win(s):
    """Fight on from *s*; the first decision after the fight."""
    for _ in range(60):
        if s.get("decision") != "combat_play":
            return s
        card = next((x for x in s["hand"] if x.get("can_play")), None)
        s = do("play_card", card_index=card["index"], target_index=0) if card else do("end_turn")
    raise RuntimeError("the fight does not end")


def rule(name, ok, seen):
    print(f"{'ok ' if ok else 'BAD'} {name}: {seen}", flush=True)
    if not ok:
        bad.append(name)


c.start()
try:
    # A shop removes one card
    start(gold=999)
    s = ask({"cmd": "enter_room", "type": "shop"})
    n = len(s["player"]["deck"])
    s = do("select_cards", indices="0") if do("remove_card").get("decision") == "card_select" else {}
    rule("a shop removes one card", len(s["player"]["deck"]) == n - 1 and s.get("card_removal_cost") is None, f"{n} -> {len(s['player']['deck'])} cards, price now {s.get('card_removal_cost')}")

    # A potion reward with a full belt: leave it, or take it for one of those held (Cauldron: five potions)
    start(potions=["FIRE_POTION", "BLOCK_POTION"])
    s = ask({"cmd": "obtain_relic", "relic": "CAULDRON"})
    belt, offer = names(s["player"]["potions"]), names([s.get("potion") or {}])
    rule("a full belt is asked about", s.get("decision") == "potion_reward" and len(belt) == 2, f"{s.get('decision')}, holds {belt}, offered {offer}")
    s = do("take_potion", potion_index=0)
    now = names(s["player"]["potions"])
    rule("the new potion takes the slot", now.count(offer[0]) > belt.count(offer[0]) or offer[0] in belt, f"{belt} -> {now}")
    left = 0
    while s.get("decision") == "potion_reward" and left < 9:
        s, left = do("skip_potion"), left + 1
    rule("the other four can be left", left == 4 and names(s["player"]["potions"]) == now, f"{left} left, holds {names(s['player']['potions'])}, then {s.get('decision')}")
    start(potions=["BLOOD_POTION", "BLOCK_POTION"], hp=30, max_hp=80)
    ask({"cmd": "obtain_relic", "relic": "CAULDRON"})
    s = do("take_potion", potion_index=0)
    rule("a healing potion is drunk, not thrown away", s["player"]["hp"] == 46, f"30 -> {s['player']['hp']} HP")
    start(potions=["FIRE_POTION", "BLOCK_POTION"])
    ask({"cmd": "obtain_relic", "relic": "WHITE_BEAST_STATUE"})  # every fight pays a potion
    s = fight()
    rule("also after a fight, before the cards", s.get("decision") == "potion_reward" and do("skip_potion").get("decision") == "card_reward", s.get("decision"))

    start(potions=["FIRE_POTION", "BLOCK_POTION"], hp=30, max_hp=80)
    ask({"cmd": "obtain_relic", "relic": "TINY_MAILBOX"})  # resting pays two potions
    ask({"cmd": "enter_room", "type": "rest_site"})
    s = do("choose_option", option_index=0)
    seen = [s.get("decision")]
    while s.get("decision") == "potion_reward":
        s = do("skip_potion")
        seen.append(s.get("decision"))
    rule("Tiny Mailbox's potions are asked about at the fire", seen == ["potion_reward", "potion_reward", "map_select"], seen)

    start(potions=["FIRE_POTION", "BLOCK_POTION"], deck=["BLUDGEON"] * 12)
    ask({"cmd": "enter_room", "type": "event", "event": "BATTLEWORN_DUMMY"})
    seen = [win(do("choose_option", option_index=0)).get("decision"), do("skip_potion").get("decision")]  # the first dummy pays a potion
    rule("Battleworn Dummy's potion is asked about before the map", seen == ["potion_reward", "map_select"], seen)

    # The Fake Merchant sells
    start(gold=500)
    s = ask({"cmd": "enter_room", "type": "event", "event": "FAKE_MERCHANT"})
    goods = s.get("relics") or []
    rule("the Fake Merchant sells six relics", s.get("decision") == "shop" and len(goods) == 6 and all(x["id"].startswith("RELIC.FAKE_") for x in goods),
         [(x, g["cost"]) for x, g in zip(names(goods), goods)])
    s = do("buy_relic", relic_index=2)
    while s.get("decision") not in ("shop", "map_select"):
        s = do("skip_select")
    rule("and takes the price", s["player"]["gold"] == 500 - goods[2]["cost"] and names(goods)[2] in names(s["player"]["relics"]), f"gold {s['player']['gold']}, stock {[g['is_stocked'] for g in s.get('relics') or []]}")
    rule("and can be left", do("leave_room").get("decision") == "map_select", "")

    # What a card reward shows is what the deck gets
    start("9")
    ask({"cmd": "obtain_relic", "relic": "TOXIC_EGG"})  # Skills come upgraded
    s = fight()
    while s.get("decision") == "potion_reward":
        s = do("skip_potion")
    offer = [(x, c["type"] == "Skill", c.get("upgraded")) for x, c in zip(names(s["cards"]), s["cards"])]
    k = next(i for i, x in enumerate(offer) if x[1])
    s = do("select_card_reward", card_index=k)
    rule("an upgraded offer says so", all(x[1] == x[2] for x in offer) and s["player"]["deck"][-1]["upgraded"], offer)

    # The other buttons of a card reward
    start()
    ask({"cmd": "obtain_relic", "relic": "DRIFTWOOD"})
    s = fight()
    while s.get("decision") == "potion_reward":
        s = do("skip_potion")
    first = names(s.get("cards"))
    options, s = s.get("other_options"), do("card_reward_option", option="REROLL")
    rule("Driftwood rerolls once", options == ["REROLL"] and s.get("decision") == "card_reward" and names(s["cards"]) != first and not s.get("other_options"),
         f"{first} -> {names(s.get('cards'))}, then {s.get('other_options')}")
    n = len(s["player"]["deck"])
    s = do("select_card_reward", card_index=0)
    rule("and the new cards can be taken", len(s["player"]["deck"]) == n + 1, s.get("decision"))
    start()
    ask({"cmd": "obtain_relic", "relic": "PAELS_WING"})
    seen, s = [], None
    for _ in range(2):  # (the first room of an act is a fight)
        s = fight(s)
        while s.get("decision") == "potion_reward":
            s = do("skip_potion")
        n, options = len(s["player"]["relics"]), s.get("other_options")
        s = do("card_reward_option", option="SACRIFICE")
        while s.get("decision") == "card_select":
            s = do("select_cards", indices="0")
        seen.append((options, n, len(s["player"]["relics"]), s.get("decision")))
    rule("Pael's Wing: every second sacrifice gives a relic", [x[0] for x in seen] == [["SACRIFICE"]] * 2 and seen[0][2] == seen[0][1] and seen[1][2] == seen[1][1] + 1, seen)

    # A choice inside an effect waits for the rest of that moment
    seen = []
    for relics in (["GAMBLING_CHIP", "VERY_HOT_COCOA"], ["TOASTY_MITTENS", "CROSSBOW"]):
        start()
        for r in relics:
            ask({"cmd": "obtain_relic", "relic": r})
        s = ask({"cmd": "enter_room", "type": "combat", "encounter": "SHRINKER_BEETLE_WEAK"})
        seen.append((s.get("decision"), s.get("energy"), len(s.get("cards") or [])))
    rule("Gambling Chip asks after Very Hot Cocoa's energy came, Toasty Mittens after Crossbow's card",
         seen == [("card_select", 7, 5), ("card_select", 3, 6)], seen)

    # A card reward is over once its card is taken
    start()
    s, taken = None, 0
    for _ in range(2):
        s = fight(s)
        while s.get("decision") in ("potion_reward", "card_reward"):
            taken += s["decision"] == "card_reward"
            s = do("select_card_reward", card_index=0) if s["decision"] == "card_reward" else do("skip_potion")
    before = ask({"cmd": "get_rng"})["player_rewards"]
    ask({"cmd": "obtain_relic", "relic": "WING_CHARM"})
    after = ask({"cmd": "get_rng"})["player_rewards"]
    rule("Wing Charm rolls no dice for cards taken before it", taken == 2 and after == before, f"{taken} taken, {before} -> {after}")
finally:
    c.close()
print("ALL AS IN THE GAME" if not bad else f"NOT AS IN THE GAME: {bad}")
sys.exit(bool(bad))
