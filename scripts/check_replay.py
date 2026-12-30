"""Cards that are carried out more than once, and the card known to be on top of the draw pile, on the real engine (12-24, from the
handoff of that day: a Strike after Soldier's Stew was announced with 6 damage and did 12). From the repository root, one minute:

    STS2_CLI_DIR=<engine> STS2_DOTNET=<.NET 9 dotnet.exe> python scripts/check_replay.py [SAVE of a run with Glam or Spiral cards ...]

Every Ironclad card (STS2_CHARACTER=Silent: every card of the Silent) is played once alone and once after a Duplicator: what the network is told (_forecast: damage to the target, block)
against what happens. Then Soldier's Stew, Throwing Axe (the first card of a fight), One-Two Punch (attacks only), Headbutt, and with
saves: an enchanted card repeats as long as it says so (Glam once a fight, Spiral always)."""
import logging, os, sys

sys.path.insert(0, os.getcwd())
logging.disable(logging.WARNING)
from sts2_env.game.client import GameClient
from sts2_env.game.entities import TOP, encode_entities
from sts2_env.game.env import legal_actions
from sts2_env.game.rollout_worker import COMMIT_SKIP, commit_pool

g = GameClient(timeout=60)
bad = []


def fight(deck, potions=(), relics=(), seed="REPLAY1"):
    g.request({"cmd": "start_run", "character": os.environ.get("STS2_CHARACTER", "Ironclad"), "seed": seed, "ascension": 0})
    g.request({"cmd": "set_player", "hp": 300, "max_hp": 300, "potions": list(potions), "deck": list(deck)})
    for r in relics:
        g.request({"cmd": "obtain_relic", "relic": r})
    s = g.request({"cmd": "enter_room", "type": "combat", "encounter": "KNOWLEDGE_DEMON_BOSS"})
    assert s.get("decision") == "combat_play", (s.get("message"), (s.get("stack_trace") or "")[:900])
    return s


def act(name, **args):
    s = g.request({"cmd": "action", "action": name, "args": args})
    while s.get("decision") == "card_select":  # the card asks for others: the first ones
        s = g.request({"cmd": "action", "action": "select_cards", "args": {"indices": ",".join(map(str, range(max(1, s.get("min_select") or 0))))}})
    return s


def told(s, card):
    """(damage to the target, block, repeats) the network is told about hand card *card* played at the first enemy."""
    legal = legal_actions(s)
    e = encode_entities(s, legal)
    for k, a in enumerate(e["cand_action"]):
        m = legal[int(a)]
        if m["action"] == "play_card" and m["args"]["card_index"] == card["index"]:
            f = e["cand_num"][k] * 30
            return round(float(f[0])), round(float(f[3] + f[4])), (card.get("stats") or {}).get("replays", 0)


def play(s, card):
    """The same three as they happen (repeats: plays of this card beyond the first, not asked)."""
    args = {"card_index": card["index"], **({"target_index": 0} if card["target_type"] == "AnyEnemy" else {})}
    t = act("play_card", **args)
    if not t.get("enemies"):
        return None, t
    return (sum(e["hp"] + e["block"] for e in s["enemies"]) - sum(e["hp"] + e["block"] for e in t["enemies"]), t["player"]["block"] - s["player"]["block"]), t


def find(s, name):
    return next((c for c in s.get("hand") or [] if c["id"] == "CARD." + name), None)


def expect(what, seen, wanted):
    ok = seen == wanted
    print(f"{'ok  ' if ok else 'BAD '} {what}: {seen}" + ("" if ok else f", expected {wanted}"))
    if not ok:
        bad.append(what)


g.start()
try:
    off, checked = {}, 0
    for name in sorted({*commit_pool(), *COMMIT_SKIP} | {"STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "BASH"}):
        for twice in (False, True):
            s = fight([name] + ["DEFEND_IRONCLAD"] * 4, ["DUPLICATOR"] if twice else [])
            if twice:
                s = act("use_potion", potion_index=0)
            c = find(s, name)
            said = told(s, c)
            if said is None:
                continue  # cannot be played
            real, _ = play(s, c)
            if real is None:
                continue
            checked += 1
            if said[2] != twice:
                bad.append(f"{name}: repeats {said[2]} with{'' if twice else 'out'} a Duplicator")
            if said[:2] != real:
                off.setdefault(name, {})["twice" if twice else "once"] = (said[:2], real)
    print("announced (damage, block) -> happened, where they differ:")
    for name, d in off.items():
        print("  ", name, {k: f"{a} -> {b}" for k, (a, b) in d.items()})
    print(f"{checked} plays, {len(off)} cards differ, {sum('twice' in d and 'once' not in d for d in off.values())} of them only when carried out twice")

    s = fight(["STRIKE_IRONCLAD"] * 6, ["SOLDIERS_STEW"])
    s = act("use_potion", potion_index=0)
    c = find(s, "STRIKE_IRONCLAD"); said = told(s, c); real, s = play(s, c)
    expect("Soldier's Stew, a Strike (damage, repeats)", (said[0], said[2], real[0]), (12, 1, 12))

    s = fight(["STRIKE_IRONCLAD"] * 6, relics=["THROWING_AXE"])
    for i, wanted in enumerate(((12, 1, 12), (6, 0, 6))):
        c = find(s, "STRIKE_IRONCLAD"); said = told(s, c); real, s = play(s, c)
        expect(f"Throwing Axe, card {i + 1} of the fight", (said[0], said[2], real[0]), wanted)

    s = fight(["ONE_TWO_PUNCH", "STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "STRIKE_IRONCLAD", "DEFEND_IRONCLAD"])
    _, s = play(s, find(s, "ONE_TWO_PUNCH"))
    expect("One-Two Punch, repeats of (Strike, Defend)", tuple(told(s, find(s, n))[2] for n in ("STRIKE_IRONCLAD", "DEFEND_IRONCLAD")), (1, 0))
    _, s = play(s, find(s, "STRIKE_IRONCLAD"))
    expect("... and after the Strike", told(s, find(s, "STRIKE_IRONCLAD"))[2], 0)

    top = lambda s: [round(float(e["tok_num3"][i][TOP]), 2) for e in [encode_entities(s, legal_actions(s))] for i in range(len(e["tok_type"])) if e["tok_num3"][i][TOP]]
    s = fight(["BASH", "HEADBUTT", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD"] + ["STRIKE_IRONCLAD"] * 5, seed="REPLAY3")
    for _ in range(12):  # turns until Bash is played and Headbutt can fetch it
        if find(s, "BASH") and s["energy"] >= 2:
            _, s = play(s, find(s, "BASH"))
        if find(s, "HEADBUTT") and s["energy"] >= 1 and s["discard_pile_count"]:
            break
        s = act("end_turn")
    expect("no card known before Headbutt", (s.get("known_top"), top(s)), (None, []))
    s = g.request({"cmd": "action", "action": "play_card", "args": {"card_index": find(s, "HEADBUTT")["index"], "target_index": 0}})
    fetched = "Headbutt had one card to fetch"
    if s.get("decision") == "card_select":
        fetched = s["cards"][0]["id"]
        s = act("select_cards", indices="0")
    known = [c["id"] for c in s.get("known_top") or []]
    print("     Headbutt fetched", fetched, "known on top", known)
    expect("one card known after Headbutt", (len(known), top(s)), (1, [1.0]))
    g.request({"cmd": "reseed", "seed": 7})  # what the look-ahead does to its copies: the seen card stays on top, the rest is shuffled anew
    s = act("end_turn")
    expect("it is the first card drawn, also after new dice, and nothing is known any more", (s["hand"][0]["id"], s.get("known_top")), (known[0], None))

    for path in sys.argv[1:]:
        s = g.request({"cmd": "load_save", "json": open(path, encoding="utf-8").read(), "lang": "en"})
        used = {}
        for _ in range(60):
            if s.get("decision") == "map_select":
                s = act("select_map_node", **{k: s["choices"][0][k] for k in ("col", "row")})
            if s.get("decision") != "combat_play":
                break
            c = next((c for c in s["hand"] if c.get("enchantment") in ("Glam", "Spiral") and c["can_play"]), None) or next((c for c in s["hand"] if c["can_play"] and c["type"] == "Attack"), None)
            if c is None or s["energy"] <= 0:
                s = act("end_turn")
                continue
            if c.get("enchantment") in ("Glam", "Spiral"):
                used.setdefault((c["enchantment"], c["id"]), []).append((c.get("stats") or {}).get("replays", 0))
            _, s = play(s, c)
        print("    ", os.path.basename(path), {" ".join(k): v for k, v in used.items()})
finally:
    g.close()
print("BAD: " + "; ".join(bad) if bad else "ALL AS TOLD")
sys.exit(bool(bad))
