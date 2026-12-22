"""Engine check for combat search (plan S5), no model: STS2_CLI_DIR must point at the engine with
keep_room_saves / get_room_save / reseed.

1. replay: the room save + the same commands rebuild the real fight exactly (state JSON equal);
2. control: without reseed, one more turn stays equal (the engine is deterministic);
3. reseed: after reseed the draw order, the next hand and the enemies' next rolls differ from the real run;
4. ... and so does the order of the relics to come, which the game shuffles once at the start of a run.
Run from the repository root:  python scripts/search_engine_check.py SEED [N_ACTIONS] [FIGHT] [N_RESEEDS]
(STS2_CLI_DIR at an engine built with patches/sts2-cli-search.patch)."""
import copy
import json
import logging
import os
import random
import sys
import tempfile

sys.path.insert(0, ".")
logging.disable(logging.WARNING)
from sts2_env.game.client import GameClient  # noqa: E402
from sts2_env.game.env import STS2GameEnv  # noqa: E402

seed, n_actions = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3
WHICH = int(sys.argv[3]) if len(sys.argv) > 3 else 1
VOLATILE = ("route_here",)  # added by the env (from get_map), not part of the engine state


def strip(s):
    return {k: v for k, v in s.items() if k not in VOLATILE}


def diff(a, b):
    return [k for k in sorted(set(a) | set(b)) if json.dumps(a.get(k), sort_keys=True) != json.dumps(b.get(k), sort_keys=True)]


env = STS2GameEnv(character_id="Ironclad", ascension_level=10, max_acts=3)
env.reset(options={"run_seed": seed})
real = env._client
log = []
send = real.request


def recorder(cmd):
    if cmd.get("action") == "select_map_node":
        log.clear()
    log.append(copy.deepcopy(cmd))
    return send(cmd)


real.request = recorder
print("keep_room_saves:", send({"cmd": "keep_room_saves", "on": True}))
rng = random.Random(0)
fights, done = 0, False
for _ in range(3000):
    s = env._state or {}
    if s.get("decision") == "combat_play" and s.get("round") == 1 and not done:
        fights += 1
        if fights == WHICH:  # the fight to test (1 = the first of the run)
            for _ in range(n_actions):  # play a few cards of round 1 (random but reproducible)
                legal = [k for k, c in env._legal().items() if c.get("action") == "play_card"]
                if not legal or (env._state or {}).get("decision") != "combat_play":
                    break
                env.step(int(rng.choice(legal)))
            done = True
            break
        while (env._state or {}).get("decision") == "combat_play" and not (env._state or {}).get("game_over"):
            legal = env._legal()
            plays = [k for k, c in legal.items() if c.get("action") == "play_card"]
            k = rng.choice(plays) if plays and rng.random() < 0.8 else next((k for k, c in legal.items() if c.get("action") == "end_turn"), next(iter(legal)))
            _, _, term, trunc, _ = env.step(int(k))
            if term or trunc:
                raise SystemExit("run ended before the fight to test")
        continue
    legal = env._legal()
    _, _, term, trunc, _ = env.step(int(next(iter(legal))))
    if term or trunc:
        raise SystemExit("run ended before the fight to test")
target = env._state
print(f"real run: floor {env.total_floor}, {len(log)} commands since the map move:", [c.get("action") for c in log])
room = send({"cmd": "get_room_save"})
assert room.get("type") == "room_save", room
print("room save:", len(room["json"]), "chars at", (room["col"], room["row"]))
engine_log = [json.loads(a) for a in room.get("actions") or []]
print("engine's own action log equals the recorded commands:", engine_log == log, f"({len(engine_log)} vs {len(log)})")


def rebuild():
    c = GameClient(timeout=30.0)
    c.start()
    st = c.request({"cmd": "load_save", "json": room["json"]})
    if st.get("decision") == "map_select" and (not engine_log or engine_log[0].get("action") != "select_map_node"):
        st = c.request({"cmd": "action", "action": "select_map_node", "args": {"col": room["col"], "row": room["row"]}})
    for cmd in engine_log:
        st = c.request(cmd)
    return c, st


# 1. replay
b, st = rebuild()
d = diff(strip(target), strip(st))
print("1. replay equal:", not d, "| differing keys:", d)
for k in d[:3]:
    print("   real", k, json.dumps(target.get(k), ensure_ascii=False)[:300])
    print("   copy", k, json.dumps(st.get(k), ensure_ascii=False)[:300])

# 2. control: one more turn without reseed
end = {"cmd": "action", "action": "end_turn"}
after_real = send(end)
after_copy = b.request(end)
d2 = diff(strip(after_real), strip(after_copy))
print("2. after end_turn, no reseed, equal:", not d2, "| differing keys:", d2)
b.close()


def view(s):
    return {"hand": sorted(c.get("id") for c in s.get("hand") or []),
            "intents": [[(i.get("type"), i.get("damage"), i.get("hits")) for i in e.get("intents") or []] for e in s.get("enemies") or []]}


def turns(c, n=3):  # the next n turns' hands and enemy intents, ending each turn at once
    out = []
    for _ in range(n):
        st = c.request(end)
        if st.get("decision") != "combat_play":
            break
        out.append(view(st))
    return out


print("   enemies' forecast in the real fight:", [[(m.get("id"), m.get("random"), m.get("prob")) for m in e.get("next_moves") or []] for e in target.get("enemies") or []])
c0, _ = rebuild()
real_turns = turns(c0)  # the real run's next turns (the engine is deterministic: check 2)
c0.close()
print("   real next turns:", real_turns)
same_hand = same_intents = total = 0
for r in range(int(sys.argv[4]) if len(sys.argv) > 4 else 6):
    c, st = rebuild()
    rr = c.request({"cmd": "reseed", "seed": 1000 + r})
    tt = turns(c)
    c.close()
    for a, b2 in zip(tt, real_turns):
        total += 1
        same_hand += a["hand"] == b2["hand"]
        same_intents += a["intents"] == b2["intents"]
    print(f"3. reseed {1000 + r} ({rr.get('reshuffled')} cards reshuffled): " + " | ".join(
        f"turn {k + 2}: hand {'=' if a['hand'] == b2['hand'] else 'differs'}, intents {'=' if a['intents'] == b2['intents'] else 'differ'}"
        for k, (a, b2) in enumerate(zip(tt, real_turns))))
bags = []
for r in (None, 1000, 1001):
    c, st = rebuild()
    if r is not None:
        c.request({"cmd": "reseed", "seed": r})
    with tempfile.TemporaryDirectory() as tmp:
        c.request({"cmd": "write_continue_save", "path": os.path.join(tmp, "x.save")})
        save = json.load(open(os.path.join(tmp, "x.save"), encoding="utf-8"))
    c.close()
    bags.append([save["shared_relic_grab_bag"], save["players"][0]["relic_grab_bag"]])
flat = lambda x: sorted(json.dumps(x).replace('"', "").replace("[", " ").replace("]", " ").replace(",", " ").split())
print("4. relics to come: same ones", all(flat(b) == flat(bags[0]) for b in bags), "| another order each time", len({json.dumps(b) for b in bags}) == 3)
print(f"summary: replay {'OK' if not d else 'DIFFERS'}, control {'OK' if not d2 else 'DIFFERS'}, "
      f"turns compared {total}: hands equal to the real run {same_hand}, enemy intents equal {same_intents}")
env.close()
