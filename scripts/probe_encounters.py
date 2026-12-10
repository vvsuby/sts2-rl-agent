"""Fight chosen encounters directly (engine ``enter_room``) and print what the engine shows of
the enemies and what the shaping pays: enemies appearing / disappearing, HP going up, the
largest step reward. For enemies with odd rules (revive, escape, summons, sentinel HP).

    python scripts/probe_encounters.py --ckpt runs/teacher/last.pt DECIMILLIPEDE_ELITE TEST_SUBJECT_BOSS
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_entity import collate, load  # noqa: E402

from sts2_env.game.env import STS2GameEnv  # noqa: E402


def view(state: dict) -> list[tuple]:
    return [(e.get("name"), e.get("hp"), e.get("max_hp"), e.get("move_id"),
             tuple(sorted(p.get("name") or "" for p in e.get("powers") or [])))
            for e in state.get("enemies") or []]


def probe(env, model, encounter: str, room: str, hp: int, seed: str, max_steps: int) -> None:
    env.reset(options={"run_seed": seed})
    env._client.request({"cmd": "set_player", "hp": hp, "max_hp": hp})
    env._set_state(env._auto_resolve(env._client.request({"cmd": "enter_room", "type": room, "encounter": encounter})))
    env._prev_enemy_hp, env._prev_enemies, env._prev_in_combat = env._enemy_hp(), env._state.get("enemies") or [], env._in_combat
    print(f"\n=== {encounter}: {view(env._state)}")
    prev, rmax, events, r = view(env._state), 0.0, [], 0.0
    for step in range(max_steps):
        if env._state.get("decision") != "combat_play" and not env._in_combat:
            print(f"  combat over at step {step}: decision={env._state.get('decision')}, last enemies {[(x[0], x[1], x[3]) for x in prev]}, last r={r:+.3f}")
            break
        e = env.entities()
        if len(e["cand_action"]):
            with torch.no_grad():
                logits, _ = model(collate([e], "cpu"))
            a = int(e["cand_action"][int(logits[0].argmax())])
        else:
            a = int(np.flatnonzero(env.action_masks())[0])
        _, r, term, trunc, info = env.step(a)
        rmax = max(rmax, abs(r))
        cur = view(env._state) if env._state.get("decision") == "combat_play" else prev
        names_prev, names_cur = Counter(x[0] for x in prev), Counter(x[0] for x in cur)
        if names_prev != names_cur:
            gone = [x for x in prev if (names_prev - names_cur)[x[0]]]
            events.append(f"step {step}: {dict(names_prev)} -> {dict(names_cur)}; left with {[(x[0], x[1], x[3]) for x in gone]}; r={r:+.3f}")
        for x, y in zip(prev, cur):
            if x[0] == y[0] and (y[1] or 0) > (x[1] or 0):
                events.append(f"step {step}: {y[0]} HP {x[1]} -> {y[1]} (move {y[3]}, powers {y[4]}); r={r:+.3f}")
        prev = cur
        if term or trunc:
            print(f"  run ended: won={info.get('player_won')} error={info.get('engine_error')}")
            break
    for ev in events[:12]:
        print("  " + ev)
    print(f"  largest |step reward| {rmax:.3f}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("encounters", nargs="+")
    p.add_argument("--ckpt", default="runs/teacher/last.pt")
    p.add_argument("--room", default="combat", help="engine room type: combat (monster/elite/boss all work)")
    p.add_argument("--hp", type=int, default=999, help="player HP, so the fight lasts long enough to see revives")
    p.add_argument("--seed", default="5")
    p.add_argument("--max-steps", type=int, default=400)
    a = p.parse_args()
    logging.disable(logging.WARNING)
    model = load(a.ckpt).eval()
    env = STS2GameEnv(character_id="Ironclad", ascension_level=10, max_acts=3, reward_shaping=True)
    try:
        for enc in a.encounters:
            try:
                probe(env, model, enc, a.room, a.hp, a.seed, a.max_steps)
            except Exception as exc:  # one broken encounter should not hide the others
                print(f"\n=== {enc}: failed: {exc!r}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
