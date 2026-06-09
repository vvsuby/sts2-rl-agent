"""Measure deepcopy cost of combat / run_manager state.

If deepcopy is fast enough, we can add 1-step lookahead (each candidate card
play -> simulate -> score the resulting state) to the heuristic bot.

Usage::

    python scripts/measure_deepcopy.py
"""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path


def main() -> int:
    sys.path.insert(0, str(Path.cwd()))
    from sts2_env.gym_env.run_env import STS2RunEnv
    from sts2_env.heuristic_bot import HeuristicBot
    from sts2_env.run.run_manager import RunManager

    env = STS2RunEnv(
        character_id="Ironclad", max_acts=1,
        reward_shaping=True,
        include_deck_features=True, include_deck_upgrade_counts=True,
        include_map_options=True, include_enemy_rich_features=True,
        include_pile_contents=True, include_map_lookahead=True,
        include_future_intents=True,
    )
    bot = HeuristicBot()
    env.reset(seed=42)

    # Step until we hit the first combat
    while env._mgr.phase != RunManager.PHASE_COMBAT:
        a = bot.select(env)
        _, _, term, trunc, _ = env.step(a)
        if term or trunc:
            print("Episode ended before combat", file=sys.stderr)
            return 1

    combat = env._mgr.get_combat_state()
    mgr = env._mgr
    print(f"In combat: {len(combat.enemies)} enemies, hand={len(combat.hand)}")

    # Measure deepcopy of combat
    N = 100
    t0 = time.perf_counter()
    for _ in range(N):
        _ = copy.deepcopy(combat)
    dt_combat = (time.perf_counter() - t0) * 1000 / N
    print(f"deepcopy(combat) : {dt_combat:.2f} ms (avg of {N})")

    # Measure deepcopy of mgr
    t0 = time.perf_counter()
    for _ in range(N):
        _ = copy.deepcopy(mgr)
    dt_mgr = (time.perf_counter() - t0) * 1000 / N
    print(f"deepcopy(mgr)    : {dt_mgr:.2f} ms (avg of {N})")

    # Measure full simulation step: deepcopy + take action + restore
    valid_actions = [i for i, m in enumerate(env.action_masks()) if m == 1]
    print(f"Valid actions: {len(valid_actions)}")
    a = valid_actions[1] if len(valid_actions) > 1 else valid_actions[0]

    t0 = time.perf_counter()
    for _ in range(N):
        sim_combat = copy.deepcopy(combat)
        # We can't easily "take_action" on a copied combat without the mgr;
        # just measure the copy cost.
    dt_sim = (time.perf_counter() - t0) * 1000 / N
    print(f"deepcopy only    : {dt_sim:.2f} ms")

    # Try cloning mgr + taking an action through it
    t0 = time.perf_counter()
    for _ in range(N):
        sim_mgr = copy.deepcopy(mgr)
        # take_action via the env-style action int requires layout knowledge,
        # but we can call mgr.take_action with a manually-built dict.
        sim_actions = sim_mgr.get_available_actions()
        first_play = next(
            (act for act in sim_actions if act.get("action") == "play_card"),
            None,
        )
        if first_play is not None:
            sim_mgr.take_action(first_play)
    dt_sim_action = (time.perf_counter() - t0) * 1000 / N
    print(f"deepcopy + 1 action: {dt_sim_action:.2f} ms")

    # Per-turn cost estimate
    avg_actions_per_turn = 8
    print()
    print(f"Estimated lookahead overhead per turn (deepcopy * {avg_actions_per_turn} candidates):")
    print(f"  combat-only deepcopy: {dt_combat * avg_actions_per_turn:.1f} ms")
    print(f"  mgr deepcopy + sim:    {dt_sim_action * avg_actions_per_turn:.1f} ms")
    print()
    print(f"For an episode of ~200 turns: total +{dt_sim_action * avg_actions_per_turn * 200 / 1000:.1f} seconds")
    print(f"For 1500-ep eval: total +{dt_sim_action * avg_actions_per_turn * 200 * 1500 / 1000 / 60:.1f} minutes overhead")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
