"""Verify bot wins are real boss kills (not fake terminals).

For each winning episode, dumps: final floor, deck size, relics, last few
combat encounters. If wins show floor=16 + boss relic + REWARD_WIN, they're
genuine.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--max-acts", type=int, default=1)
    p.add_argument("--seed-offset", type=int, default=10_000)
    p.add_argument("--show", type=int, default=8, help="How many winning episodes to detail.")
    args = p.parse_args(argv)

    sys.path.insert(0, str(Path.cwd()))
    from sts2_env.gym_env.run_env import STS2RunEnv
    from sts2_env.heuristic_bot import HeuristicBot
    from sts2_env.run.run_manager import RunManager

    env = STS2RunEnv(
        character_id="Ironclad", max_acts=args.max_acts,
        reward_shaping=True, heuristic_shaping=False, end_on_act_clear=False,
    )
    bot = HeuristicBot()

    wins_detail = []
    wins = 0
    total_floors = []
    for ep in range(args.episodes):
        env.reset(seed=ep + args.seed_offset)
        total_r = 0.0
        last_combat_enemies = ""
        steps = 0
        done = False
        while not done and steps < 5000:
            a = bot.select(env)
            _, r, term, trunc, _ = env.step(int(a))
            total_r += r
            steps += 1
            # Capture each combat we entered
            phase = env._mgr.phase if env._mgr else "?"
            if phase == RunManager.PHASE_COMBAT:
                cs = env._mgr.get_combat_state()
                if cs is not None and cs.enemies:
                    last_combat_enemies = " + ".join(
                        e.monster_id or "?" for e in cs.enemies
                    )
            done = term or trunc
        mgr = env._mgr
        if mgr is None:
            continue
        floor = mgr.run_state.total_floor
        total_floors.append(floor)
        if mgr.player_won:
            wins += 1
            wins_detail.append({
                "seed": ep + args.seed_offset,
                "floor": floor,
                "deck_size": len(mgr.run_state.player.deck),
                "relics": list(mgr.run_state.player.relics),
                "last_encounter": last_combat_enemies,
                "total_reward": total_r,
                "steps": steps,
            })
    print(f"Bot {args.episodes} eps  max_acts={args.max_acts}")
    print(f"  Wins: {wins} ({wins / max(1, args.episodes):.1%})")
    print(f"  Avg final floor: {sum(total_floors) / max(1, len(total_floors)):.2f}")
    print()
    print(f"--- First {args.show} winning episodes ---")
    for w in wins_detail[: args.show]:
        print(f"  seed={w['seed']:5d} floor={w['floor']:2d} deck={w['deck_size']:2d} "
              f"reward={w['total_reward']:+.3f} steps={w['steps']} "
              f"relics={w['relics']}")
        print(f"      last fight: {w['last_encounter']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
