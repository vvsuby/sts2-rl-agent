"""Smoke-test the heuristic bot: run N episodes and report win/floor stats."""

from __future__ import annotations

import argparse
import sys

import numpy as np


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--max-acts", type=int, default=1)
    p.add_argument("--seed-offset", type=int, default=10_000)
    p.add_argument("--include-all-obs", action="store_true",
                   help="Enable every obs slice (matches our PPO training env).")
    p.add_argument("--lookahead", action="store_true",
                   help="Enable 1-step combat lookahead in the bot.")
    args = p.parse_args(argv)

    from sts2_env.gym_env.run_env import STS2RunEnv
    from sts2_env.heuristic_bot import HeuristicBot

    kw = dict(
        character_id="Ironclad", max_acts=args.max_acts,
        reward_shaping=True, heuristic_shaping=False, end_on_act_clear=False,
    )
    if args.include_all_obs:
        kw.update(
            include_deck_features=True,
            include_deck_upgrade_counts=True,
            include_map_options=True,
            include_enemy_rich_features=True,
            include_pile_contents=True,
            include_map_lookahead=True,
            include_future_intents=True,
        )
    env = STS2RunEnv(**kw)
    bot = HeuristicBot(use_lookahead=args.lookahead)

    wins = 0
    floors: list[int] = []
    rewards: list[float] = []
    for ep in range(args.episodes):
        env.reset(seed=ep + args.seed_offset)
        done = False
        total = 0.0
        steps = 0
        while not done and steps < 5000:
            a = bot.select(env)
            obs, r, term, trunc, info = env.step(a)
            total += r
            steps += 1
            done = term or trunc
        mgr = env._mgr
        if mgr is not None and mgr.player_won:
            wins += 1
        floors.append(mgr.run_state.total_floor if mgr is not None else 0)
        rewards.append(total)
    print(f"Bot {args.episodes} eps  max_acts={args.max_acts}")
    print(f"  win rate:  {wins / args.episodes:.1%}")
    print(f"  avg floor: {np.mean(floors):.2f}")
    print(f"  max floor: {max(floors)}")
    print(f"  avg reward: {np.mean(rewards):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
