"""Smoke-test the heuristic bot: run N episodes and report win/floor stats."""

from __future__ import annotations

import argparse
import sys
import time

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
    p.add_argument("--backend", choices=["sim", "game"], default="sim",
                   help="'game' plays the real game through sts2-cli with the "
                        "JSON bot (sts2_env/game/bot.py); see docs/GAME_BACKEND.md.")
    p.add_argument("--random", action="store_true",
                   help="Uniform random masked actions instead of the bot (baseline).")
    p.add_argument("--end-on-act-clear", action="store_true",
                   help="With --max-acts 1, the episode is won when the Act 1 boss dies.")
    args = p.parse_args(argv)
    if args.backend == "game" and args.lookahead:
        p.error("--lookahead is simulator-only")

    from sts2_env.game import run_env_class

    kw = dict(
        character_id="Ironclad", max_acts=args.max_acts,
        reward_shaping=True, heuristic_shaping=False, end_on_act_clear=args.end_on_act_clear,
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
    env = run_env_class(args.backend)(**kw)
    if args.random:
        rng = np.random.default_rng(0)
        select = lambda e: int(rng.choice(np.flatnonzero(e.action_masks())))  # noqa: E731
    elif args.backend == "game":
        from sts2_env.game.bot import GameHeuristicBot
        select = GameHeuristicBot().select
    else:
        from sts2_env.heuristic_bot import HeuristicBot
        select = HeuristicBot(use_lookahead=args.lookahead).select

    wins = 0
    floors: list[int] = []
    rewards: list[float] = []
    start = time.perf_counter()
    for ep in range(args.episodes):
        env.reset(seed=ep + args.seed_offset)
        done = False
        total = 0.0
        steps = 0
        while not done and steps < 5000:
            a = select(env)
            obs, r, term, trunc, info = env.step(a)
            total += r
            steps += 1
            done = term or trunc
        if info.get("player_won"):
            wins += 1
        floors.append(info.get("floor", 0))
        rewards.append(total)
    env.close()
    elapsed = time.perf_counter() - start
    who = "Random" if args.random else "Bot"
    print(f"{who} {args.episodes} eps  max_acts={args.max_acts}  backend={args.backend}")
    print(f"  win rate:  {wins / args.episodes:.1%}")
    print(f"  avg floor: {np.mean(floors):.2f}")
    print(f"  max floor: {max(floors)}")
    print(f"  avg reward: {np.mean(rewards):.3f}")
    print(f"  time:      {elapsed:.1f}s ({elapsed / args.episodes:.2f}s/ep)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
