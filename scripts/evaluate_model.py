"""Evaluate a trained MaskablePPO checkpoint against the STS2 run env.

Useful for inspecting a saved model without retraining, or comparing the
final model vs. ``best_model``::

    python scripts/evaluate_model.py output/curric_stage1/final_model.zip
    python scripts/evaluate_model.py output/curric_stage1/best_model/best_model.zip \\
        --max-acts 1 --reward-shaping --episodes 200
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", type=str, help="Path to .zip checkpoint")
    parser.add_argument("--character-id", type=str, default="Ironclad")
    parser.add_argument("--ascension-level", type=int, default=0)
    parser.add_argument("--max-acts", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--reward-shaping", action="store_true")
    parser.add_argument("--boss-practice-mode", action="store_true")
    parser.add_argument("--include-deck-features", action="store_true")
    parser.add_argument("--include-deck-upgrade-counts", action="store_true")
    parser.add_argument("--include-map-options", action="store_true")
    parser.add_argument("--include-enemy-rich-features", action="store_true")
    parser.add_argument("--include-pile-contents", action="store_true")
    parser.add_argument("--include-map-lookahead", action="store_true")
    parser.add_argument("--include-future-intents", action="store_true")
    parser.add_argument("--end-on-act-clear", action="store_true")
    parser.add_argument("--disable-neow", action="store_true")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument(
        "--stochastic", action="store_true",
        help="Use stochastic policy sampling (default: deterministic).",
    )
    parser.add_argument("--seed-offset", type=int, default=10_000)
    parser.add_argument(
        "--backend", choices=["sim", "game"], default="sim",
        help="'sim' (Python simulator) or 'game' (real game via sts2-cli, needs STS2_CLI_DIR).",
    )
    args = parser.parse_args(argv)

    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"Model not found: {model_path}", file=sys.stderr)
        return 1

    try:
        from sb3_contrib import MaskablePPO
        from sb3_contrib.common.wrappers import ActionMasker
    except ImportError:
        print("Requires sb3-contrib. Install with: pip install 'sts2-rl-agent[train]'")
        return 1

    from sts2_env.game import run_env_class

    env = ActionMasker(
        run_env_class(args.backend)(
            character_id=args.character_id,
            ascension_level=args.ascension_level,
            max_steps=args.max_steps,
            max_acts=args.max_acts,
            reward_shaping=args.reward_shaping,
            boss_practice_mode=args.boss_practice_mode,
            include_deck_features=args.include_deck_features,
            include_deck_upgrade_counts=args.include_deck_upgrade_counts,
            include_map_options=args.include_map_options,
            include_enemy_rich_features=args.include_enemy_rich_features,
            include_pile_contents=args.include_pile_contents,
            include_map_lookahead=args.include_map_lookahead,
            include_future_intents=args.include_future_intents,
            end_on_act_clear=args.end_on_act_clear,
            enable_neow=not args.disable_neow,
        ),
        lambda e: e.unwrapped.action_masks(),
    )

    model = MaskablePPO.load(str(model_path), env=env)
    print(f"Loaded: {model_path}")
    print(f"  character:     {args.character_id}")
    print(f"  ascension:     {args.ascension_level}")
    print(f"  max_acts:      {args.max_acts}{' (Act 1 only)' if args.max_acts == 1 else ''}")
    print(f"  reward_shape:  {args.reward_shaping}")
    print(f"  boss_practice: {args.boss_practice_mode}")
    print(f"  deck_features: {args.include_deck_features}")
    print(f"  deterministic: {not args.stochastic}")
    print(f"  episodes:      {args.episodes}")
    print()

    wins = 0
    total_rewards: list[float] = []
    floors_reached: list[int] = []
    episode_lengths: list[int] = []
    win_seeds: list[int] = []

    for ep in range(args.episodes):
        seed = ep + args.seed_offset
        obs, info = env.reset(seed=seed)
        ep_reward = 0.0
        steps = 0
        done = False
        while not done:
            masks = env.action_masks()
            action, _ = model.predict(
                obs, action_masks=masks, deterministic=not args.stochastic,
            )
            obs, reward, term, trunc, info = env.step(int(action))
            ep_reward += reward
            steps += 1
            done = term or trunc
        # Both backends report player_won and floor in info.
        if info.get("player_won"):
            wins += 1
            win_seeds.append(seed)
        total_rewards.append(ep_reward)
        episode_lengths.append(steps)
        floors_reached.append(info.get("floor", 0))

    print(f"Win rate:       {wins / args.episodes:.1%}")
    if win_seeds:
        print(f"Win seeds:      {win_seeds}")
    print(f"Avg reward:     {np.mean(total_rewards):.3f}")
    print(f"Avg ep length:  {np.mean(episode_lengths):.1f}")
    print(f"Avg floors:     {np.mean(floors_reached):.2f}")
    print(f"Max floors:     {max(floors_reached)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
