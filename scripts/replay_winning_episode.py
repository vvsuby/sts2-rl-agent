"""Find a winning seed in-process, then narrate by replaying the action sequence.

Because the stochastic policy produces different trajectories across separate
Python processes (even with the same env+torch seed), narration in a fresh
process often disagrees with what a seed-scan reported. This script does
scan + narrate in the same process: it captures the exact action list when a
seed wins, resets the env, and replays those actions while printing a
narrate-style log.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import narrate_episode as ne


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path")
    parser.add_argument("--max-seeds", type=int, default=200)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--character-id", type=str, default="Ironclad")
    parser.add_argument("--max-acts", type=int, default=1)
    parser.add_argument("--reward-shaping", action="store_true")
    parser.add_argument("--include-deck-features", action="store_true")
    parser.add_argument("--include-deck-upgrade-counts", action="store_true")
    parser.add_argument("--include-map-options", action="store_true")
    parser.add_argument("--include-enemy-rich-features", action="store_true")
    parser.add_argument("--include-pile-contents", action="store_true")
    parser.add_argument("--include-map-lookahead", action="store_true")
    parser.add_argument("--include-future-intents", action="store_true")
    args = parser.parse_args(argv)

    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.wrappers import ActionMasker
    from sts2_env.gym_env.run_env import STS2RunEnv

    env_kw = dict(
        character_id=args.character_id, max_acts=args.max_acts,
        reward_shaping=args.reward_shaping,
        include_deck_features=args.include_deck_features,
        include_deck_upgrade_counts=args.include_deck_upgrade_counts,
        include_map_options=args.include_map_options,
        include_enemy_rich_features=args.include_enemy_rich_features,
        include_pile_contents=args.include_pile_contents,
        include_map_lookahead=args.include_map_lookahead,
        include_future_intents=args.include_future_intents,
        enable_neow=True,
    )
    base = STS2RunEnv(**env_kw)
    env = ActionMasker(base, lambda e: e.unwrapped.action_masks())
    model = MaskablePPO.load(args.model_path, env=env)

    # Phase 1: scan for a winning trajectory
    print(f"Scanning seeds {args.start_seed}..{args.start_seed + args.max_seeds - 1} ...", file=sys.stderr)
    winning_seed = None
    winning_actions: list[int] = []
    for s in range(args.start_seed, args.start_seed + args.max_seeds):
        torch.manual_seed(s)
        obs, _ = env.reset(seed=s)
        actions = []
        done = False
        while not done:
            a, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=False)
            a = int(a)
            actions.append(a)
            obs, _, term, trunc, _ = env.step(a)
            done = term or trunc
        mgr = env.unwrapped._mgr
        if mgr.player_won:
            winning_seed = s
            winning_actions = actions
            print(f"WIN seed={s}, actions={len(actions)}, floor={mgr.run_state.total_floor}", file=sys.stderr)
            break
    if winning_seed is None:
        print(f"No win in {args.max_seeds} seeds.", file=sys.stderr)
        return 1

    # Phase 2: replay deterministically using the captured action sequence.
    # narrate_episode does its own model.predict; here we monkey-patch a
    # tiny ReplayModel that returns the recorded actions in order so we
    # reuse all of narrate_episode's pretty-printing.
    class ReplayModel:
        def __init__(self, actions):
            self._actions = list(actions)
            self._i = 0

        def predict(self, obs, action_masks=None, deterministic=False):
            a = self._actions[self._i]
            self._i += 1
            import numpy as np
            return np.int64(a), None

    # narrate_episode.main constructs its own env+model. Reuse a streamlined
    # in-process version by directly invoking the relevant loop.
    narrate_argv = [
        args.model_path,
        "--max-acts", str(args.max_acts),
        "--seed", str(winning_seed),
    ]
    if args.reward_shaping:
        narrate_argv.append("--reward-shaping")
    if args.include_deck_features:
        narrate_argv.append("--include-deck-features")
    if args.include_deck_upgrade_counts:
        narrate_argv.append("--include-deck-upgrade-counts")
    if args.include_map_options:
        narrate_argv.append("--include-map-options")
    if args.include_enemy_rich_features:
        narrate_argv.append("--include-enemy-rich-features")
    if args.include_pile_contents:
        narrate_argv.append("--include-pile-contents")
    if args.include_map_lookahead:
        narrate_argv.append("--include-map-lookahead")
    if args.include_future_intents:
        narrate_argv.append("--include-future-intents")
    narrate_argv.append("--stochastic")  # not used by replay model but flag exists

    # Patch MaskablePPO.load to return ReplayModel for the narrate call below.
    import sb3_contrib
    real_load = sb3_contrib.MaskablePPO.load
    sb3_contrib.MaskablePPO.load = staticmethod(
        lambda *a, **kw: ReplayModel(winning_actions)
    )
    try:
        torch.manual_seed(winning_seed)  # narrate's env.reset(seed=...) consumes np_random only
        return ne.main(narrate_argv)
    finally:
        sb3_contrib.MaskablePPO.load = real_load


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
