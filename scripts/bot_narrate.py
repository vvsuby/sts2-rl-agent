"""Run the heuristic bot, narrate one winning episode end-to-end.

Used to verify wins are real (boss killed, not a fake terminal)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--max-acts", type=int, default=1)
    p.add_argument("--max-seeds", type=int, default=200)
    p.add_argument("--start-seed", type=int, default=0)
    p.add_argument("--lookahead", action="store_true")
    args = p.parse_args(argv)

    sys.path.insert(0, str(Path.cwd()))
    from sts2_env.gym_env.run_env import STS2RunEnv
    from sts2_env.heuristic_bot import HeuristicBot

    kw = dict(
        character_id="Ironclad", max_acts=args.max_acts,
        reward_shaping=True, heuristic_shaping=False, end_on_act_clear=False,
        include_deck_features=True, include_deck_upgrade_counts=True,
        include_map_options=True, include_enemy_rich_features=True,
        include_pile_contents=True, include_map_lookahead=True,
        include_future_intents=True,
    )
    env = STS2RunEnv(**kw)
    bot = HeuristicBot(use_lookahead=args.lookahead)

    # Phase 1: scan for a win and record action sequence.
    winning_seed = None
    actions: list[int] = []
    for s in range(args.start_seed, args.start_seed + args.max_seeds):
        env.reset(seed=s)
        seed_actions: list[int] = []
        done = False
        steps = 0
        while not done and steps < 5000:
            a = bot.select(env)
            seed_actions.append(int(a))
            _, _, term, trunc, _ = env.step(int(a))
            steps += 1
            done = term or trunc
        if env._mgr and env._mgr.player_won:
            winning_seed = s
            actions = seed_actions
            floor = env._mgr.run_state.total_floor
            print(f"WIN seed={s}, actions={len(actions)}, floor={floor}", file=sys.stderr)
            break
    if winning_seed is None:
        print(f"No bot win in {args.max_seeds} seeds.", file=sys.stderr)
        return 1

    # Phase 2: replay deterministically through narrate_episode by hijacking
    # MaskablePPO.load to return a Replay "model" that emits our recorded
    # actions in order. Re-uses narrate_episode's pretty-printing.
    sys.path.insert(0, str(Path("scripts").resolve()))
    import narrate_episode as ne

    class ReplayModel:
        def __init__(self, acts):
            self._acts = list(acts)
            self._i = 0
        def predict(self, obs, action_masks=None, deterministic=False):
            import numpy as np
            a = self._acts[self._i]
            self._i += 1
            return np.int64(a), None

    import sb3_contrib
    real_load = sb3_contrib.MaskablePPO.load
    sb3_contrib.MaskablePPO.load = staticmethod(
        lambda *a, **kw: ReplayModel(actions)
    )
    # narrate_episode.py asserts model_path exists; create an empty placeholder
    # since our patched MaskablePPO.load ignores the path anyway.
    dummy_model = Path("output/_replay_dummy.zip")
    dummy_model.parent.mkdir(parents=True, exist_ok=True)
    dummy_model.touch(exist_ok=True)
    try:
        narrate_argv = [
            str(dummy_model),
            "--max-acts", str(args.max_acts),
            "--seed", str(winning_seed),
            "--reward-shaping",
            "--include-deck-features",
            "--include-deck-upgrade-counts",
            "--include-map-options",
            "--include-enemy-rich-features",
            "--include-pile-contents",
            "--include-map-lookahead",
            "--include-future-intents",
            "--stochastic",
        ]
        return ne.main(narrate_argv)
    finally:
        sb3_contrib.MaskablePPO.load = real_load


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
