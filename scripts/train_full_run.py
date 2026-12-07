"""Train a MaskablePPO agent on the STS2 full-run environment.

Usage:
    pip install "sts2-rl-agent[train]"
    python scripts/train_full_run.py --ascension-level 0

Requires: stable-baselines3, sb3-contrib, torch
"""

from __future__ import annotations

import argparse
import collections
import os
import sys
import time
from pathlib import Path

import numpy as np

from sts2_env.game import run_env_class
from sts2_env.gym_env.run_env import DEFAULT_MAX_STEPS


def _build_winrate_callback(window: int = 200):
    """Construct a WinRateCallback class with SB3 imported lazily.

    Logs ``rollout/win_rate`` and ``rollout/timeout_rate`` (fraction of episodes
    that hit ``max_steps`` instead of truly terminating) to tensorboard.
    """
    from stable_baselines3.common.callbacks import BaseCallback

    class _WinRateCallback(BaseCallback):
        def __init__(self, win_window: int = window, verbose: int = 0):
            super().__init__(verbose)
            self._wins: collections.deque[int] = collections.deque(maxlen=win_window)
            self._timeouts: collections.deque[int] = collections.deque(maxlen=win_window)

        def _on_step(self) -> bool:
            infos = self.locals.get("infos") or []
            dones = self.locals.get("dones")
            if dones is None:
                # Some SB3 versions use "done" instead.
                dones = self.locals.get("done", [])
            for info, done in zip(infos, dones):
                if not done:
                    continue
                won = bool(info.get("player_won", False))
                timed_out = bool(info.get("truncated_by_max_steps", False))
                self._wins.append(1 if won else 0)
                self._timeouts.append(1 if timed_out else 0)
            if self._wins:
                self.logger.record(
                    "rollout/win_rate", float(sum(self._wins)) / len(self._wins)
                )
                self.logger.record(
                    "rollout/timeout_rate",
                    float(sum(self._timeouts)) / len(self._timeouts),
                )
                self.logger.record("rollout/win_window_size", len(self._wins))
            return True

    return _WinRateCallback


def make_masked_env(
    seed: int,
    *,
    character_id: str = "Ironclad",
    ascension_level: int = 0,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_acts: int = 3,
    reward_shaping: bool = False,
    boss_practice_mode: bool = False,
    include_deck_features: bool = False,
    include_map_options: bool = False,
    include_deck_upgrade_counts: bool = False,
    include_enemy_rich_features: bool = False,
    include_pile_contents: bool = False,
    include_map_lookahead: bool = False,
    include_future_intents: bool = False,
    heuristic_shaping: bool = False,
    end_on_act_clear: bool = False,
    enable_neow: bool = True,
    backend: str = "sim",
):
    """Create a masked env factory for vectorised envs.

    Wraps the env with ``Monitor`` so PPO logs ``rollout/ep_rew_mean`` and
    ``rollout/ep_len_mean`` during training.
    """
    try:
        from sb3_contrib.common.wrappers import ActionMasker
        from stable_baselines3.common.monitor import Monitor
    except ImportError:
        print("Training requires sb3-contrib and stable-baselines3.")
        print("Install with: pip install 'sts2-rl-agent[train]'")
        sys.exit(1)

    def mask_fn(env):
        # Reach through Monitor (and any other Wrapper) to the underlying
        # STS2RunEnv which actually implements ``action_masks``.
        return env.unwrapped.action_masks()

    env_cls = run_env_class(backend)

    def _init():
        env = env_cls(
            character_id=character_id,
            ascension_level=ascension_level,
            max_steps=max_steps,
            max_acts=max_acts,
            reward_shaping=reward_shaping,
            boss_practice_mode=boss_practice_mode,
            include_deck_features=include_deck_features,
            include_map_options=include_map_options,
            include_deck_upgrade_counts=include_deck_upgrade_counts,
            include_enemy_rich_features=include_enemy_rich_features,
            include_pile_contents=include_pile_contents,
            include_map_lookahead=include_map_lookahead,
            include_future_intents=include_future_intents,
            heuristic_shaping=heuristic_shaping,
            end_on_act_clear=end_on_act_clear,
            enable_neow=enable_neow,
        )
        # Monitor goes innermost so its episode-info dict propagates through
        # ActionMasker; ActionMasker stays outermost so ``env.action_masks()``
        # is reachable for MaskablePPO.
        env = Monitor(env)
        env = ActionMasker(env, mask_fn)
        return env

    return _init


def train(args):
    try:
        from sb3_contrib import MaskablePPO
        from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
        from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
        from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
    except ImportError:
        print("Training requires sb3-contrib and stable-baselines3.")
        print("Install with: pip install 'sts2-rl-agent[train]'")
        sys.exit(1)

    # By default, surface simulator bugs as real exceptions during training.
    # Without this the env's step() silently force-loses on any exception,
    # which teaches the policy to avoid actions that hit sim bugs -- a fake
    # but very strong gradient. Pass --no-strict-sim to opt back into the
    # tolerant default if a bug is blocking a long run.
    if args.strict_sim:
        os.environ["STS2_STRICT"] = "1"

    print("Training MaskablePPO on STS2 full run")
    print(f"  character:       {args.character_id}")
    print(f"  ascension_level: {args.ascension_level}")
    print(f"  max_acts:        {args.max_acts}{' (Act 1 only)' if args.max_acts == 1 else ''}")
    print(f"  reward_shaping:  {args.reward_shaping}")
    print(f"  boss_practice:   {args.boss_practice_mode}")
    print(f"  deck_features:   {args.include_deck_features}")
    print(f"  deck_upgrades:   {args.include_deck_upgrade_counts}")
    print(f"  map_options:     {args.include_map_options}")
    print(f"  enemy_rich:      {args.include_enemy_rich_features}")
    print(f"  pile_contents:   {args.include_pile_contents}")
    print(f"  map_lookahead:   {args.include_map_lookahead}")
    print(f"  future_intents:  {args.include_future_intents}")
    print(f"  enable_neow:     {not args.disable_neow}")
    print(f"  heuristic_shape: {args.heuristic_shaping}")
    print(f"  eval_deterministic: {args.eval_deterministic}")
    print(f"  strict_sim:      {args.strict_sim}")
    print(f"  init_from:       {args.init_from or '(none, training from scratch)'}")
    print(f"  n_envs:          {args.n_envs}")
    print(f"  total_timesteps: {args.total_timesteps}")
    print(f"  max_steps/ep:    {args.max_steps}")
    print(f"  learning_rate:   {args.lr}")
    print(f"  batch_size:      {args.batch_size}")
    print(f"  output_dir:      {args.output_dir}")
    print(f"  backend:         {args.backend}")
    print()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    env_kwargs = dict(
        character_id=args.character_id,
        ascension_level=args.ascension_level,
        max_steps=args.max_steps,
        max_acts=args.max_acts,
        reward_shaping=args.reward_shaping,
        boss_practice_mode=args.boss_practice_mode,
        include_deck_features=args.include_deck_features,
        include_map_options=args.include_map_options,
        include_deck_upgrade_counts=args.include_deck_upgrade_counts,
        include_enemy_rich_features=args.include_enemy_rich_features,
        include_pile_contents=args.include_pile_contents,
        include_map_lookahead=args.include_map_lookahead,
        include_future_intents=args.include_future_intents,
        heuristic_shaping=args.heuristic_shaping,
        end_on_act_clear=args.end_on_act_clear,
        enable_neow=not args.disable_neow,
        backend=args.backend,
    )

    if args.n_envs > 1:
        train_env = SubprocVecEnv([
            make_masked_env(i, **env_kwargs) for i in range(args.n_envs)
        ])
    else:
        train_env = DummyVecEnv([make_masked_env(0, **env_kwargs)])

    # Multi-seed eval env: single-seed eval gave a misleading reward signal
    # (one specific seed could be unusually hard or easy, inflating the
    # gap with rollout averages). Spreading across n_eval_envs seeds gives
    # a smoother eval signal that better tracks rollout.
    eval_seeds = [9999 + i * 137 for i in range(args.n_eval_envs)]
    eval_env = DummyVecEnv([
        make_masked_env(s, **env_kwargs) for s in eval_seeds
    ])

    from sts2_env.gym_env.policy import STS2FeaturesExtractor, STS2_EXTRACTOR_KWARGS

    if args.init_from:
        # Curriculum: load weights from a previous-stage checkpoint and
        # continue training on the (possibly different) env.
        print(f"Loading initial weights from: {args.init_from}")
        model = MaskablePPO.load(
            args.init_from,
            env=train_env,
            tensorboard_log=str(output_dir / "tb_logs"),
            custom_objects={
                # Override hyperparams that may differ between stages.
                "learning_rate": args.lr,
                "n_steps": args.n_steps,
                "batch_size": args.batch_size,
                "n_epochs": args.n_epochs,
                "gamma": args.gamma,
                "ent_coef": args.ent_coef,
            },
        )
    else:
        model = MaskablePPO(
            "MultiInputPolicy",
            train_env,
            learning_rate=args.lr,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=args.ent_coef,
            verbose=1,
            tensorboard_log=str(output_dir / "tb_logs"),
            policy_kwargs=dict(
                features_extractor_class=STS2FeaturesExtractor,
                features_extractor_kwargs=STS2_EXTRACTOR_KWARGS,
                net_arch=dict(pi=args.net_arch, vf=args.net_arch),
            ),
        )

    # By default eval is stochastic. Deterministic eval traps an under-trained
    # policy in argmax loops (same state -> same action -> repeat to max_steps),
    # which made every eval episode return ~REWARD_TIMEOUT and broke best_model
    # selection in earlier runs. Stochastic sampling lets the policy escape and
    # gives a meaningful eval signal at the cost of slight variance.
    eval_callback = MaskableEvalCallback(
        eval_env,
        best_model_save_path=str(output_dir / "best_model"),
        log_path=str(output_dir / "eval_logs"),
        eval_freq=max(args.eval_freq // args.n_envs, 1),
        n_eval_episodes=args.eval_episodes,
        deterministic=args.eval_deterministic,
    )

    WinRateCB = _build_winrate_callback(window=args.winrate_window)
    callbacks: list = [eval_callback, WinRateCB()]
    if args.save_freq > 0:
        callbacks.append(CheckpointCallback(
            save_freq=max(args.save_freq // args.n_envs, 1),
            save_path=str(output_dir / "checkpoints"),
            name_prefix="ckpt",
        ))

    start = time.perf_counter()
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=CallbackList(callbacks) if len(callbacks) > 1 else callbacks[0],
        progress_bar=True,
    )
    elapsed = time.perf_counter() - start

    final_path = str(output_dir / "final_model")
    model.save(final_path)
    print(f"\nTraining complete in {elapsed:.1f}s")
    print(f"Final model saved to: {final_path}")
    print(f"Best model saved to: {output_dir / 'best_model'}")

    if args.final_eval_episodes > 0:
        print("\n--- Final Evaluation (sparse: win/loss only) ---")
        evaluate(
            model,
            character_id=args.character_id,
            ascension_level=args.ascension_level,
            max_steps=args.max_steps,
            max_acts=args.max_acts,
            reward_shaping=args.reward_shaping,
            boss_practice_mode=args.boss_practice_mode,
            include_deck_features=args.include_deck_features,
            include_map_options=args.include_map_options,
            include_deck_upgrade_counts=args.include_deck_upgrade_counts,
            include_enemy_rich_features=args.include_enemy_rich_features,
            include_pile_contents=args.include_pile_contents,
            include_map_lookahead=args.include_map_lookahead,
            include_future_intents=args.include_future_intents,
            enable_neow=not args.disable_neow,
            n_episodes=args.final_eval_episodes,
            backend=args.backend,
        )

    train_env.close()
    eval_env.close()


def evaluate(
    model,
    *,
    character_id: str = "Ironclad",
    ascension_level: int = 0,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_acts: int = 3,
    reward_shaping: bool = False,
    boss_practice_mode: bool = False,
    include_deck_features: bool = False,
    include_map_options: bool = False,
    include_deck_upgrade_counts: bool = False,
    include_enemy_rich_features: bool = False,
    include_pile_contents: bool = False,
    include_map_lookahead: bool = False,
    include_future_intents: bool = False,
    enable_neow: bool = True,
    n_episodes: int = 100,
    backend: str = "sim",
):
    """Evaluate a trained model on the full-run environment."""
    from sb3_contrib.common.wrappers import ActionMasker

    def mask_fn(env):
        return env.action_masks()

    env = ActionMasker(
        run_env_class(backend)(
            character_id=character_id,
            ascension_level=ascension_level,
            max_steps=max_steps,
            max_acts=max_acts,
            reward_shaping=reward_shaping,
            boss_practice_mode=boss_practice_mode,
            include_deck_features=include_deck_features,
            include_map_options=include_map_options,
            include_deck_upgrade_counts=include_deck_upgrade_counts,
            include_enemy_rich_features=include_enemy_rich_features,
            include_pile_contents=include_pile_contents,
            include_map_lookahead=include_map_lookahead,
            include_future_intents=include_future_intents,
            enable_neow=enable_neow,
        ),
        mask_fn,
    )

    wins = 0
    total_rewards = []
    floors_reached = []
    episode_lengths = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep + 10000)
        done = False
        ep_reward = 0.0
        steps = 0
        while not done:
            masks = env.action_masks()
            action, _ = model.predict(obs, action_masks=masks, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            ep_reward += reward
            steps += 1
            done = terminated or truncated
        # Read the win flag from info (not the reward) so shaping doesn't
        # confuse the check; both backends report player_won and floor.
        if info.get("player_won"):
            wins += 1
        total_rewards.append(ep_reward)
        episode_lengths.append(steps)
        floors_reached.append(info.get("floor", 0))

    print(f"Ascension:        {ascension_level}")
    print(f"Episodes:         {n_episodes}")
    if boss_practice_mode:
        print(f"Mode:             boss_practice (map skipped)")
    else:
        print(f"Max acts:         {max_acts}{' (Act 1 only)' if max_acts == 1 else ''}")
    print(f"Reward shaping:   {reward_shaping}")
    print(f"Win rate:         {wins / n_episodes:.1%}")
    print(f"Avg reward:       {np.mean(total_rewards):.3f}")
    print(f"Avg ep length:    {np.mean(episode_lengths):.1f}")
    if boss_practice_mode:
        print(f"Avg floors:       n/a (boss-only mode)")
        print(f"Max floors:       n/a (boss-only mode)")
    else:
        print(f"Avg floors:       {np.mean(floors_reached):.1f}")
        print(f"Max floors:       {max(floors_reached)}")


def random_baseline(
    *,
    character_id: str = "Ironclad",
    ascension_level: int = 0,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_acts: int = 3,
    reward_shaping: bool = False,
    boss_practice_mode: bool = False,
    include_map_options: bool = False,
    include_enemy_rich_features: bool = False,
    include_pile_contents: bool = False,
    include_map_lookahead: bool = False,
    include_future_intents: bool = False,
    enable_neow: bool = True,
    n_episodes: int = 100,
    backend: str = "sim",
):
    """Run a random-action baseline for comparison."""
    env = run_env_class(backend)(
        character_id=character_id,
        ascension_level=ascension_level,
        max_steps=max_steps,
        max_acts=max_acts,
        reward_shaping=reward_shaping,
        boss_practice_mode=boss_practice_mode,
        include_map_options=include_map_options,
        include_enemy_rich_features=include_enemy_rich_features,
        include_pile_contents=include_pile_contents,
        include_map_lookahead=include_map_lookahead,
        include_future_intents=include_future_intents,
        enable_neow=enable_neow,
    )
    rng = np.random.RandomState(42)

    wins = 0
    total_rewards = []
    floors_reached = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep)
        done = False
        ep_reward = 0.0
        while not done:
            mask = info["action_mask"]
            valid = np.where(mask == 1)[0]
            action = int(rng.choice(valid))
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated
        if info.get("player_won"):
            wins += 1
        total_rewards.append(ep_reward)
        floors_reached.append(info.get("floor", 0))

    print("=== Random Baseline ===")
    print(f"Ascension:        {ascension_level}")
    print(f"Episodes:         {n_episodes}")
    if boss_practice_mode:
        print(f"Mode:             boss_practice (map skipped)")
    else:
        print(f"Max acts:         {max_acts}{' (Act 1 only)' if max_acts == 1 else ''}")
    print(f"Reward shaping:   {reward_shaping}")
    print(f"Win rate:         {wins / n_episodes:.1%}")
    print(f"Avg reward:       {np.mean(total_rewards):.3f}")
    if boss_practice_mode:
        print(f"Avg floors:       n/a (boss-only mode)")
        print(f"Max floors:       n/a (boss-only mode)")
    else:
        print(f"Avg floors:       {np.mean(floors_reached):.1f}")
        print(f"Max floors:       {max(floors_reached)}")


def main():
    parser = argparse.ArgumentParser(
        description="Train MaskablePPO on STS2 full run (sparse win/loss reward)"
    )
    parser.add_argument(
        "--total-timesteps", type=int, default=1_000_000,
        help="Total training timesteps (default: 1000000)",
    )
    parser.add_argument(
        "--n-envs", type=int, default=16,
        help="Number of parallel environments (default: 16)",
    )
    parser.add_argument(
        "--character-id", type=str, default="Ironclad",
        help="Character to play (default: Ironclad)",
    )
    parser.add_argument(
        "--ascension-level", type=int, default=0,
        help="Ascension level 0-10 (default: 0)",
    )
    parser.add_argument(
        "--max-steps", type=int, default=DEFAULT_MAX_STEPS,
        help=f"Max steps per episode before truncation (default: {DEFAULT_MAX_STEPS})",
    )
    parser.add_argument(
        "--lr", type=float, default=3e-4,
        help="Learning rate (default: 3e-4)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=512,
        help="Minibatch size (default: 512)",
    )
    parser.add_argument(
        "--n-steps", type=int, default=2048,
        help="Steps per rollout per env (default: 2048)",
    )
    parser.add_argument(
        "--n-epochs", type=int, default=10,
        help="PPO epochs per update (default: 10)",
    )
    parser.add_argument(
        "--gamma", type=float, default=0.995,
        help="Discount factor (default: 0.995, higher for long episodes)",
    )
    parser.add_argument(
        "--ent-coef", type=float, default=0.02,
        help="Entropy coefficient (default: 0.02)",
    )
    parser.add_argument(
        "--eval-freq", type=int, default=20_000,
        help="Evaluate every N steps (default: 20000)",
    )
    parser.add_argument(
        "--eval-episodes", type=int, default=10,
        help="Episodes per evaluation pass during training (default: 10). "
             "Eval is stochastic unless --eval-deterministic is set, so 10 "
             "episodes is a noisy estimate; "
             "raise to 20-50 for cleaner best_model selection at the cost of "
             "slower wall-clock training.",
    )
    parser.add_argument(
        "--winrate-window", type=int, default=200,
        help="Sliding window (in episodes) for rollout/win_rate and "
             "rollout/timeout_rate. Default 200 episodes.",
    )
    parser.add_argument(
        "--eval-deterministic", action="store_true",
        help="Use deterministic (argmax) eval. Default is stochastic to avoid "
             "argmax-trap loops that made earlier runs report -0.97 every "
             "single eval episode (REWARD_TIMEOUT + 1 floor of shaping).",
    )
    parser.add_argument(
        "--no-strict-sim", action="store_false", dest="strict_sim",
        help="Disable STS2_STRICT=1. Default is strict: simulator exceptions "
             "raise instead of being swallowed as force-loss. Disable only "
             "when a known sim bug is blocking training.",
    )
    parser.set_defaults(strict_sim=True)
    parser.add_argument(
        "--end-on-act-clear", action="store_true",
        help="With --max-acts 1, terminate the episode as WIN immediately on "
             "boss kill (skip BOSS_RELIC + post-boss multi-card relic "
             "resolution which produces 40+ training-noise steps).",
    )
    parser.add_argument(
        "--heuristic-shaping", action="store_true",
        help="Enable heuristic-shaped reward (warm-start prior from bottled_ai: "
             "'prefer turns that kill an enemy w/o taking big damage'). "
             "Adds +0.02 per kill in low-damage steps. Stacks with "
             "--reward-shaping.",
    )
    parser.add_argument(
        "--n-eval-envs", type=int, default=4,
        help="Number of parallel envs (with different seeds) used for "
             "EvalCallback. Larger = smoother eval signal, but slightly "
             "slower training. Default 4.",
    )
    parser.add_argument(
        "--output-dir", type=str, default="output/run_asc0",
        help="Output directory (default: output/run_asc0)",
    )
    parser.add_argument(
        "--baseline-only", action="store_true",
        help="Only run random baseline evaluation (no training)",
    )
    parser.add_argument(
        "--max-acts", type=int, default=3,
        help="Curriculum cap on acts. 1 = Act 1 only (boss clear = win), "
             "2 = Act 1+2, 3 = full game (default: 3)",
    )
    parser.add_argument(
        "--reward-shaping", action="store_true",
        help="Enable shaped reward (floor/act/combat-win bonuses on top of "
             "the sparse +/-1 terminal).",
    )
    parser.add_argument(
        "--boss-practice-mode", action="store_true",
        help="Curriculum stage 0: skip meta-game and drill the agent on "
             "Act 1 boss combats only. Implies one-combat-per-episode.",
    )
    parser.add_argument(
        "--init-from", type=str, default=None,
        help="Path to a previous-stage checkpoint .zip file. When set, "
             "the policy weights are loaded from there before training "
             "continues on the new env (used for curriculum transfer).",
    )
    parser.add_argument(
        "--include-deck-features", action="store_true",
        help="Opt-in: add a per-card normalized count vector to the obs "
             "so the policy can reason about deck composition during "
             "card-pick decisions. Required for meaningful card-pick "
             "training. Breaks weight transfer with checkpoints trained "
             "without this flag.",
    )
    parser.add_argument(
        "--include-map-options", action="store_true",
        help="Opt-in: add a (5 x 8) one-hot of next-node types to the obs "
             "so the policy can pick map routes with HP-aware reasoning "
             "(rest vs elite vs shop). Breaks weight transfer with "
             "checkpoints trained without this flag.",
    )
    parser.add_argument(
        "--include-deck-upgrade-counts", action="store_true",
        help="Opt-in: add a per-card UPGRADED-count vector paired with "
             "deck_counts so the policy can distinguish Strike from "
             "Strike+ in the deck (cost/exhaust/damage often differ "
             "significantly on upgrade). Strongly recommended whenever "
             "--include-deck-features is set.",
    )
    parser.add_argument(
        "--include-enemy-rich-features", action="store_true",
        help="Opt-in: replace the 13-feature enemy slice with a richer "
             "(MAX_ENEMIES, 31) tensor encoding (a) up to 3 intents per "
             "enemy this turn -- captures multi-intent bosses like "
             "'Attack + Vuln' -- and (b) 10 extended powers (Frail, "
             "Artifact, Ritual, Vigor, Slow, Plating, Metallicize, "
             "Enrage, Thorns, Intangible).",
    )
    parser.add_argument(
        "--include-pile-contents", action="store_true",
        help="Opt-in: add (3, NUM_CARDS) tensor showing per-card counts "
             "in each pile [draw, discard, exhaust]. Lets the policy "
             "reason about card cycling -- 'will Bash come back this turn?'",
    )
    parser.add_argument(
        "--include-map-lookahead", action="store_true",
        help="Opt-in: add (5 options, 4 floors ahead, 8 types) multi-hot "
             "showing reachable node types per branch over the next N "
             "floors. Captures path ORDER (REST-then-ELITE vs ELITE-then-REST "
             "is very different) for HP/build-aware route planning.",
    )
    parser.add_argument(
        "--include-future-intents", action="store_true",
        help="Opt-in: add (MAX_ENEMIES, FUTURE_INTENT_LOOKAHEAD, "
             "NUM_INTENT_TYPES) multi-hot of each enemy's intent types "
             "over the next N turns. Lets the agent plan around boss "
             "patterns like 'buff-then-big-attack' without learning the "
             "transition table from scratch.",
    )
    parser.add_argument(
        "--net-arch", type=int, nargs="+", default=[256, 256],
        help="Hidden-layer sizes for both pi and vf heads. Default "
             "[256, 256]. Bigger nets (e.g. ``--net-arch 512 512 256``) "
             "give more capacity to represent deck/relic synergies but "
             "slow down training and need more steps to converge.",
    )
    parser.add_argument(
        "--disable-neow", action="store_true",
        help="Skip the Neow blessing event at run start. Default is "
             "enabled (matches real STS2). Disable for backward-compat "
             "with checkpoints trained before the Neow phase was added.",
    )
    parser.add_argument(
        "--backend", choices=["sim", "game"], default="sim",
        help="Environment backend: 'sim' (Python simulator, default) or "
             "'game' (the real game via sts2-cli; needs STS2_CLI_DIR, see "
             "docs/GAME_BACKEND.md).",
    )
    parser.add_argument(
        "--baseline-episodes", type=int, default=50,
        help="Random-policy episodes run before training (default 50; 0 skips).",
    )
    parser.add_argument(
        "--final-eval-episodes", type=int, default=100,
        help="Deterministic evaluation episodes after training (default 100; 0 skips).",
    )
    parser.add_argument(
        "--save-freq", type=int, default=0,
        help="If > 0, also write a checkpoint every N training steps to "
             "<output-dir>/checkpoints/. Independent of best_model. "
             "Default 0 = disabled (only best_model + final_model are kept).",
    )
    args = parser.parse_args()

    if args.baseline_only:
        random_baseline(
            character_id=args.character_id,
            ascension_level=args.ascension_level,
            max_steps=args.max_steps,
            max_acts=args.max_acts,
            reward_shaping=args.reward_shaping,
            boss_practice_mode=args.boss_practice_mode,
            include_map_options=args.include_map_options,
            include_enemy_rich_features=args.include_enemy_rich_features,
            include_pile_contents=args.include_pile_contents,
            include_map_lookahead=args.include_map_lookahead,
            include_future_intents=args.include_future_intents,
            enable_neow=not args.disable_neow,
            n_episodes=100,
            backend=args.backend,
        )
    else:
        if args.baseline_episodes > 0:
            print("Running random baseline for reference...")
            random_baseline(
                character_id=args.character_id,
                ascension_level=args.ascension_level,
                max_steps=args.max_steps,
                max_acts=args.max_acts,
                reward_shaping=args.reward_shaping,
                boss_practice_mode=args.boss_practice_mode,
                include_map_options=args.include_map_options,
                include_enemy_rich_features=args.include_enemy_rich_features,
                include_pile_contents=args.include_pile_contents,
                include_map_lookahead=args.include_map_lookahead,
                enable_neow=not args.disable_neow,
                n_episodes=args.baseline_episodes,
                backend=args.backend,
            )
            print()
        train(args)


if __name__ == "__main__":
    main()
