"""Collect (obs, action_mask, action) trajectories from the heuristic bot
for behaviour-cloning pretraining.

Saves a single ``.npz`` per requested split, containing aligned arrays for
every step the bot took.

Memory strategy: workers write each kept episode to a temporary per-episode
``.npz`` and return only the file path. The main process never holds more
than one episode's data in RAM until the final merge step (where it streams
arrays into a single output ``.npz``). This keeps RSS bounded so large
collections (1500+ episodes with lookahead) don't OOM.

Filtering:
- ``--only-wins`` keeps only episodes the bot won (default: include high-
  floor losses too to give the policy *some* mid-game data even when the
  bot can't finish Act 1).
- ``--min-floor`` includes episodes that reached at least this floor.

Parallelism:
- ``--workers N`` runs episodes in parallel via multiprocessing.

Usage::

    python scripts/collect_bc_dataset.py \
        --episodes 1500 --max-acts 1 --min-floor 12 \
        --workers 6 --lookahead \
        --out output/bc_dataset_act1.npz
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np


def _downsize_obs_dtype(arr: np.ndarray) -> np.ndarray:
    """Downsize an obs array to a smaller dtype to cut memory.

    - float32/float64 -> float16 (range 0..65504, BC values fit)
    - int64 -> int16 (card/relic ids; safe up to 32767)
    - other dtypes (int8/bool) unchanged
    """
    if arr.dtype in (np.float32, np.float64):
        return arr.astype(np.float16)
    if arr.dtype == np.int64:
        return arr.astype(np.int16)
    return arr


def _run_one_episode(args_tuple):
    """Worker: run one episode, save to per-episode .npz if kept, return
    (won, floor, path_or_None).

    By writing each episode to disk in the worker we avoid sending big numpy
    arrays back through the multiprocessing pipe (which would buffer in the
    main process and balloon memory).
    """
    seed, env_kw, use_lookahead, only_wins, min_floor, tmp_dir = args_tuple
    sys.path.insert(0, str(Path.cwd()))
    from sts2_env.gym_env.run_env import STS2RunEnv
    from sts2_env.heuristic_bot import HeuristicBot

    env = STS2RunEnv(**env_kw)
    bot = HeuristicBot(use_lookahead=use_lookahead)
    obs, _info = env.reset(seed=seed)
    obs_keys = list(obs.keys())
    ep_obs: dict[str, list[np.ndarray]] = {k: [] for k in obs_keys}
    ep_masks: list[np.ndarray] = []
    ep_actions: list[int] = []
    done = False
    steps = 0
    while not done and steps < 5000:
        mask = env.action_masks()
        a = bot.select(env)
        for k in obs_keys:
            ep_obs[k].append(np.asarray(obs[k]).copy())
        ep_masks.append(np.asarray(mask).copy())
        ep_actions.append(int(a))
        obs, _r, term, trunc, _info = env.step(a)
        steps += 1
        done = term or trunc
    mgr = env._mgr
    won = bool(mgr and mgr.player_won)
    floor = mgr.run_state.total_floor if mgr is not None else 0
    keep = won or (not only_wins and floor >= min_floor)
    if not keep:
        return (won, floor, None)

    path = Path(tmp_dir) / f"ep_{seed:07d}.npz"
    save = {}
    for k in obs_keys:
        save[f"obs__{k}"] = _downsize_obs_dtype(np.stack(ep_obs[k]))
    save["mask"] = np.stack(ep_masks)
    save["action"] = np.asarray(ep_actions, dtype=np.int32)
    np.savez_compressed(path, **save)
    # Drop in-memory arrays before returning so the worker process releases
    # the memory between episodes.
    del ep_obs, ep_masks, ep_actions, save
    return (won, floor, str(path))


def _merge_episodes(kept_paths: list[str], out_path: Path) -> tuple[int, list[str]]:
    """Stream-merge per-episode .npz files into one output .npz.

    Returns (total_steps, obs_keys).
    """
    if not kept_paths:
        return 0, []
    # Inspect first file to discover obs keys and per-step shapes.
    first = np.load(kept_paths[0])
    obs_keys = [k[len("obs__"):] for k in first.files if k.startswith("obs__")]
    obs_dtypes = {k: first[f"obs__{k}"].dtype for k in obs_keys}
    obs_tail_shapes = {k: first[f"obs__{k}"].shape[1:] for k in obs_keys}
    mask_dtype = first["mask"].dtype
    mask_tail = first["mask"].shape[1:]
    action_dtype = first["action"].dtype
    first.close()

    # First pass: count total steps per kept file to pre-allocate.
    total_steps = 0
    lengths: list[int] = []
    for p in kept_paths:
        with np.load(p) as data:
            n = data["action"].shape[0]
        total_steps += n
        lengths.append(n)

    # Pre-allocate output arrays (single concatenated stream per key).
    out_obs = {
        k: np.empty((total_steps, *obs_tail_shapes[k]), dtype=obs_dtypes[k])
        for k in obs_keys
    }
    out_mask = np.empty((total_steps, *mask_tail), dtype=mask_dtype)
    out_action = np.empty(total_steps, dtype=action_dtype)
    out_lengths = np.asarray(lengths, dtype=np.int32)

    cursor = 0
    for p in kept_paths:
        with np.load(p) as data:
            n = data["action"].shape[0]
            for k in obs_keys:
                out_obs[k][cursor: cursor + n] = data[f"obs__{k}"]
            out_mask[cursor: cursor + n] = data["mask"]
            out_action[cursor: cursor + n] = data["action"]
        cursor += n

    save_dict = {f"obs__{k}": v for k, v in out_obs.items()}
    save_dict["action_mask"] = out_mask
    save_dict["action"] = out_action
    save_dict["episode_length"] = out_lengths
    np.savez_compressed(out_path, **save_dict)
    return total_steps, obs_keys


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--max-acts", type=int, default=1)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--out", type=str, default="output/bc_dataset.npz")
    p.add_argument("--only-wins", action="store_true")
    p.add_argument("--min-floor", type=int, default=0)
    p.add_argument("--end-on-act-clear", action="store_true")
    p.add_argument("--lookahead", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--maxtasksperchild", type=int, default=50,
                   help="Restart each worker after N episodes (combat against "
                        "memory accumulation from deepcopy/RunManager refs). "
                        "Lower this (e.g. 20) when --lookahead is on.")
    p.add_argument("--keep-tmp", action="store_true",
                   help="Keep per-episode .npz scratch files (debug).")
    args = p.parse_args(argv)

    env_kw = dict(
        character_id="Ironclad", max_acts=args.max_acts,
        reward_shaping=True, heuristic_shaping=False,
        end_on_act_clear=args.end_on_act_clear,
        include_deck_features=True, include_deck_upgrade_counts=True,
        include_map_options=True, include_enemy_rich_features=True,
        include_pile_contents=True, include_map_lookahead=True,
        include_future_intents=True,
    )

    tmp_dir = tempfile.mkdtemp(prefix="bc_episodes_")
    print(
        f"Collecting {args.episodes} episodes "
        f"(workers={args.workers}, lookahead={args.lookahead}, tmp={tmp_dir})...",
        file=sys.stderr,
    )

    work_items = [
        (ep + args.seed_offset, env_kw, args.lookahead,
         args.only_wins, args.min_floor, tmp_dir)
        for ep in range(args.episodes)
    ]

    wins = 0
    total_seen = 0
    kept_paths: list[str] = []

    def _log_progress():
        if total_seen % 100 == 0:
            print(
                f"  ep {total_seen}/{args.episodes}  "
                f"wins={wins} kept_eps={len(kept_paths)}",
                file=sys.stderr,
            )

    try:
        if args.workers <= 1:
            for item in work_items:
                won, floor, path = _run_one_episode(item)
                total_seen += 1
                if won:
                    wins += 1
                if path is not None:
                    kept_paths.append(path)
                _log_progress()
        else:
            from multiprocessing import Pool
            # maxtasksperchild restarts each worker after N episodes so
            # GC-rooted growth inside sts2_env (RunManager refs, lookahead
            # deepcopy artefacts, etc.) doesn't accumulate without bound.
            with Pool(processes=args.workers, maxtasksperchild=args.maxtasksperchild) as pool:
                for won, floor, path in pool.imap_unordered(
                    _run_one_episode, work_items, chunksize=1
                ):
                    total_seen += 1
                    if won:
                        wins += 1
                    if path is not None:
                        kept_paths.append(path)
                    _log_progress()

        if not kept_paths:
            print("ERROR: no episodes met filters; nothing to save.", file=sys.stderr)
            return 1

        print(
            f"\nMerging {len(kept_paths)} episodes into {args.out}...",
            file=sys.stderr,
        )
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        total_steps, obs_keys = _merge_episodes(kept_paths, out_path)
        print()
        print(f"Saved: {out_path}")
        print(f"  episodes scanned: {total_seen}")
        print(f"  bot wins:         {wins} ({wins / max(1, total_seen):.1%})")
        print(f"  episodes kept:    {len(kept_paths)}")
        print(f"  total steps:      {total_steps}")
        print(f"  obs slices:       {obs_keys}")
    finally:
        if not args.keep_tmp:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        else:
            print(f"  (kept tmp dir: {tmp_dir})", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
