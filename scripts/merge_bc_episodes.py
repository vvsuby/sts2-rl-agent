"""Standalone merge: combine surviving per-episode .npz files into a single
BC dataset, used when `collect_bc_dataset.py`'s in-process merge crashes or
gets killed mid-way.

Usage:
    python scripts/merge_bc_episodes.py \
        --tmp-dir /tmp/bc_episodes_xxxxx \
        --out output/bc_dataset_act1_v9.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tmp-dir", required=True, help="dir with ep_*.npz files")
    p.add_argument("--out", required=True, help="output .npz path")
    p.add_argument("--uncompressed", action="store_true",
                   help="savez (no compression) - faster + lower memory but ~10x larger file")
    args = p.parse_args(argv)

    tmp = Path(args.tmp_dir)
    paths = sorted(tmp.glob("ep_*.npz"))
    if not paths:
        print(f"No episodes found in {tmp}", file=sys.stderr)
        return 1

    print(f"Found {len(paths)} episode files. Computing total step count...", file=sys.stderr)

    # First pass: count steps + discover obs structure
    first = np.load(paths[0])
    obs_keys = [k[len("obs__"):] for k in first.files if k.startswith("obs__")]
    obs_dtypes = {k: first[f"obs__{k}"].dtype for k in obs_keys}
    obs_tail_shapes = {k: first[f"obs__{k}"].shape[1:] for k in obs_keys}
    mask_dtype = first["mask"].dtype
    mask_tail = first["mask"].shape[1:]
    action_dtype = first["action"].dtype
    first.close()

    total_steps = 0
    lengths: list[int] = []
    for i, p in enumerate(paths):
        with np.load(p) as data:
            n = int(data["action"].shape[0])
        total_steps += n
        lengths.append(n)
        if (i + 1) % 100 == 0:
            print(f"  scanned {i + 1}/{len(paths)}  total_steps={total_steps}",
                  file=sys.stderr)
    print(f"Total steps: {total_steps}", file=sys.stderr)

    # Pre-allocate
    print("Allocating output arrays...", file=sys.stderr)
    out_obs = {
        k: np.empty((total_steps, *obs_tail_shapes[k]), dtype=obs_dtypes[k])
        for k in obs_keys
    }
    out_mask = np.empty((total_steps, *mask_tail), dtype=mask_dtype)
    out_action = np.empty(total_steps, dtype=action_dtype)
    out_lengths = np.asarray(lengths, dtype=np.int32)

    # Second pass: stream copy
    print("Streaming copy...", file=sys.stderr)
    cursor = 0
    for i, p in enumerate(paths):
        with np.load(p) as data:
            n = int(data["action"].shape[0])
            for k in obs_keys:
                out_obs[k][cursor: cursor + n] = data[f"obs__{k}"]
            out_mask[cursor: cursor + n] = data["mask"]
            out_action[cursor: cursor + n] = data["action"]
        cursor += n
        if (i + 1) % 100 == 0:
            print(f"  merged {i + 1}/{len(paths)}", file=sys.stderr)

    # Save
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_dict = {f"obs__{k}": v for k, v in out_obs.items()}
    save_dict["action_mask"] = out_mask
    save_dict["action"] = out_action
    save_dict["episode_length"] = out_lengths

    saver = np.savez if args.uncompressed else np.savez_compressed
    print(f"Saving to {out_path} ({'uncompressed' if args.uncompressed else 'compressed'})...", file=sys.stderr)
    saver(out_path, **save_dict)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", file=sys.stderr)
    print(f"  total_steps: {total_steps}")
    print(f"  kept_episodes: {len(paths)}")
    print(f"  obs_keys: {obs_keys}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
