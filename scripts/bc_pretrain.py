"""Behaviour-clone the heuristic bot into a MaskablePPO-compatible policy.

Loads the npz dataset produced by ``collect_bc_dataset.py``, builds a
MaskablePPO with our usual extractor (so the saved weights are loadable by
``train_full_run.py --init-from``), and runs masked cross-entropy SL on the
recorded ``(obs, mask, action)`` tuples.

Usage::

    python scripts/bc_pretrain.py \
        --dataset output/bc_dataset_act1.npz \
        --epochs 5 --batch-size 256 \
        --out output/bc_pretrained.zip
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=str, required=True)
    p.add_argument("--out", type=str, default="output/bc_pretrained.zip")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--max-acts", type=int, default=1)
    args = p.parse_args(argv)

    sys.path.insert(0, str(Path.cwd()))
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.wrappers import ActionMasker
    from stable_baselines3.common.vec_env import DummyVecEnv

    from sts2_env.gym_env.run_env import STS2RunEnv

    print(f"Loading dataset: {args.dataset}", file=sys.stderr)
    data = np.load(args.dataset)
    # Reconstruct obs dict
    obs_keys = [k[len("obs__"):] for k in data.files if k.startswith("obs__")]
    obs_arrays = {k: data[f"obs__{k}"] for k in obs_keys}
    masks = data["action_mask"]
    actions = data["action"]
    N = actions.shape[0]
    print(f"  steps:      {N}", file=sys.stderr)
    print(f"  obs slices: {obs_keys}", file=sys.stderr)
    print(f"  mask shape: {masks.shape}", file=sys.stderr)
    if N == 0:
        print("Dataset is empty.", file=sys.stderr)
        return 1

    # Build an env (only used to construct the MaskablePPO policy with the
    # correct obs/action spaces -- we never step it).
    def _make_env():
        env = STS2RunEnv(
            character_id="Ironclad", max_acts=args.max_acts,
            reward_shaping=True,
            include_deck_features=True, include_deck_upgrade_counts=True,
            include_map_options=True, include_enemy_rich_features=True,
            include_pile_contents=True, include_map_lookahead=True,
            include_future_intents=True,
        )
        return ActionMasker(env, lambda e: e.unwrapped.action_masks())
    vec_env = DummyVecEnv([_make_env])

    # Match training-time hyperparams (matters only for buffer/training, not
    # for BC weights; but keep the policy_kwargs / lr consistent so the
    # saved zip loads cleanly into train_full_run.py).
    from sts2_env.gym_env.policy import STS2FeaturesExtractor, STS2_EXTRACTOR_KWARGS
    model = MaskablePPO(
        "MultiInputPolicy", vec_env, learning_rate=args.lr,
        n_steps=128, batch_size=128, verbose=0,
        policy_kwargs=dict(
            features_extractor_class=STS2FeaturesExtractor,
            features_extractor_kwargs=STS2_EXTRACTOR_KWARGS,
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
        ),
    )
    policy = model.policy
    device = next(policy.parameters()).device
    print(f"  device: {device}", file=sys.stderr)

    # Convert dataset to torch tensors (on CPU; move per-batch to device).
    # The collection script downcasts obs (float32->float16, int64->int16) to
    # save memory at collection time. Cast back to the dtypes the policy
    # expects before building tensors.
    def _restore_dtype(arr: np.ndarray) -> np.ndarray:
        if arr.dtype == np.float16:
            return arr.astype(np.float32)
        if arr.dtype == np.int16:
            return arr.astype(np.int64)
        return arr
    obs_torch = {k: torch.from_numpy(_restore_dtype(v)) for k, v in obs_arrays.items()}
    mask_torch = torch.from_numpy(masks.astype(np.bool_))
    action_torch = torch.from_numpy(actions.astype(np.int64))

    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    ce = nn.CrossEntropyLoss()
    bs = args.batch_size

    for ep in range(args.epochs):
        perm = torch.randperm(N)
        ep_loss = 0.0
        ep_acc = 0.0
        n_steps = 0
        for start in range(0, N, bs):
            idx = perm[start : start + bs]
            batch_obs = {k: v[idx].to(device) for k, v in obs_torch.items()}
            batch_mask = mask_torch[idx].to(device)
            batch_action = action_torch[idx].to(device)

            # Forward through extractor -> action logits, masked
            features = policy.extract_features(batch_obs)
            latent_pi, _ = policy.mlp_extractor(features)
            logits = policy.action_net(latent_pi)
            # Apply action mask (set masked-out logits to -inf so they have
            # zero probability and zero gradient).
            logits = logits.masked_fill(~batch_mask, -1e9)
            loss = ce(logits, batch_action)

            opt.zero_grad()
            loss.backward()
            opt.step()

            ep_loss += float(loss.item()) * len(idx)
            pred = logits.argmax(dim=-1)
            ep_acc += float((pred == batch_action).float().sum().item())
            n_steps += len(idx)
        print(
            f"epoch {ep + 1}/{args.epochs}  "
            f"loss={ep_loss / max(1, n_steps):.4f}  "
            f"acc={ep_acc / max(1, n_steps):.3f}",
            file=sys.stderr,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out_path))
    print(f"\nSaved: {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
