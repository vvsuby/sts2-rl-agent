"""Custom Stable-Baselines3 feature extractor for the Dict observation.

This module provides :class:`STS2FeaturesExtractor`, a torch ``nn.Module``
that converts the dict observation produced by :class:`STS2RunEnv` into a
flat feature vector consumable by ``MaskablePPO``'s ``MlpExtractor``.

The key difference from a generic ``CombinedExtractor`` is the
``nn.Embedding`` for hand-card identities. Instead of asking the policy to
treat each card slot's normalised-index scalar as a distance-meaningful
number, every card ID maps to a learnable ``card_embed_dim`` vector. Cards
that play similarly converge to similar embeddings, giving the policy a
dense representation that generalises to rarely seen cards.

Usage with MaskablePPO::

    from sb3_contrib import MaskablePPO
    from sts2_env.gym_env.policy import STS2FeaturesExtractor, STS2_EXTRACTOR_KWARGS

    model = MaskablePPO(
        "MultiInputPolicy",
        env,
        policy_kwargs=dict(
            features_extractor_class=STS2FeaturesExtractor,
            features_extractor_kwargs=STS2_EXTRACTOR_KWARGS,
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
        ),
        ...
    )
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from sts2_env.gym_env.run_env import (
    OBS_KEY_COMBAT_SCALAR,
    OBS_KEY_DECK_COUNTS,
    OBS_KEY_DECK_UPGRADED_COUNTS,
    OBS_KEY_ENEMY_FEATURES,
    OBS_KEY_ENEMY_RICH_FEATURES,
    OBS_KEY_HAND_CARD_FEATURES,
    OBS_KEY_HAND_CARD_IDS,
    OBS_KEY_MAP_LOOKAHEAD,
    OBS_KEY_FUTURE_INTENTS,
    OBS_KEY_MAP_OPTIONS,
    OBS_KEY_PILE_CONTENTS,
    OBS_KEY_PILE_SUMMARY,
    OBS_KEY_POTIONS,
    OBS_KEY_RELICS,
    OBS_KEY_RUN_SCALAR,
)

try:
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
except ImportError as exc:  # pragma: no cover - SB3 is optional at runtime
    raise ImportError(
        "STS2FeaturesExtractor requires stable-baselines3. "
        "Install with: pip install 'sts2-rl-agent[train]'"
    ) from exc


# Default hyperparameters; override via STS2_EXTRACTOR_KWARGS or kwargs.
DEFAULT_CARD_EMBED_DIM = 32
DEFAULT_FEATURES_DIM = 512

STS2_EXTRACTOR_KWARGS: dict[str, Any] = {
    "card_embed_dim": DEFAULT_CARD_EMBED_DIM,
    "features_dim": DEFAULT_FEATURES_DIM,
}


class STS2FeaturesExtractor(BaseFeaturesExtractor):
    """Feature extractor for the STS2RunEnv Dict observation.

    Parameters
    ----------
    observation_space : gymnasium.spaces.Dict
        Must match the schema exported by ``run_env.OBS_KEY_*``.
    card_embed_dim : int
        Dimension of the learnable per-card embedding.
    features_dim : int
        Output dimensionality after the final ``nn.Linear``.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        card_embed_dim: int = DEFAULT_CARD_EMBED_DIM,
        features_dim: int = DEFAULT_FEATURES_DIM,
    ):
        super().__init__(observation_space, features_dim=features_dim)

        hand_ids_space = observation_space[OBS_KEY_HAND_CARD_IDS]
        hand_feat_space = observation_space[OBS_KEY_HAND_CARD_FEATURES]
        enemy_space = observation_space[OBS_KEY_ENEMY_FEATURES]

        # The embedding vocabulary covers IDs 0..CARD_ID_VOCAB_SIZE-1 where 0
        # is the "empty slot" padding. Box.high is inclusive in gymnasium.
        vocab_size = int(hand_ids_space.high[0]) + 1
        self.card_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=card_embed_dim,
            padding_idx=0,
        )

        max_hand_size = hand_ids_space.shape[0]
        n_card_features = hand_feat_space.shape[1]
        n_enemy_slots, n_enemy_features = enemy_space.shape

        # Optional deck-composition slice; auto-detect from the obs schema
        # so this extractor works for envs trained with and without it.
        self._has_deck_feature = OBS_KEY_DECK_COUNTS in observation_space.spaces
        deck_feature_size = (
            observation_space[OBS_KEY_DECK_COUNTS].shape[0]
            if self._has_deck_feature else 0
        )

        # Optional upgraded-count slice (pairs with deck_counts).
        self._has_deck_upgraded = OBS_KEY_DECK_UPGRADED_COUNTS in observation_space.spaces
        deck_upgraded_size = (
            observation_space[OBS_KEY_DECK_UPGRADED_COUNTS].shape[0]
            if self._has_deck_upgraded else 0
        )

        # Optional rich enemy features (multi-intent + extended powers).
        self._has_enemy_rich = OBS_KEY_ENEMY_RICH_FEATURES in observation_space.spaces
        if self._has_enemy_rich:
            n_e_slots, n_e_rich = observation_space[OBS_KEY_ENEMY_RICH_FEATURES].shape
            enemy_rich_size = n_e_slots * n_e_rich
        else:
            enemy_rich_size = 0

        # Optional pile contents (per-card counts per pile).
        self._has_pile_contents = OBS_KEY_PILE_CONTENTS in observation_space.spaces
        if self._has_pile_contents:
            n_piles, n_pile_cards = observation_space[OBS_KEY_PILE_CONTENTS].shape
            pile_contents_size = n_piles * n_pile_cards
        else:
            pile_contents_size = 0

        # Optional map lookahead (path-order info per branch).
        self._has_map_lookahead = OBS_KEY_MAP_LOOKAHEAD in observation_space.spaces
        if self._has_map_lookahead:
            shp = observation_space[OBS_KEY_MAP_LOOKAHEAD].shape
            map_lookahead_size = int(np.prod(shp))
        else:
            map_lookahead_size = 0

        # Optional future-intent slice (each enemy's next N turn intents).
        self._has_future_intents = OBS_KEY_FUTURE_INTENTS in observation_space.spaces
        if self._has_future_intents:
            shp = observation_space[OBS_KEY_FUTURE_INTENTS].shape
            future_intents_size = int(np.prod(shp))
        else:
            future_intents_size = 0

        # Map-options slice (introduced after the first round of training).
        # Auto-detect so older checkpoints (without the slice) keep loading.
        self._has_map_options = OBS_KEY_MAP_OPTIONS in observation_space.spaces
        if self._has_map_options:
            n_map_slots, n_map_types = observation_space[OBS_KEY_MAP_OPTIONS].shape
            map_options_flat_size = n_map_slots * n_map_types
        else:
            map_options_flat_size = 0

        # After flattening, the total per-step feature count fed to the MLP is:
        flat_input_size = (
            observation_space[OBS_KEY_COMBAT_SCALAR].shape[0]
            + max_hand_size * (card_embed_dim + n_card_features)
            + observation_space[OBS_KEY_PILE_SUMMARY].shape[0]
            + n_enemy_slots * n_enemy_features
            + observation_space[OBS_KEY_RUN_SCALAR].shape[0]
            + observation_space[OBS_KEY_RELICS].shape[0]
            + observation_space[OBS_KEY_POTIONS].shape[0]
            + map_options_flat_size
            + deck_feature_size
            + deck_upgraded_size
            + enemy_rich_size
            + pile_contents_size
            + map_lookahead_size
            + future_intents_size
        )

        self.mlp = nn.Sequential(
            nn.Linear(flat_input_size, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        # Look up each hand-card slot's embedding. Empty slots (id 0) map
        # to the zero vector via ``padding_idx``.
        card_ids = observations[OBS_KEY_HAND_CARD_IDS]
        if card_ids.dtype != torch.long:
            card_ids = card_ids.long()
        card_embeds = self.card_embedding(card_ids)  # [B, 10, embed_dim]
        hand_features = observations[OBS_KEY_HAND_CARD_FEATURES]
        # Concat per-slot embedding with continuous/flag features along dim=-1
        hand = torch.cat([card_embeds, hand_features], dim=-1)
        hand_flat = hand.flatten(start_dim=1)  # [B, 10 * (embed + feat)]

        parts = [
            observations[OBS_KEY_COMBAT_SCALAR],
            hand_flat,
            observations[OBS_KEY_PILE_SUMMARY],
            observations[OBS_KEY_ENEMY_FEATURES].flatten(start_dim=1),
            observations[OBS_KEY_RUN_SCALAR],
            observations[OBS_KEY_RELICS],
            observations[OBS_KEY_POTIONS],
        ]
        if self._has_map_options:
            parts.append(observations[OBS_KEY_MAP_OPTIONS].flatten(start_dim=1))
        if self._has_deck_feature:
            parts.append(observations[OBS_KEY_DECK_COUNTS])
        if self._has_deck_upgraded:
            parts.append(observations[OBS_KEY_DECK_UPGRADED_COUNTS])
        if self._has_enemy_rich:
            parts.append(observations[OBS_KEY_ENEMY_RICH_FEATURES].flatten(start_dim=1))
        if self._has_pile_contents:
            parts.append(observations[OBS_KEY_PILE_CONTENTS].flatten(start_dim=1))
        if self._has_map_lookahead:
            parts.append(observations[OBS_KEY_MAP_LOOKAHEAD].flatten(start_dim=1))
        if self._has_future_intents:
            parts.append(observations[OBS_KEY_FUTURE_INTENTS].flatten(start_dim=1))
        flat = torch.cat(parts, dim=1)
        return self.mlp(flat)
