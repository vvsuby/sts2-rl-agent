"""Token policy for the game backend: entity Transformer + candidate scoring.

Tokens come from :func:`sts2_env.game.entities.encode_entities`.  Each legal
action is scored from its source token, its target token, its kind and the
global token, so the output never has slots for actions that do not exist.
The same class makes the teacher and the student; only the size differs.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from sts2_env.game.entities import KINDS, NUM_DIM, TYPES, VOCAB

SIZES = {
    "student": dict(d=128, layers=4, heads=4),   # ~1.3M parameters: trains on an RTX 3060 / 4060
    "teacher": dict(d=256, layers=6, heads=8),   # ~6M parameters: the RTX 4080 run
}
MAX_SLOT = 8


class EntityPolicy(nn.Module):
    def __init__(self, d: int = 128, layers: int = 4, heads: int = 4):
        super().__init__()
        self.config = dict(d=d, layers=layers, heads=heads)
        self.id_emb = nn.Embedding(VOCAB, d, padding_idx=0)
        self.type_emb = nn.Embedding(len(TYPES), d)
        self.slot_emb = nn.Embedding(MAX_SLOT, d)
        self.num = nn.Linear(NUM_DIM, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.kind_emb = nn.Embedding(len(KINDS), d)
        self.score = nn.Sequential(nn.Linear(4 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.value = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, b: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """(logits [B, C], -1e9 on padding so masked terms stay finite in gradients, value [B])."""
        x = (self.id_emb(b["tok_id"]) + self.type_emb(b["tok_type"])
             + self.slot_emb(b["tok_slot"].clamp(max=MAX_SLOT - 1)) + self.num(b["tok_num"]))
        h = self.norm(self.enc(x, src_key_padding_mask=~b["tok_mask"]))
        g = h[:, 0]
        hz = torch.cat([h, torch.zeros_like(h[:, :1])], 1)  # index T = "no token"
        T = h.shape[1]

        def pick(idx):
            idx = torch.where(idx < 0, torch.full_like(idx, T), idx)
            return torch.gather(hz, 1, idx.unsqueeze(-1).expand(-1, -1, h.shape[-1]))

        C = b["cand_kind"].shape[1]
        feats = torch.cat([pick(b["cand_src"]), pick(b["cand_tgt"]), self.kind_emb(b["cand_kind"]),
                           g.unsqueeze(1).expand(-1, C, -1)], -1)
        logits = self.score(feats).squeeze(-1).masked_fill(~b["cand_mask"], -1e9)
        return logits, self.value(g).squeeze(-1)


def make(size: str = "student") -> EntityPolicy:
    return EntityPolicy(**SIZES[size])


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def collate(samples: list[dict], device="cpu") -> dict[str, torch.Tensor]:
    """Pad a list of encode_entities() outputs into one batch."""
    B = len(samples)
    T = max(len(s["tok_type"]) for s in samples)
    C = max(len(s["cand_kind"]) for s in samples)
    out = {
        "tok_type": np.zeros((B, T), np.int64), "tok_id": np.zeros((B, T), np.int64),
        "tok_slot": np.zeros((B, T), np.int64), "tok_num": np.zeros((B, T, NUM_DIM), np.float32),
        "tok_mask": np.zeros((B, T), bool),
        "cand_kind": np.zeros((B, C), np.int64), "cand_src": np.full((B, C), -1, np.int64),
        "cand_tgt": np.full((B, C), -1, np.int64), "cand_mask": np.zeros((B, C), bool),
    }
    for i, s in enumerate(samples):
        n, c = len(s["tok_type"]), len(s["cand_kind"])
        for k in ("tok_type", "tok_id", "tok_slot", "tok_num"):
            out[k][i, :n] = s[k]
        out["tok_mask"][i, :n] = True
        for k in ("cand_kind", "cand_src", "cand_tgt"):
            out[k][i, :c] = s[k]
        out["cand_mask"][i, :c] = True
    return {k: torch.as_tensor(v, device=device) for k, v in out.items()}
