"""Token policy for the game backend: entity Transformer + candidate scoring.

Tokens come from :func:`sts2_env.game.entities.encode_entities`.  Each legal
action is scored from its source token, its target token, its kind and the
global token, so the output never has slots for actions that do not exist.
The same class makes the teacher and the student; only the size differs.
"""

from __future__ import annotations

import contextlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sts2_env.game.entities import (CAND_DIM, ID2_VOCAB, KEEP_ALIVE, KINDS, NUM3, NUM_DIM, NUMS, NUMS_ROOM, PRIV_KEYS, PRIV_MAX,
                                    STAT_SLOTS, STAT_VOCAB, TYPES, VOCAB)
from sts2_env.game.rollout_worker import FLAT, least

SIZES = {
    "student": dict(d=128, layers=4, heads=4),   # 4,079,620 parameters: trains on an RTX 3060 / 4060
    "teacher": dict(d=256, layers=6, heads=8),   # 11,540,996 parameters: the RTX 4080 run
}
MAX_SLOT = 8


def encode(enc: nn.TransformerEncoder, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """What *enc* (norm first, relu, no dropout) gives for x [B, T, d] where *mask* [B, T] is True, worked out from its weights
    without nn.MultiheadAttention's bookkeeping: a PPO update took 5.1 s instead of 6.2 (12-23). Under autocast everything here
    is in bf16, the sums and layer norms too, which autocast leaves in float32: another 11% (cosine to float32's gradient 1.0000)."""
    B, T, d = x.shape
    half = torch.is_autocast_enabled(x.device.type)
    t = torch.get_autocast_dtype(x.device.type) if half else x.dtype

    def do(m, y):  # a linear layer or a layer norm (a module's own call without autocast: train_entity.health() listens there)
        if not half:
            return m(y)
        w, b = m.weight.to(t), m.bias.to(t)
        return F.linear(y, w, b) if isinstance(m, nn.Linear) else F.layer_norm(y, m.normalized_shape, w, b, m.eps)

    with torch.autocast(x.device.type, enabled=False):
        x = x.to(t)
        for l in enc.layers:
            a = l.self_attn
            q, k, v = F.linear(do(l.norm1, x), a.in_proj_weight.to(t), a.in_proj_bias.to(t)).view(B, T, 3, a.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
            x = x + do(a.out_proj, F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None]).transpose(1, 2).reshape(B, T, d))
            x = x + do(l.linear2, F.relu(do(l.linear1, do(l.norm2, x)), inplace=True))
    return x


class EntityPolicy(nn.Module):
    half = False  # the encoder in bf16, the rest in float32: train_entity's acting copy under --amp
    critic_pull = 1.0  # share of the critic's (and the boss head's) gradient that reaches the shared body (train_entity --critic-pull)

    def __init__(self, d: int = 128, layers: int = 4, heads: int = 4, hl_bins: int = 0, hl_range=(-4.0, 12.0),
                 priv: bool = False, gain: bool = False):
        super().__init__()
        self.config = dict(d=d, layers=layers, heads=heads)
        # HL-Gauss critic (Stop Regressing, 2024): the value heads give logits over hl_bins equal bins of the
        # return on hl_range, trained by cross-entropy (hl_loss); the value is the mean. 0 = the scalar critic.
        self.hl_bins = hl_bins
        if hl_bins:
            self.config.update(hl_bins=hl_bins, hl_range=tuple(float(x) for x in hl_range))
            edges = torch.linspace(float(hl_range[0]), float(hl_range[1]), hl_bins + 1)
            self.register_buffer("hl_edges", edges)
            self.register_buffer("hl_centers", (edges[:-1] + edges[1:]) / 2)
        self.id_emb = nn.Embedding(VOCAB, d, padding_idx=0)
        self.type_emb = nn.Embedding(len(TYPES), d)
        self.slot_emb = nn.Embedding(MAX_SLOT, d)
        self.num = nn.Linear(NUM_DIM, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.kind_emb = nn.Embedding(len(KINDS), d)
        # Per-candidate engine values (entities.CAND_DIM). Starts at zero, so a checkpoint from before
        # they existed (loaded without these weights) scores every action exactly as it did.
        self.cand_num = nn.Linear(CAND_DIM, d)
        nn.init.zeros_(self.cand_num.weight)
        nn.init.zeros_(self.cand_num.bias)
        # Observation v3 numbers per token (entities.NUM3); zero at the start for the same reason.
        self.num3 = nn.Linear(NUM3, d)
        nn.init.zeros_(self.num3.weight)
        nn.init.zeros_(self.num3.bias)
        # Observation v4 (entities.py), zero at the start like the layers above: a second id row per token,
        # so two ids that share a row of id_emb still differ, and a table of named numbers (card variables,
        # keywords, rarity, relic and potion variables), each read from two rows and scaled by its value.
        self.id_emb2 = nn.Embedding(ID2_VOCAB, d, padding_idx=0)
        self.stat_emb = nn.EmbeddingBag(STAT_VOCAB, d, mode="sum", padding_idx=0)
        nn.init.zeros_(self.id_emb2.weight)
        nn.init.zeros_(self.stat_emb.weight)
        self.score = nn.Sequential(nn.Linear(4 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.value = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, hl_bins or 1))
        # Out-of-combat decisions (map, rest, card pick, shop) get their own critic: their returns
        # (the --ooc-chain) span floors, not one fight. Copied from value when loading older checkpoints.
        self.value_ooc = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, hl_bins or 1))
        # Auxiliary: logit of "this run beats the boss of the act it is in" (train_entity --aux-boss).
        self.boss_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        # A logit offset per entities.KEEP_ALIVE option (cand_flag; slot 0 = every other candidate, always 0).
        # train_entity --floor steers it so the option's mean probability does not sink under the floor.
        # A buffer: it travels with the weights, no optimizer moves it, and it is 0 unless --floor was used.
        self.register_buffer("alive_bias", torch.zeros(1 + len(KEEP_ALIVE)))
        # Privileged critic (train_entity --priv-critic; the user's go-ahead 12-21): in a fight the value heads also
        # read the next cards of the draw pile in draw order (the p_ tokens, entities.PRIV_MAX) through one attention
        # from the global token; the policy reads the plain global token and never sees them. Registered last, so a
        # fork keeps every other parameter's Adam moments (fork_run.py --priv). The residual starts at zero: the
        # values start as the plain critic's. Row 0 of priv_pos is a key every row has (no all-masked attention).
        self.priv = priv
        if priv:
            self.config["priv"] = True
            self.priv_pos = nn.Embedding(PRIV_MAX + 1, d)
            self.priv_attn = nn.MultiheadAttention(d, heads, batch_first=True)
            self.priv_out = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
            nn.init.zeros_(self.priv_out[2].weight)
            nn.init.zeros_(self.priv_out[2].bias)
        # Expected gain (train_entity --pick-gain): per candidate of a decision outside fights, how much higher the value
        # will stand right behind it, rewards included. Registered last and zero at the start, like the layers above.
        self.gain = None
        if gain:
            self.config["gain"] = True
            self.gain = nn.Sequential(nn.Linear(4 * d, d), nn.GELU(), nn.Linear(d, 1))
            nn.init.zeros_(self.gain[2].weight)
            nn.init.zeros_(self.gain[2].bias)

    def load_state_dict(self, state, strict: bool = True, **kw):
        state = dict(state)
        for k in [k for k in state if k.startswith("value.")]:
            state.setdefault("value_ooc." + k[len("value."):], state[k])
        for key, width in (("cand_num.weight", CAND_DIM), ("num3.weight", NUM3)):
            w = state.get(key)
            if w is not None and w.shape[1] < width:  # columns added later: zero weights, same outputs
                state[key] = torch.cat([w, w.new_zeros(w.shape[0], width - w.shape[1])], 1)
        held = state.get("alive_bias")
        if held is not None and len(held) < len(self.alive_bias):  # options added to KEEP_ALIVE later start at 0
            state["alive_bias"] = torch.cat([held, held.new_zeros(len(self.alive_bias) - len(held))])
        if self.hl_bins:
            for head in ("value", "value_ooc"):
                w, b = state.get(head + ".2.weight"), state.get(head + ".2.bias")
                if w is not None and w.shape[0] == 1:  # a scalar critic's checkpoint
                    state[head + ".2.weight"], state[head + ".2.bias"] = hl_from_scalar(w, b, self.hl_centers)
            state.setdefault("hl_edges", self.hl_edges)
            state.setdefault("hl_centers", self.hl_centers)
        if self.priv or self.gain is not None:  # a checkpoint without these layers: they keep their start (zero output)
            for k, v in super().state_dict().items():
                if k.startswith(("priv_", "gain.")):
                    state.setdefault(k, v)
        return super().load_state_dict(state, strict, **kw)

    def _embed(self, b: dict[str, torch.Tensor], p: str = "") -> torch.Tensor:
        """Token vectors [B, T, d] of the arrays b[p + "tok_..."]; the p_ tokens (privileged) have no slot."""
        B, T = b[p + "tok_id"].shape
        if not p and "stat_at" in b:  # Flat.batch(): the stats as one list, token after token
            n = torch.zeros(B * T, dtype=torch.long, device=b["stat_at"].device).index_add_(0, b["stat_at"], torch.ones_like(b["stat_at"]))
            stats = F.embedding_bag(b["stat_id"], self.stat_emb.weight, n.cumsum(0) - n, mode="sum", per_sample_weights=b["stat_val"])
        else:
            stats = self.stat_emb(b[p + "tok_stat"].reshape(B * T, -1), per_sample_weights=b[p + "tok_stat_val"].reshape(B * T, -1))
        slot = 0 if p else self.slot_emb(b["tok_slot"].clamp(max=MAX_SLOT - 1))
        return (self.id_emb(b[p + "tok_id"]) + self.id_emb2(b[p + "tok_id2"]) + self.type_emb(b[p + "tok_type"])
                + slot + self.num(b[p + "tok_num"]) + self.num3(b[p + "tok_num3"]) + stats.reshape(B, T, -1))

    def forward(self, b: dict[str, torch.Tensor], aux: bool = False, dist: bool = False, plain: bool = False, gains: bool = False):
        """(logits [B, C], -1e9 on padding so masked terms stay finite in gradients, value [B]);
        with aux, also the boss logit [B]; with dist, the value logits [B, hl_bins] (None without HL); with plain,
        last the value and value logits of the plain critic (without the p_ tokens; the actor's value); with gains, last
        the expected gain of each candidate [B, C]."""
        x = self._embed(b)
        B = x.shape[0]
        # cache_enabled=False: PyTorch supports half precision inside a CUDA graph (GraphedPolicy) only without the weight cache
        with torch.autocast(x.device.type, torch.bfloat16, cache_enabled=False) if self.half else contextlib.nullcontext():
            h = self.norm(encode(self.enc, x, b["tok_mask"]))
        g = h[:, 0]
        hz = torch.cat([h, torch.zeros_like(h[:, :1])], 1)  # index T = "no token"
        T = h.shape[1]

        def pick(idx):
            idx = torch.where(idx < 0, torch.full_like(idx, T), idx)
            return torch.gather(hz, 1, idx.unsqueeze(-1).expand(-1, -1, h.shape[-1]))

        C = b["cand_kind"].shape[1]
        feats = torch.cat([pick(b["cand_src"]), pick(b["cand_tgt"]),
                           self.kind_emb(b["cand_kind"]) + self.cand_num(b["cand_num"]),
                           g.unsqueeze(1).expand(-1, C, -1)], -1)
        held = self.alive_bias[b["cand_flag"]] if b.get("bias") is None else b["bias"].gather(1, b["cand_flag"])
        logits = (self.score(feats).squeeze(-1) + held).masked_fill(~b["cand_mask"], -1e9)
        combat = in_fight(b)

        def heads(x):  # (value [B], value logits [B, hl_bins] or None)
            if self.hl_bins:  # in float32: the logits of a converted scalar head are large (hl_from_scalar)
                with torch.autocast(x.device.type, enabled=False):
                    xf = x.float()
                    vl = torch.where(combat[:, None], self.value(xf), self.value_ooc(xf))
                    return torch.softmax(vl, -1) @ self.hl_centers, vl
            return torch.where(combat, self.value(x).squeeze(-1), self.value_ooc(x).squeeze(-1)), None

        def weak(x):  # the same number; of the critic's gradient only critic_pull goes further back
            return x if self.critic_pull == 1 else x.detach() + self.critic_pull * (x - x.detach())

        gv = g = weak(g)  # the logits are done: from here on only the critic and the boss head read g
        if self.priv and "p_mask" in b:  # the critic's input only: logits and the boss head read g
            n = b["p_mask"].shape[1]
            keys = torch.cat([self.priv_pos.weight[:1].expand(B, 1, -1), weak(self._embed(b, "p_")) + self.priv_pos.weight[1:n + 1]], 1)
            ignore = torch.cat([torch.zeros_like(b["p_mask"][:, :1]), ~b["p_mask"]], 1)
            att = self.priv_attn(g.unsqueeze(1), keys, keys, key_padding_mask=ignore, need_weights=False)[0].squeeze(1)
            gv = g + b["p_mask"].any(-1, keepdim=True) * self.priv_out(torch.cat([g, att], -1))
        value, vl = heads(gv)
        out = (logits, value) + ((self.boss_head(g).squeeze(-1),) if aux else ())
        out = out + (vl,) if dist else out
        out = out + heads(g) if plain else out
        return out + (self.gain(feats).squeeze(-1),) if gains else out


def in_fight(b: dict[str, torch.Tensor]) -> torch.Tensor:
    """[B]: decisions inside a fight (rollout_worker.is_combat): an end-turn or play-card candidate, or the enemies in view.
    A choice of a card in a fight shows them since the engine of 12-23; before, it was blind to the fight, went to the
    out-of-combat value head, and that head was off by 1.4 (a run won pays 4) in act 3."""
    return ((b["cand_mask"] & (b["cand_kind"] <= 1)).any(-1) | (b["tok_mask"] & (b["tok_type"] == TYPES.index("enemy"))).any(-1))


HL_INIT_SD = 1.0  # width of the normal curve a scalar critic's value becomes (hl_from_scalar)


def hl_from_scalar(w: torch.Tensor, b: torch.Tensor, centers: torch.Tensor, sd: float = HL_INIT_SD):
    """Final layer (weight [K, d], bias [K]) whose bin logits are those of a normal curve of width sd centred
    on the scalar head's value v = w @ h + b: -(c - v)^2 / 2sd^2 = c v / sd^2 - c^2 / 2sd^2 - v^2 / 2sd^2, and
    the last term is the same for every bin, so softmax drops it. The mean over the bins is then v (inside the
    range, a few sd from its ends): the critic starts where the scalar one was."""
    c = centers.to(w.device, w.dtype)[:, None]
    return c * w / sd ** 2, (c[:, 0] * b) / sd ** 2 - c[:, 0] ** 2 / (2 * sd ** 2)


def hl_target(ret: torch.Tensor, edges: torch.Tensor, sigma: float) -> torch.Tensor:
    """HL-Gauss target: the mass of a normal(ret, sigma) in each bin; the mass beyond the range goes to the
    end bins, so every row sums to 1."""
    cdf = torch.special.ndtr((edges[None, 1:-1] - ret[:, None]) / sigma)  # inner edges
    cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf, torch.ones_like(cdf[:, :1])], 1)
    return cdf[:, 1:] - cdf[:, :-1]


def hl_loss(vl: torch.Tensor, ret: torch.Tensor, edges: torch.Tensor, sigma_bins: float = 0.75) -> torch.Tensor:
    """Cross-entropy of the value logits [B, K] against hl_target; sigma = sigma_bins bin widths (the paper's 0.75)."""
    sigma = sigma_bins * float(edges[1] - edges[0])
    return -(hl_target(ret.float(), edges, sigma) * torch.log_softmax(vl.float(), -1)).sum(-1).mean()


def make(size: str = "student") -> EntityPolicy:
    return EntityPolicy(**SIZES[size])


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def collate(samples: list[dict], device="cpu", shape: tuple[int, int, int] | None = None) -> dict[str, torch.Tensor]:
    """Pad a list of encode_entities() outputs into one batch; *shape* = at least (rows, tokens, candidates).
    Rows past the samples keep one (zero) token so their attention stays finite."""
    B, T, C = shape or (0, 0, 0)
    B = max(B, len(samples))
    T = max([T] + [len(s["tok_type"]) for s in samples])
    C = max([C] + [len(s["cand_kind"]) for s in samples])
    out = {
        "tok_type": np.zeros((B, T), np.int64), "tok_id": np.zeros((B, T), np.int64),
        "tok_slot": np.zeros((B, T), np.int64), "tok_num": np.zeros((B, T, NUM_DIM), np.float32),
        "tok_num3": np.zeros((B, T, NUM3), np.float32), "explore": np.zeros(B, np.float32),
        "tok_id2": np.zeros((B, T), np.int64), "tok_stat": np.zeros((B, T, 2 * STAT_SLOTS), np.int64),
        "tok_stat_val": np.zeros((B, T, 2 * STAT_SLOTS), np.float32),
        "tok_mask": np.zeros((B, T), bool),
        "cand_kind": np.zeros((B, C), np.int64), "cand_src": np.full((B, C), -1, np.int64),
        "cand_tgt": np.full((B, C), -1, np.int64), "cand_mask": np.zeros((B, C), bool),
        "cand_num": np.zeros((B, C, CAND_DIM), np.float32),
        "cand_flag": np.zeros((B, C), np.int64),  # entities.KEEP_ALIVE (the model does not read it; the PPO loss does)
    }
    out["tok_mask"][len(samples):, 0] = True
    for i, s in enumerate(samples):
        n, c = len(s["tok_type"]), len(s["cand_kind"])
        for k in ("tok_type", "tok_id", "tok_slot"):
            out[k][i, :n] = s[k]
        if isinstance(s["tok_num"], tuple):  # rollout_worker.pack: (flat index, value) of all that is not 0
            for k in ("tok_num", "tok_num3"):
                out[k][i].reshape(-1)[s[k][0]] = s[k][1]
        else:
            out["tok_num"][i, :n] = s["tok_num"]
            if "tok_num3" in s:
                out["tok_num3"][i, :n, :s["tok_num3"].shape[1]] = s["tok_num3"]  # older samples: fewer columns
        out["tok_mask"][i, :n] = True
        for k in ("cand_kind", "cand_src", "cand_tgt"):
            out[k][i, :c] = s[k]
        if "cand_num" in s:  # samples saved before the field existed stay zero
            out["cand_num"][i, :c, :s["cand_num"].shape[1]] = s["cand_num"]  # older samples: fewer columns
        if "tok_stat" in s:  # samples from before observation v4 keep zeros: the same as no stats, no second id
            out["tok_id2"][i, :n], out["tok_stat"][i, :n], out["tok_stat_val"][i, :n] = s["tok_id2"], s["tok_stat"], s["tok_stat_val"]
        if "cand_flag" in s:
            out["cand_flag"][i, :c] = s["cand_flag"]
        out["explore"][i] = s.get("explore", 0.0)
        out["cand_mask"][i, :c] = True
    out.update(_pad_priv(samples, B))
    return {k: torch.as_tensor(v, device=device) for k, v in out.items()}


def _pad_priv(samples: list[dict], B: int) -> dict[str, np.ndarray]:
    """The privileged critic's draw order (entities.PRIV_MAX) of the samples that carry one; p_mask False = no card."""
    out = {}
    P = max((len(s["p_tok_id"]) for s in samples if "p_tok_id" in s), default=0)
    if P:
        for k in PRIV_KEYS:
            ref = next(s["p_" + k] for s in samples if "p_tok_id" in s)
            out["p_" + k] = np.zeros((B, P) + ref.shape[1:], np.float32 if ref.dtype.kind == "f" else np.int64)
        out["p_mask"] = np.zeros((B, P), bool)
        for i, s in enumerate(samples):
            if "p_tok_id" in s:
                m = len(s["p_tok_id"])
                for k in PRIV_KEYS:
                    out["p_" + k][i, :m] = s["p_" + k]
                out["p_mask"][i, :m] = True
    return out


def to_card(x: np.ndarray, device: torch.device) -> torch.Tensor:
    """Without waiting: a copy from ordinary memory lets the card finish all it was given first (three a piece: an update 2.3 -> 2.0 s, 12-24)."""
    x = torch.as_tensor(x)
    return x.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else x


class Flat:
    """A rollout's observations on the device, from rollout_worker.flatten() of each hand-over: batch(ids) is collate() of
    those observations, made there by indexing. ~32 KB an observation (the wide arrays are filled in here): 2 GB of GPU
    memory for 65,536. Instead of the table tok_stat (four fifths empty places, whose gradient took a tenth of an update)
    a batch has its entries as lists: stat_at (row * tokens + token), stat_id, stat_val."""

    def __init__(self, parts: list[dict], device="cpu"):
        cat = lambda k: np.concatenate([p[k] for p in parts])
        up = lambda x: torch.from_numpy(x).to(device)
        self.n_tok, self.n_cand = cat("n_tok"), cat("n_cand")
        self.explore = up(cat("explore"))
        self.count, self.first, self.f = {}, {}, {}
        for name, n in (("tok", self.n_tok), ("cand", self.n_cand)):
            self.count[name] = up(n.astype(np.int64))
            self.first[name] = self.count[name].cumsum(0) - self.count[name]
        for k in FLAT:  # one entry more than there are, the last (also below): what padding reads
            x = up(cat(k))
            self.f[k] = torch.cat([x, x.new_full((1, *x.shape[1:]), -1 if k in ("cand_src", "cand_tgt") else 0)])
        start = np.cumsum([0] + [len(p["tok_type"]) for p in parts])  # each hand-over's first token
        places = lambda k, width: np.concatenate([p[k + "_at"].astype(np.int64) + t * width for p, t in zip(parts, start)])
        for k, width in NUMS.items():
            val = up(cat(k + "_val"))
            wide = torch.zeros(int(start[-1] + 1) * width, dtype=val.dtype, device=device)
            wide[up(places(k, width))] = val
            self.f[k] = wide.view(-1, width)
        tok = places("tok_stat", 2 * STAT_SLOTS) // (2 * STAT_SLOTS)  # the token of each stat, ascending
        self.stat = up(tok), up(cat("tok_stat_id")), up(cat("tok_stat_val"))
        self.n_stat = np.diff(np.searchsorted(tok, np.cumsum(self.n_tok, dtype=np.int64)), prepend=0)
        self.count["stat"] = up(self.n_stat.astype(np.int64))
        self.first["stat"] = self.count["stat"].cumsum(0) - self.count["stat"]
        self.n_priv, given = None, [p for p in parts if "n_priv" in p]
        if given:
            self.n_priv = np.concatenate([p.get("n_priv", np.zeros(len(p["n_tok"]), np.int32)) for p in parts])
            self.count["p"] = up(self.n_priv.astype(np.int64))
            self.first["p"] = self.count["p"].cumsum(0) - self.count["p"]
            for k in PRIV_KEYS:
                x = up(np.concatenate([p["p_" + k] for p in given]))
                self.f["p_" + k] = torch.cat([x, x.new_zeros((1, *x.shape[1:]))])

    def __len__(self) -> int:
        return len(self.n_tok)

    def batch(self, ids: np.ndarray) -> dict[str, torch.Tensor]:
        sel = to_card(ids, self.explore.device)
        out, at = {"explore": self.explore[sel]}, {}
        priv = self.n_priv is not None and self.n_priv[ids].any()
        for name, n in (("tok", self.n_tok), ("cand", self.n_cand), *([("p", self.n_priv)] if priv else [])):
            i = torch.arange(int(n[ids].max()), device=sel.device)
            out[name + "_mask"] = mask = i < self.count[name][sel, None]
            at[name] = torch.where(mask, self.first[name][sel, None] + i, -1)
        for k, x in self.f.items():
            if (name := k.split("_")[0]) in at:
                x = x[at[name]]
                out[k] = x if x.is_floating_point() else x.long()
        n = self.count["stat"][sel]
        row = torch.repeat_interleave(n, output_size=int(self.n_stat[ids].sum()))  # (the size is known here: no wait for the GPU)
        e = torch.arange(len(row), device=sel.device) + (self.first["stat"][sel] - n.cumsum(0) + n)[row]
        tok, i, val = (x[e] for x in self.stat)
        out["stat_at"], out["stat_id"], out["stat_val"] = row * out["tok_id"].shape[1] + tok - self.first["tok"][sel][row], i.long(), val
        return out


def mixed_log_softmax(logits: torch.Tensor, explore: torch.Tensor, eps: float) -> torch.Tensor:
    """Log-probabilities of the acting policy: in rows with explore = 1 a share *eps* of the choice is
    uniform over the legal candidates (logits > -1e8), so a rest-site option never drops to ~0%."""
    lp = torch.log_softmax(logits, -1)
    if eps <= 0:
        return lp
    legal = logits > -1e8
    uni = torch.where(legal, -torch.log(legal.sum(-1, keepdim=True).clamp(min=1).float()), torch.full_like(lp, -1e9))
    mix = torch.logaddexp(lp + float(np.log1p(-eps)), uni + float(np.log(eps)))
    return torch.where(explore[:, None] > 0, mix, lp)


def raised(logits: torch.Tensor, flag: torch.Tensor, keep) -> tuple[torch.Tensor, torch.Tensor]:
    """train_entity --keep: (the logits of the acting policy, the candidates it raised [B, C]). An entities.KEEP_ALIVE option
    (*flag* > 0) the network gives less than *keep* (rollout_worker.least) is played exactly that often, the others share the rest as before."""
    if not keep:
        return logits, torch.zeros_like(flag, dtype=torch.bool)
    floor = to_card(least(keep).astype(np.float32), logits.device)[flag]
    low = torch.softmax(logits, -1) < floor
    rest = torch.logsumexp(logits.masked_fill(low, -1e9), -1, keepdim=True)
    goal = rest + floor.clamp(min=1e-9).log() - torch.log1p(-(floor * low).sum(-1, keepdim=True))
    return torch.where(low, logits + (goal - logits).detach(), logits), low


def spread(b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The model's input from the arrays of GraphedPolicy.inputs(): the wide arrays (entities.NUMS) from their lists.
    Unused list places point one past the end."""
    b, (B, T) = dict(b), b["tok_id"].shape
    for k, width in NUMS.items():
        flat = torch.zeros(B * T * width + 1, device=b["tok_id"].device)
        b[k] = flat.scatter_(0, b.pop(k + "_at"), b.pop(k + "_val"))[:-1].view(B, T, width)
    return b


class GraphedPolicy:
    """The acting model on a few rows at a time, through CUDA graphs: a forward of the teacher took ~2 ms whatever the
    batch (kernel launches, not arithmetic). One graph per padded (rows, tokens, candidates) replays all kernels at once;
    the graphs read the model's parameters in place, so optimizer steps show up. Fill inputs(), then run().
    A graph's input is one block of memory with a page-locked twin on the CPU: one copy there and one back (until
    12-22 thirteen, the large ones each waiting for the GPU, and 97% zeros: entities.NUMS)."""

    T_BUCKETS = (32, 48, 64, 80, 96, 128, 192, 256, 384, 512)
    C_BUCKETS = (16, 32, 64, 128, 256)
    ROWS = (4, 8, 12, 16, 24, 32, 44)

    def __init__(self, model: nn.Module, max_batch: int):
        self.model, self.B = model, max_batch
        self.dev = next(model.parameters()).device
        self.graphs: dict[tuple[int, int, int], dict] = {}  # (rows, tokens, candidates) -> graph and its buffers
        self.pool = None
        self.broken = self.dev.type != "cuda"

    def bucket(self, T: int, C: int) -> tuple[int, int]:
        """The padded (tokens, candidates) shape inputs() wants for observations of up to T tokens, C candidates."""
        return next(t for t in self.T_BUCKETS if t >= T), next(c for c in self.C_BUCKETS if c >= C)

    @staticmethod
    def room(n: int, *filled: int) -> int:
        """Tokens per row that n rows need for lists of that many entries."""
        return -(-max(filled) // (n * NUMS_ROOM))

    @staticmethod
    def _blank(B: int, T: int, C: int) -> dict[str, torch.Tensor]:
        """collate()'s arrays without an observation, the wide ones as lists."""
        b = collate([], "cpu", (B, T, C))
        for k, width in NUMS.items():
            del b[k]
            b[k + "_at"], b[k + "_val"] = torch.full((B * T * NUMS_ROOM,), B * T * width), torch.zeros(B * T * NUMS_ROOM)
        return b

    @staticmethod
    def _block(like: dict[str, torch.Tensor], **kw) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """One block of memory, and tensors of these shapes in it side by side."""
        ends = np.cumsum([0] + [-(-v.nbytes // 64) * 64 for v in like.values()]).tolist()
        block = torch.zeros(ends[-1], dtype=torch.uint8, **kw)
        return block, {k: block[o:o + v.nbytes].view(v.dtype).view(v.shape) for o, (k, v) in zip(ends, like.items())}

    @torch.inference_mode()
    def _capture(self, tb: int, cb: int, nb: int) -> dict:
        blank = self._blank(nb, tb, cb)
        pinned, host = self._block(blank, pin_memory=True)
        block, static = self._block(blank, device=self.dev)
        for k, v in blank.items():
            host[k].copy_(v)
        block.copy_(pinned)

        def forward():
            logits, value = self.model(spread(static))
            return torch.cat([value.float()[:, None], logits.float()], 1)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # warm-up outside the graph (allocations, kernel selection)
            for _ in range(2):
                forward()
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        # thread_local: the learner may run CUDA work in another thread meanwhile (train_entity --overlap)
        with torch.cuda.graph(g, pool=self.pool, stream=side, capture_error_mode="thread_local"):
            out = forward()
        self.pool = g.pool()
        return {"graph": g, "pinned": pinned, "block": block, "x": {k: v.numpy() for k, v in host.items()},
                "out": out, "back": torch.zeros(out.shape, pin_memory=True)}

    def inputs(self, n: int, tb: int, cb: int) -> dict[str, np.ndarray]:
        """The arrays run() reads: put n rows into them (rollout_worker.take). They come in the smallest graph of ROWS that
        holds n rows: a forward of 48 tokens took 0.7 ms for 4 rows, 0.85 for 8, 1.1 for 16 and 1.85 for 40 (12-18).
        A graph's other rows keep what an earlier call left there; their outputs are not returned."""
        if self.model.training:
            raise RuntimeError("GraphedPolicy needs model.eval(): the graphs were recorded in eval mode")
        nb = next((r for r in self.ROWS if n <= r < self.B), self.B)
        g = None
        if not self.broken and n <= self.B:
            g = self.graphs.get((nb, tb, cb))
            if g is None:
                try:
                    g = self.graphs[nb, tb, cb] = self._capture(tb, cb, nb)
                except RuntimeError:  # ponytail: no graphs on this setup -> plain forward from now on
                    self.broken = True
        self.now = g or {"x": {k: v.numpy() for k, v in self._blank(n, tb, cb).items()}}
        return self.now["x"]

    @torch.inference_mode()
    def run(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(logits, value) of the n rows in inputs(), on the CPU; good until the next run()."""
        g = self.now
        if "graph" not in g:
            logits, value = self.model(spread({k: torch.as_tensor(v, device=self.dev) for k, v in g["x"].items()}))
            return logits[:n].float().cpu(), value[:n].float().cpu()
        g["block"].copy_(g["pinned"], non_blocking=True)
        g["graph"].replay()
        g["back"].copy_(g["out"], non_blocking=True)
        torch.cuda.current_stream().synchronize()
        return g["back"][:n, 1:], g["back"][:n, 0]

    def __call__(self, samples: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
        n, T, C = len(samples), max(len(s["tok_type"]) for s in samples), max(len(s["cand_kind"]) for s in samples)
        if n > self.B or T > self.T_BUCKETS[-1] or C > self.C_BUCKETS[-1]:
            with torch.inference_mode():
                return self.model(collate(samples, self.dev))
        b = collate(samples, "cpu", (n, *self.bucket(T, C)))
        tb, cb = self.bucket(max(T, self.room(n, *(int(b[k].count_nonzero()) for k in NUMS))), C)
        b, x = collate(samples, "cpu", (n, tb, cb)), self.inputs(n, tb, cb)
        for k, v in b.items():
            if k in NUMS:
                flat = v.numpy().ravel()
                at = np.flatnonzero(flat)
                x[k + "_at"][:len(at)], x[k + "_val"][:len(at)] = at, flat[at]
                x[k + "_at"][len(at):] = x["tok_mask"].size * NUMS[k]
            elif k in x:  # not the p_ tokens (privileged critic): the actor plays and values without them
                x[k][:n] = v
        logits, value = self.run(n)
        return logits[:, :C].to(self.dev, copy=True), value.to(self.dev, copy=True)
