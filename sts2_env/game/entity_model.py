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

from sts2_env.game.entities import (CAND_DIM, ID2_VOCAB, KEEP_ALIVE, KINDS, NUM3, NUM_DIM, PRIV_KEYS, PRIV_MAX, STAT_SLOTS,
                                    STAT_VOCAB, TYPES, VOCAB)

SIZES = {
    "student": dict(d=128, layers=4, heads=4),   # ~1.3M parameters: trains on an RTX 3060 / 4060
    "teacher": dict(d=256, layers=6, heads=8),   # ~6M parameters: the RTX 4080 run
}
MAX_SLOT = 8


class EntityPolicy(nn.Module):
    def __init__(self, d: int = 128, layers: int = 4, heads: int = 4, hl_bins: int = 0, hl_range=(-4.0, 12.0),
                 priv: bool = False):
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
        if self.priv:  # a plain critic's checkpoint: the privileged layers keep their start (a zero residual)
            for k, v in super().state_dict().items():
                if k.startswith("priv_"):
                    state.setdefault(k, v)
        return super().load_state_dict(state, strict, **kw)

    def _embed(self, b: dict[str, torch.Tensor], p: str = "") -> torch.Tensor:
        """Token vectors [B, T, d] of the arrays b[p + "tok_..."]; the p_ tokens (privileged) have no slot."""
        B, T = b[p + "tok_id"].shape
        stats = self.stat_emb(b[p + "tok_stat"].reshape(B * T, -1), per_sample_weights=b[p + "tok_stat_val"].reshape(B * T, -1))
        slot = 0 if p else self.slot_emb(b["tok_slot"].clamp(max=MAX_SLOT - 1))
        return (self.id_emb(b[p + "tok_id"]) + self.id_emb2(b[p + "tok_id2"]) + self.type_emb(b[p + "tok_type"])
                + slot + self.num(b[p + "tok_num"]) + self.num3(b[p + "tok_num3"]) + stats.reshape(B, T, -1))

    def forward(self, b: dict[str, torch.Tensor], aux: bool = False, dist: bool = False, plain: bool = False):
        """(logits [B, C], -1e9 on padding so masked terms stay finite in gradients, value [B]);
        with aux, also the boss logit [B]; with dist, the value logits [B, hl_bins] (None without HL); with plain,
        last the value and value logits of the plain critic (without the p_ tokens; the actor's value)."""
        x = self._embed(b)
        B = x.shape[0]
        h = self.norm(self.enc(x, src_key_padding_mask=~b["tok_mask"]))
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
        logits = (self.score(feats).squeeze(-1) + self.alive_bias[b["cand_flag"]]).masked_fill(~b["cand_mask"], -1e9)
        combat = (b["cand_mask"] & (b["cand_kind"] <= 1)).any(-1)

        def heads(x):  # (value [B], value logits [B, hl_bins] or None)
            if self.hl_bins:  # in float32: the logits of a converted scalar head are large (hl_from_scalar)
                with torch.autocast(x.device.type, enabled=False):
                    xf = x.float()
                    vl = torch.where(combat[:, None], self.value(xf), self.value_ooc(xf))
                    return torch.softmax(vl, -1) @ self.hl_centers, vl
            return torch.where(combat, self.value(x).squeeze(-1), self.value_ooc(x).squeeze(-1)), None

        gv = g
        if self.priv and "p_mask" in b:  # the critic's input only: logits and the boss head read g
            n = b["p_mask"].shape[1]
            keys = torch.cat([self.priv_pos.weight[:1].expand(B, 1, -1), self._embed(b, "p_") + self.priv_pos.weight[1:n + 1]], 1)
            ignore = torch.cat([torch.zeros_like(b["p_mask"][:, :1]), ~b["p_mask"]], 1)
            att = self.priv_attn(g.unsqueeze(1), keys, keys, key_padding_mask=ignore, need_weights=False)[0].squeeze(1)
            gv = g + b["p_mask"].any(-1, keepdim=True) * self.priv_out(torch.cat([g, att], -1))
        value, vl = heads(gv)
        out = (logits, value) + ((self.boss_head(g).squeeze(-1),) if aux else ())
        out = out + (vl,) if dist else out
        return out + heads(g) if plain else out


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
    P = max((len(s["p_tok_id"]) for s in samples if "p_tok_id" in s), default=0)
    if P:  # the privileged critic's draw order (entities.PRIV_MAX); p_mask False = no card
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
    return {k: torch.as_tensor(v, device=device) for k, v in out.items()}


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


class GraphedPolicy:
    """Inference on a few samples at a time through CUDA graphs. A forward of the teacher took ~2 ms
    whatever the batch (kernel launches, not arithmetic) and the collector called it ~2,500 times per
    12k steps: 82% of the main process. One graph per padded (tokens, candidates) bucket replays all
    kernels at once; the graphs read the model's parameters in place, so optimizer steps show up."""

    T_BUCKETS = (32, 48, 64, 80, 96, 128, 192, 256, 384, 512)
    C_BUCKETS = (16, 32, 64, 128, 256)
    ROWS = (4, 8, 12, 16, 24)

    def __init__(self, model: nn.Module, max_batch: int):
        self.model, self.B = model, max_batch
        self.graphs: dict[tuple[int, int, int], dict] = {}  # (rows, tokens, candidates) -> graph and its buffers
        self.pool = None
        self.broken = False

    def _capture(self, tb: int, cb: int, dev, nb: int) -> dict:
        static = collate([], dev, (nb, tb, cb))
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):  # warm-up outside the graph (allocations, kernel selection)
                self.model(static)
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        # thread_local: the learner may run CUDA work in another thread meanwhile (train_entity --overlap)
        with torch.cuda.graph(g, pool=self.pool, capture_error_mode="thread_local"):
            logits, value = self.model(static)
        self.pool = g.pool()
        self.graphs[(nb, tb, cb)] = entry = {"graph": g, "in": static, "logits": logits, "value": value}
        return entry

    @torch.inference_mode()
    def __call__(self, samples: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
        dev = next(self.model.parameters()).device
        T = max(len(s["tok_type"]) for s in samples)
        C = max(len(s["cand_kind"]) for s in samples)
        tb = next((t for t in self.T_BUCKETS if t >= T), None)
        cb = next((c for c in self.C_BUCKETS if c >= C), None)
        if self.broken or dev.type != "cuda" or tb is None or cb is None or len(samples) > self.B:
            return self.model(collate(samples, dev))
        g = self._graph(tb, cb, dev)
        if g is None:
            return self.model(collate(samples, dev))
        for k, v in collate(samples, "cpu", (self.B, tb, cb)).items():
            if k in g["in"]:  # not the p_ tokens (privileged critic): the actor plays and values without them
                g["in"][k].copy_(v)
        g["graph"].replay()
        n = len(samples)
        return g["logits"][:n, :C].clone(), g["value"][:n].clone()

    def _graph(self, tb: int, cb: int, dev, nb: int | None = None) -> dict | None:
        if self.model.training:
            raise RuntimeError("GraphedPolicy needs model.eval(): the graphs were recorded in eval mode")
        nb = nb or self.B
        g = self.graphs.get((nb, tb, cb))
        if g is None and not self.broken:
            try:
                g = self._capture(tb, cb, dev, nb)
            except RuntimeError:  # ponytail: no graphs on this setup -> plain forward from now on
                self.broken = True
        return g

    def bucket(self, T: int, C: int) -> tuple[int, int]:
        """The padded (tokens, candidates) shape rows() wants for observations of up to T tokens, C candidates."""
        return next(t for t in self.T_BUCKETS if t >= T), next(c for c in self.C_BUCKETS if c >= C)

    @torch.inference_mode()
    def rows(self, batch: dict[str, np.ndarray], n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """n rows as numpy arrays under collate()'s keys, already padded to a bucket(): (logits, value) on
        the CPU. The graph's other rows keep what an earlier call left there; their outputs are not returned.
        The rows run in the smallest graph of ROWS that holds them: a forward of 48 tokens took 0.7 ms for
        4 rows, 0.85 for 8, 1.1 for 16 and 1.85 for 40 (12-18), and the collector mostly asks for 5-10 rows;
        the one long observation (a map, a shop) used to cost a forward of max_batch rows at its length."""
        dev = next(self.model.parameters()).device
        tb, cb = batch["tok_type"].shape[1], batch["cand_kind"].shape[1]
        nb = next((r for r in self.ROWS if n <= r < self.B), None)
        g = self._graph(tb, cb, dev, nb) if dev.type == "cuda" and n <= self.B else None
        if g is None:
            logits, value = self.model({k: torch.as_tensor(v, device=dev) for k, v in batch.items()})
            return logits.float().cpu(), value.float().cpu()
        for k, v in batch.items():
            g["in"][k][:n].copy_(torch.from_numpy(v))
        g["graph"].replay()
        return g["logits"][:n].float().cpu(), g["value"][:n].float().cpu()
