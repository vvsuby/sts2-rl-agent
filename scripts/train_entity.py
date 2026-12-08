"""Train and test the token policy (sts2_env/game/entity_model.py) on the real game.

    bc     behaviour cloning from replay samples (scripts/replay_dataset.py)
           python scripts/train_entity.py bc --data data/bc_human.pt --size student --out runs/bc.pt
    eval   play full runs on the engine and report floors / wins
           python scripts/train_entity.py eval --ckpt runs/bc.pt --episodes 20 --ascension 10
    ppo    PPO on the engine from a checkpoint, optionally anchored to it by a KL term
           python scripts/train_entity.py ppo --init runs/bc.pt --out runs/ppo --envs 16 --steps 2e6
    distill  a (small) student imitates a teacher's action probabilities and values on the
           states the student itself reaches (DAgger-style), so it trains on a 3060 / 4060
           python scripts/train_entity.py distill --teacher runs/ppo/last.pt --size student --out runs/distill

Engine workers run in separate processes; the learner batches whichever workers are
ready (asynchronous collection), so slow decisions do not stall fast ones.
"""

from __future__ import annotations

import argparse
import time
import zlib
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from sts2_env.game.entity_model import EntityPolicy, SIZES, collate, n_params


def save(model: EntityPolicy, path: str, **meta) -> None:
    torch.save({"config": model.config, "state": model.state_dict(), "meta": meta}, path)


def load(path: str, device="cpu") -> EntityPolicy:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = EntityPolicy(**ck["config"]).to(device)
    m.load_state_dict(ck["state"])
    return m


def _val_split(name: str) -> bool:
    return zlib.crc32(name.encode()) % 10 == 0


def bc(a) -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = torch.load(a.data, weights_only=False)
    train = [s for s in data if not _val_split(s["replay"])]
    val = [s for s in data if _val_split(s["replay"])]
    model = (load(a.init, dev) if a.init else EntityPolicy(**SIZES[a.size]).to(dev))
    print(f"{len(train)} train / {len(val)} val samples, {n_params(model):,} parameters, {dev}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    rng = np.random.default_rng(0)
    best = -1.0
    for epoch in range(a.epochs):
        model.train()
        order = rng.permutation(len(train))
        tot = 0.0
        for i in range(0, len(order), a.batch):
            chunk = [train[j] for j in order[i:i + a.batch]]
            b = collate(chunk, dev)
            logits, _ = model(b)
            loss = F.cross_entropy(logits, torch.as_tensor([s["label"] for s in chunk], device=dev))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(chunk)
        acc, by = accuracy(model, val, dev)
        print(f"epoch {epoch + 1}: train loss {tot / len(train):.3f}, val acc {acc:.3f} "
              + " ".join(f"{k}={v:.2f}" for k, v in sorted(by.items())), flush=True)
        if acc > best:
            best = acc
            save(model, a.out, val_acc=acc, epoch=epoch + 1, data=a.data)
    print(f"best val acc {best:.3f} -> {a.out}")


@torch.no_grad()
def accuracy(model, data, dev) -> tuple[float, dict]:
    model.eval()
    hit, by_n, by_hit = 0, Counter(), Counter()
    for i in range(0, len(data), 512):
        chunk = data[i:i + 512]
        logits, _ = model(collate(chunk, dev))
        pred = logits.argmax(-1).tolist()
        for s, p in zip(chunk, pred):
            ok = p == s["label"]
            hit += ok
            by_n[s.get("decision")] += 1
            by_hit[s.get("decision")] += ok
    return hit / max(len(data), 1), {k: by_hit[k] / by_n[k] for k in by_n}


@torch.no_grad()
def play(model, env, seed: int, greedy: bool = True) -> dict:
    """One run; returns the final info."""
    dev = next(model.parameters()).device
    env.reset(seed=seed)
    while True:
        e = env.entities()
        if len(e["cand_action"]) == 0:
            action = int(np.flatnonzero(env.action_masks())[0])
        else:
            logits, _ = model(collate([e], dev))
            k = int(logits[0].argmax()) if greedy else int(torch.distributions.Categorical(logits=logits[0]).sample())
            action = int(e["cand_action"][k])
        _, _, term, trunc, info = env.step(action)
        if term or trunc:
            return info


def evaluate(a) -> None:
    from sts2_env.game.env import STS2GameEnv
    model = load(a.ckpt)
    env = STS2GameEnv(character_id=a.character, ascension_level=a.ascension, max_acts=a.acts)
    floors, wins, errors = [], 0, 0
    t0 = time.time()
    for ep in range(a.episodes):
        info = play(model, env, a.seed + ep, greedy=not a.sample)
        floors.append(info["floor"])
        wins += bool(info["player_won"])
        errors += bool(info["engine_error"])
        print(f"run {ep}: floor {info['floor']} {'WIN' if info['player_won'] else ''} "
              f"{info['engine_error'] or ''}", flush=True)
    env.close()
    print(f"{a.episodes} runs: win {wins / a.episodes:.1%}, mean floor {np.mean(floors):.2f}, "
          f"engine errors {errors}, {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- collection

def _worker(conn, env_kwargs: dict, seed: int) -> None:
    import logging
    logging.disable(logging.WARNING)
    from sts2_env.game.env import STS2GameEnv
    env = STS2GameEnv(**env_kwargs)
    rng = np.random.default_rng(seed)

    def fresh():
        env.reset(seed=int(rng.integers(1 << 30)))
        return 0.0

    def observe(reward):
        # Decisions with no candidate (nothing mapped) are stepped with the env's default.
        done, ep = False, None
        e = env.entities()
        while len(e["cand_action"]) == 0:
            _, r, term, trunc, info = env.step(int(np.flatnonzero(env.action_masks())[0]))
            reward += r
            if term or trunc:
                return e, reward, True, info
            e = env.entities()
        return e, reward, done, ep

    fresh()
    conn.send(observe(0.0))
    while True:
        a = conn.recv()
        if a is None:
            env.close()
            return
        _, r, term, trunc, info = env.step(int(a))
        if term or trunc:
            fresh()
            e, _, _, _ = observe(0.0)
            conn.send((e, r, True, {k: info[k] for k in ("floor", "player_won", "engine_error", "act")}))
        else:
            conn.send(observe(r))


class Collector:
    """N engine workers; collect(n) plays n decisions with *policy* and returns per-worker trajectories."""

    def __init__(self, n: int, env_kwargs: dict, seed: int = 0):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for i in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, env_kwargs, seed * 1000 + i), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        self.obs = {i: c.recv()[0] for i, c in enumerate(self.conns)}  # obs waiting for an action
        self.episodes: list[dict] = []

    @torch.no_grad()
    def collect(self, policy, n_steps: int, greedy: bool = False) -> dict[int, list[dict]]:
        from multiprocessing.connection import wait
        dev = next(policy.parameters()).device
        trajs: dict[int, list[dict]] = {i: [] for i in range(len(self.conns))}
        busy: set[int] = set()
        sent = 0
        while True:
            ready = [i for i in self.obs if i not in busy]
            if ready and sent < n_steps:
                logits, value = policy(collate([self.obs[i] for i in ready], dev))
                dist = torch.distributions.Categorical(logits=logits)
                k = logits.argmax(-1) if greedy else dist.sample()
                logp = dist.log_prob(k)
                for j, i in enumerate(ready):
                    o = self.obs[i]
                    kk = int(k[j])
                    trajs[i].append({"obs": o, "k": kk, "logp": float(logp[j]), "value": float(value[j])})
                    self.conns[i].send(int(o["cand_action"][kk]))
                    busy.add(i)
                sent += len(ready)
            if not busy:
                break
            for c in wait([self.conns[i] for i in busy]):
                i = self.conns.index(c)
                o, r, done, ep = c.recv()
                busy.discard(i)
                trajs[i][-1]["reward"], trajs[i][-1]["done"] = r, done
                self.obs[i] = o
                if ep:
                    self.episodes.append(ep)
        return trajs

    def close(self) -> None:
        for c in self.conns:
            c.send(None)
        for p in self.procs:
            p.join(timeout=30)


def _gae(trajs, last_values, gamma, lam):
    """Flatten trajectories with advantages and returns."""
    out = []
    for i, tr in trajs.items():
        adv, nxt = 0.0, last_values[i]
        for t in reversed(tr):
            nonterm = 0.0 if t["done"] else 1.0
            delta = t["reward"] + gamma * nxt * nonterm - t["value"]
            adv = delta + gamma * lam * nonterm * adv
            t["adv"], t["ret"] = adv, adv + t["value"]
            nxt = t["value"]
        out += tr
    return out


def _env_kwargs(a) -> dict:
    return dict(character_id=a.character, ascension_level=a.ascension, max_acts=a.acts,
                reward_shaping=a.shaping, prefetch_reset=True)


def ppo(a) -> None:
    import json
    import os
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    model = load(a.init, dev) if a.init else EntityPolicy(**SIZES[a.size]).to(dev)
    anchor = load(a.init, dev).eval() if a.init and a.anchor_coef > 0 else None
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    col = Collector(a.envs, _env_kwargs(a), a.seed)
    log = open(os.path.join(a.out, "log.jsonl"), "a", encoding="utf-8")
    done_steps, t0, upd = 0, time.time(), 0
    print(f"PPO {n_params(model):,} parameters, {a.envs} engines, {dev}", flush=True)
    try:
        while done_steps < a.steps:
            model.eval()
            trajs = col.collect(model, a.rollout)
            with torch.no_grad():
                idx = list(col.obs)
                _, v = model(collate([col.obs[i] for i in idx], dev))
                last = dict(zip(idx, v.tolist()))
            data = _gae(trajs, last, a.gamma, a.lam)
            done_steps += len(data)
            stats = _ppo_update(model, opt, data, a, dev, anchor)
            upd += 1
            eps = col.episodes[-200:]
            row = {"update": upd, "steps": done_steps, "sps": done_steps / (time.time() - t0),
                   "episodes": len(col.episodes),
                   "win": float(np.mean([e["player_won"] for e in eps])) if eps else None,
                   "floor": float(np.mean([e["floor"] for e in eps])) if eps else None, **stats}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
            save(model, os.path.join(a.out, "last.pt"), steps=done_steps)
            if upd % a.save_every == 0:
                save(model, os.path.join(a.out, f"ppo_{done_steps}.pt"), steps=done_steps)
    finally:
        col.close()


def _ppo_update(model, opt, data, a, dev, anchor) -> dict:
    model.train()
    adv = torch.tensor([t["adv"] for t in data])
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    out = Counter()
    n = 0
    for _ in range(a.epochs):
        order = np.random.permutation(len(data))
        for s in range(0, len(order), a.minibatch):
            ids = order[s:s + a.minibatch]
            mb = [data[j] for j in ids]
            b = collate([t["obs"] for t in mb], dev)
            logits, value = model(b)
            logp_all = torch.log_softmax(logits, -1)
            k = torch.tensor([t["k"] for t in mb], device=dev)
            logp = logp_all.gather(1, k[:, None]).squeeze(1)
            ratio = torch.exp(logp - torch.tensor([t["logp"] for t in mb], device=dev))
            A = adv[ids].to(dev)
            pg = -torch.min(ratio * A, ratio.clamp(1 - a.clip, 1 + a.clip) * A).mean()
            vf = F.mse_loss(value, torch.tensor([t["ret"] for t in mb], device=dev))
            p = logp_all.exp()
            ent = -torch.where(b["cand_mask"], p * logp_all, torch.zeros_like(p)).sum(-1).mean()
            loss = pg + a.vf_coef * vf - a.ent_coef * ent
            if anchor is not None:
                with torch.no_grad():
                    ref = torch.log_softmax(anchor(b)[0], -1)
                kl = torch.where(b["cand_mask"], ref.exp() * (ref - logp_all), torch.zeros_like(p)).sum(-1).mean()
                loss = loss + a.anchor_coef * kl
                out["kl_anchor"] += kl.item()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            out["pg"] += pg.item()
            out["vf"] += vf.item()
            out["ent"] += ent.item()
            n += 1
    return {k: v / n for k, v in out.items()}


def distill(a) -> None:
    import json
    import os
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    teacher = load(a.teacher, dev).eval()
    student = load(a.init, dev) if a.init else EntityPolicy(**SIZES[a.size]).to(dev)
    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=0.01)
    col = Collector(a.envs, _env_kwargs(a), a.seed)
    log = open(os.path.join(a.out, "log.jsonl"), "a", encoding="utf-8")
    print(f"distill {n_params(teacher):,} -> {n_params(student):,} parameters, {a.envs} engines", flush=True)
    done_steps, t0, upd = 0, time.time(), 0
    try:
        while done_steps < a.steps:
            # The teacher acts at first (beta) and hands over to the student (DAgger).
            beta = max(0.0, 1.0 - done_steps / max(a.handover, 1))
            actor = teacher if np.random.rand() < beta else student.eval()
            trajs = col.collect(actor, a.rollout)
            obs = [t["obs"] for tr in trajs.values() for t in tr]
            done_steps += len(obs)
            student.train()
            tot, n = Counter(), 0
            for _ in range(a.epochs):
                order = np.random.permutation(len(obs))
                for s in range(0, len(order), a.minibatch):
                    b = collate([obs[j] for j in order[s:s + a.minibatch]], dev)
                    with torch.no_grad():
                        tl, tv = teacher(b)
                        tp = torch.softmax(tl / a.temperature, -1)
                    sl, sv = student(b)
                    slp = torch.log_softmax(sl / a.temperature, -1)
                    kl = torch.where(b["cand_mask"], tp * (torch.log(tp + 1e-12) - slp), torch.zeros_like(tp)).sum(-1).mean()
                    vf = F.mse_loss(sv, tv)
                    loss = kl + a.vf_coef * vf
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                    opt.step()
                    tot["kl"] += kl.item()
                    tot["vf"] += vf.item()
                    n += 1
            upd += 1
            eps = col.episodes[-200:]
            row = {"update": upd, "steps": done_steps, "beta": beta, "sps": done_steps / (time.time() - t0),
                   "win": float(np.mean([e["player_won"] for e in eps])) if eps else None,
                   "floor": float(np.mean([e["floor"] for e in eps])) if eps else None,
                   **{k: v / n for k, v in tot.items()}}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
            save(student, os.path.join(a.out, "last.pt"), steps=done_steps, teacher=a.teacher)
    finally:
        col.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("bc")
    p.add_argument("--data", required=True)
    p.add_argument("--size", default="student", choices=sorted(SIZES))
    p.add_argument("--init", help="start from this checkpoint")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p = sub.add_parser("eval")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--character", default="Ironclad")
    p.add_argument("--ascension", type=int, default=10)
    p.add_argument("--acts", type=int, default=3)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--sample", action="store_true", help="sample instead of argmax")
    for name in ("ppo", "distill"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True, help="run folder")
        p.add_argument("--size", default="student" if name == "distill" else "teacher", choices=sorted(SIZES))
        p.add_argument("--init", help="start from this checkpoint")
        p.add_argument("--character", default="Ironclad")
        p.add_argument("--ascension", type=int, default=10)
        p.add_argument("--acts", type=int, default=3)
        p.add_argument("--shaping", action="store_true", help="env reward shaping (floors, HP)")
        p.add_argument("--envs", type=int, default=16)
        p.add_argument("--steps", type=float, default=1e6)
        p.add_argument("--rollout", type=int, default=4096)
        p.add_argument("--epochs", type=int, default=3)
        p.add_argument("--minibatch", type=int, default=512)
        p.add_argument("--vf-coef", type=float, default=0.5)
        p.add_argument("--seed", type=int, default=0)
        if name == "ppo":
            p.add_argument("--lr", type=float, default=1e-4)
            p.add_argument("--gamma", type=float, default=0.999)
            p.add_argument("--lam", type=float, default=0.95)
            p.add_argument("--clip", type=float, default=0.2)
            p.add_argument("--ent-coef", type=float, default=0.01)
            p.add_argument("--anchor-coef", type=float, default=0.0, help="KL to the --init policy")
            p.add_argument("--save-every", type=int, default=50)
        else:
            p.add_argument("--teacher", required=True)
            p.add_argument("--lr", type=float, default=3e-4)
            p.add_argument("--temperature", type=float, default=1.0)
            p.add_argument("--handover", type=float, default=2e5, help="steps until the student acts alone")
    a = ap.parse_args()
    if hasattr(a, "steps"):
        a.steps = int(a.steps)
    {"bc": bc, "eval": evaluate, "ppo": ppo, "distill": distill}[a.mode](a)


if __name__ == "__main__":
    main()
