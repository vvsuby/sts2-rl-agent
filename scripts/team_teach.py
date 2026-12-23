"""One network learns to play as a team does (the mean of several networks' log-probabilities, train_entity.Team). In AlphaDefect's
log (entries 272, 273) 16 snapshots together won 3 points more than one of them, and one network taught by them kept that.

    python scripts/search_teach.py collect PUPIL.pt DATA SECONDS --saves runs/<run>/boss_saves --share Outside=0 --keep 1 --boss 0.3 --commit 0.25 [--greedy]
    python scripts/team_teach.py PUPIL.pt "a.pt+b.pt" DATA OUT.pt [--lr 1e-4] [--epochs 8]

The pupil plays (its own mistakes lead where the team never goes), the team says what it would have done and what it expects.
Every twentieth run is kept out of the lessons and only checked.
"""
import argparse
import contextlib
import glob
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "scripts")]
from sts2_env.game.entity_model import Flat, in_fight  # noqa: E402
from train_entity import chunks, half_precision, load, save  # noqa: E402


@torch.no_grad()
def goals(team, obs, dev, amp):
    """At every decision: the team's log-probabilities and value, whether it is a fight."""
    n = len(obs)
    want, value, fight = torch.full((n, 1), -1e9, device=dev), torch.zeros(n, device=dev), torch.zeros(n, dtype=torch.bool, device=dev)
    for ids in chunks(np.arange(n), obs.n_tok):
        b, sel = obs.batch(ids), torch.as_tensor(ids, device=dev)
        with amp:
            logits, v = team(b)
        if logits.shape[1] > want.shape[1]:
            want = torch.nn.functional.pad(want, (0, logits.shape[1] - want.shape[1]), value=-1e9)
        want[sel, :logits.shape[1]] = logits.float().clamp(min=-1e9)
        value[sel], fight[sel] = v.float(), in_fight(b)
    return want, value, fight


def lesson(model, obs, goal, ids, dev):
    """KL(team | pupil), squared difference of their values, same first choice; one each per decision."""
    b, sel = obs.batch(ids), torch.as_tensor(ids, device=dev)
    logits, v = model(b)[:2]
    lp, want = torch.log_softmax(logits.float(), -1), goal[0][sel, :logits.shape[1]]
    kl = torch.where(b["cand_mask"], want.exp() * (want - lp), 0.0).sum(-1)
    return kl, (v.float() - goal[1][sel]) ** 2, (lp.argmax(-1) == want.argmax(-1)).float()


def main(a) -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = half_precision(dev) if dev == "cuda" else contextlib.nullcontext()
    model, rng = load(a.pupil, dev).eval(), np.random.default_rng(0)
    runs = [{k: v for k, v in np.load(f).items() if k not in ("top", "score", "noise", "value", "where")} 
            for d in a.data.split(",") for f in sorted(glob.glob(os.path.join(d, "*.npz")))]
    held, groups = Flat(runs[::20], dev), [[]]
    for i in rng.permutation([i for i in range(len(runs)) if i % 20]):  # 65,536 decisions take 2 GB on the GPU
        groups[-1].append(runs[i])
        if sum(len(r["n_tok"]) for r in groups[-1]) >= 65536:
            groups.append([])
    groups = [g for g in groups if g]
    team = load(a.team, dev).eval()
    goal_held, goal = goals(team, held, dev, amp), [goals(team, Flat(g, dev), dev, amp) for g in groups]
    del team
    sizes = [len(g[1]) for g in goal]
    print(f"{len(runs)} runs, {sum(sizes):,} decisions to learn from in {len(groups)} groups, {len(held):,} to check on", flush=True)

    @torch.no_grad()
    def check(done):
        model.eval()
        kl, dv, same = (torch.cat(x) for x in zip(*(lesson(model, held, goal_held, ids, dev) for ids in chunks(np.arange(len(held)), held.n_tok))))
        f = goal_held[2]
        print(f"  {done:4.0%}: KL to the team {float(kl.mean()):.4f}, same first choice {float(same.mean()):.1%} (fights {float(same[f].mean()):.1%}, outside "
              f"{float(same[~f].mean()):.1%}), values {float(dv.mean()) ** 0.5:.3f} apart", flush=True)
        model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    check(0.0)
    pieces = [max(1, round(n / a.minibatch)) for n in sizes]
    step, steps, t = 0, a.epochs * sum(pieces), time.time()
    for _ in range(a.epochs):
        for j in rng.permutation(len(groups)):
            obs = Flat(groups[j], dev)
            for mb in np.array_split(rng.permutation(len(obs)), pieces[j]):
                for g in opt.param_groups:  # up in the first 5%, then down to 0
                    g["lr"] = a.lr * min(1.0, 20 * step / steps + 0.05) * (1 - step / steps)
                opt.zero_grad()
                for ids in chunks(mb, obs.n_tok):
                    with amp:
                        kl, dv, _ = lesson(model, obs, goal[j], ids, dev)
                        loss = (kl + a.vf_coef * dv).sum() / len(mb)
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                step += 1
        check(step / steps)
    save(model.eval(), a.out, taught_from=a.pupil, team=a.team)
    print(f"saved {a.out} after {time.time() - t:.0f} s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pupil")
    p.add_argument("team")
    p.add_argument("data", help="folders of search_teach.py collect, comma separated")
    p.add_argument("out")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--vf-coef", type=float, default=0.25)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--minibatch", type=int, default=2048)
    main(p.parse_args())
