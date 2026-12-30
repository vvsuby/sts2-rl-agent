"""Teach the network what the mark "goes with the promised card" (entities._partner, env.PARTNERS) means: take it more readily (12-29).

    python scripts/teach_partners.py collect CKPT OUT.pkl [--runs 12] [--push 8] [--cpu]   the network plays --runs promised runs for each card, its choices pushed; the screens with a mark are kept
    python scripts/teach_partners.py fit CKPT SCREENS.pkl OUT.pt [--push 8]                OUT.pt = CKPT with the two rows of the mark taught, nothing else
    python scripts/teach_partners.py apply OUT.pt STATE.pt [STATE.pt ...]                  the two rows into the states a training goes on from (while it is stopped)
    python scripts/teach_partners.py empty CKPT OUT.pt                                     OUT.pt = CKPT with the two rows back at 0, to teach them once more

A promise fetched the card, but what goes with it came no more often than without one (pilot of 12-28, 58,200 runs). The mark's rows are 0 in every checkpoint, so nothing changes until this lesson:
the network with the rows shall choose like the network without them whose score of an option is raised by --push x the mark, and think a run worth as much as before (--hold). Only these rows
learn (they add one direction to the marked card's token), so every choice without a mark, all fights and all runs without a promise stay exactly as they are. How far to follow the mark is then left
to practice. The runs have seeds of the training (10,000,000 and up): never those of an evaluation.
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np

sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "scripts")]
from sts2_env.game.entities import KINDS, PARTNER as ROWS


def pushed(e: dict) -> np.ndarray:
    """The mark of what each option takes (0: none); of a bundle, whose option points at one of its cards only, the best one."""
    mark = np.where(e["tok_stat"][:, 0] == ROWS[0], e["tok_stat_val"][:, 0], 0.0)
    of = lambda at: np.where(at >= 0, mark[at], 0.0)
    out = np.maximum(of(e["cand_src"]), of(e["cand_tgt"]))
    for i in np.flatnonzero(e["cand_kind"] == KINDS.index("select_bundle")):
        out[i] = mark[e["tok_slot"] == e["tok_slot"][e["cand_tgt"][i]]].max()
    return out


def run(jobs, asc, rules, think):
    from sts2_env.game.env import STS2GameEnv
    env = STS2GameEnv(character_id="Ironclad", ascension_level=asc, max_acts=3, reuse_engine=True, flat_obs=False, stall_turns=int(os.environ.get("STS2_STALL", 0)))
    strength = float(os.environ["PARTNER_PUSH"])
    job = next(jobs, None)
    while job is not None:
        following = next(jobs, None)
        seed, card = job.split("|")
        env.reset(options={"run_seed": seed, "next_run_seed": following and following.split("|")[0], "commit": [card]})
        kept = []
        while True:
            e = env.entities()
            if len(e["cand_action"]) == 0:
                action = int(np.flatnonzero(env.action_masks())[0])
            else:
                scores = np.array(think(env, e)[0], np.float64)
                if env._partners:
                    push = pushed(e)
                    if push.any():
                        kept.append(e)
                        scores += strength * push
                action = int(e["cand_action"][int(np.argmax(scores))])
            _, _, term, trunc, info = env.step(action)
            if term or trunc:
                break
        yield {"seed": seed, "card": card, "won": int(info["player_won"]), "error": info["engine_error"] or None, "screens": kept}
        job = following
    env.close()


def collect(a) -> None:
    import eval_rules as er
    from sts2_env.game.env import PARTNERS
    from train_entity import TRAIN_SEED_MIN
    os.environ["OPENBLAS_NUM_THREADS"], os.environ["PARTNER_PUSH"] = "1", str(a.push)
    er.at_home(os.getcwd())
    jobs, t0 = [f"{TRAIN_SEED_MIN + 1000 * i + j}|{c}" for j in range(a.runs) for i, c in enumerate(a.cards.split(",") if a.cards else PARTNERS)], time.time()
    res = list(run(iter(jobs), 10, set(), er.own_model(a.ckpt))) if a.cpu else er.on_gpu(a.ckpt, jobs, 10, set(), 44, run)
    pickle.dump(res, open(a.out, "wb"), 4)
    print(f"{len(res)} runs, {sum(r['won'] for r in res)} won, {sum(bool(r['error']) for r in res)} errors, {sum(len(r['screens']) for r in res)} screens with a mark, {time.time() - t0:.0f} s", flush=True)


def fit(a) -> None:
    import torch
    from sts2_env.game.entities import COMMIT
    from sts2_env.game.entity_model import collate
    from train_entity import load, save
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model, t0 = load(a.ckpt, dev).eval(), time.time()
    table, rows = model.stat_emb.weight, torch.tensor(ROWS, device=dev)
    assert not table[rows].any(), "the rows of the mark are in use in this checkpoint"
    es, part = [], []
    for r in pickle.load(open(a.screens, "rb")):
        es += r["screens"]
        part += [int(r["seed"]) % 1000 % 5 == 0] * len(r["screens"])  # every fifth run only judges
    assert 0 < sum(part) < len(part), "screens to learn from and screens to judge are needed: more --runs"
    for p in model.parameters():
        p.requires_grad_(p is table)

    def batch(at):
        b = collate([es[i] for i in at], dev)
        push = torch.zeros_like(b["cand_num"][..., 0])
        for j, i in enumerate(at):
            m = pushed(es[i])
            push[j, :len(m)] = torch.as_tensor(m, dtype=push.dtype, device=dev)
        return b, push
    order = sorted(range(len(es)), key=lambda i: len(es[i]["tok_type"]))
    made = [batch(order[i:i + 128]) for i in range(0, len(order), 128)]
    judge = [torch.tensor([part[i] for i in order[k:k + 128]], device=dev) for k in range(0, len(order), 128)]
    with torch.no_grad():
        want = [torch.log_softmax(model(b)[0].float() + a.push * push, -1) for b, push in made]
        plain = [(torch.log_softmax(x[0].float(), -1), x[1].float()) for x in (model(b) for b, _ in made)]

    def judged(got):
        """On the screens kept apart: KL from what is wanted, first choices as wanted, a marked option chosen first, how far the value moved."""
        kl = same = mark = n = off = far = 0.0
        for (_, push), w, (g, v), (_, v0), j in zip(made, want, got, plain, judge):
            off, far = off + (v - v0)[j].sum(), far + ((v - v0)[j] ** 2).sum()
            kl += (w.exp() * (w - g))[j].clamp(min=-50).sum()
            same += (w.argmax(-1) == g.argmax(-1))[j].sum()
            mark += (push.gather(1, g.argmax(-1, keepdim=True)) > 0)[j].sum()
            n += j.sum()
        return f"KL {kl / n:.3f}, first choice as wanted {100 * same / n:.1f}%, takes a marked one {100 * mark / n:.1f}%, value {off / n:+.3f} (root mean square {(far / n) ** .5:.3f})"
    print(f"{len(es)} screens, {sum(part)} to judge. Before: {judged(plain)}; wanted: {judged([(w, v) for w, (_, v) in zip(want, plain)])}", flush=True)
    with torch.no_grad():
        table[rows] = model.num3.weight[:, COMMIT] / 2  # the mark of the promised card itself is a start: it says "take me", too
    opt, best = torch.optim.Adam([table], lr=a.lr), None
    for step in range(a.steps):
        i = int(torch.randint(len(made), (1,)))
        (b, _), w, learn = made[i], want[i], ~judge[i]
        x = model(b)
        loss = (w.exp() * (w - torch.log_softmax(x[0].float(), -1)))[learn].sum(-1).mean() + a.hold * ((x[1].float() - plain[i][1])[learn] ** 2).mean()
        opt.zero_grad()
        loss.backward()
        g = torch.zeros_like(table)
        g[rows] = table.grad[rows]
        table.grad = g
        for x in opt.param_groups:
            x["lr"] = a.lr * (1 - step / a.steps)
        opt.step()
        if step % max(1, a.steps // 5) == 0 or step == a.steps - 1:
            with torch.no_grad():
                print(f"step {step}: {judged([(torch.log_softmax(x[0].float(), -1), x[1].float()) for x in (model(b) for b, _ in made)])}, {time.time() - t0:.0f} s", flush=True)
    before = load(a.ckpt, dev).stat_emb.weight
    assert set(torch.nonzero((table != before).any(-1)).ravel().tolist()) <= set(ROWS)  # nothing else moved
    save(model, a.out, taught="partner")
    print("rows' length", table[rows].norm(dim=-1).tolist(), "others' median", float(before[before.any(-1)].norm(dim=-1).median()), flush=True)


def empty(a) -> None:
    import torch
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ck["state"]["stat_emb.weight"][list(ROWS)] = 0.0
    torch.save({k: v for k, v in ck.items() if k != "opt"}, a.out)


def apply(a) -> None:
    import torch
    new = torch.load(a.taught, map_location="cpu", weights_only=False)["state"]["stat_emb.weight"]
    for path in a.states:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        w = ck["state"]["stat_emb.weight"]
        assert not w[list(ROWS)].any(), f"{path}: the rows of the mark are in use"
        w[list(ROWS)] = new[list(ROWS)]
        ck["meta"]["partners"] = True
        torch.save(ck, path + ".new")
        os.replace(path + ".new", path)
        print(path, "steps", ck["meta"].get("steps"), "taught", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("ckpt"), c.add_argument("out"), c.add_argument("--runs", type=int, default=12), c.add_argument("--cards", default=""), c.add_argument("--cpu", action="store_true")
    f = sub.add_parser("fit")
    f.add_argument("ckpt"), f.add_argument("screens"), f.add_argument("out"), f.add_argument("--steps", type=int, default=600), f.add_argument("--lr", type=float, default=3e-3)
    f.add_argument("--hold", type=float, default=10.0, help="weight of the squared change of the value: the lesson is about choices, not about what a run is worth")
    for x in (c, f):
        x.add_argument("--push", type=float, default=8.0, help="how much a mark of 1 raises an option's score (logits)")
    s = sub.add_parser("apply")
    s.add_argument("taught"), s.add_argument("states", nargs="+")
    s = sub.add_parser("empty")
    s.add_argument("ckpt"), s.add_argument("out")
    a = ap.parse_args()
    {"collect": collect, "fit": fit, "apply": apply, "empty": empty}[a.cmd](a)
