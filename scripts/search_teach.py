"""Expert iteration (plan P4): combat search as the policy's teacher.

    python scripts/search_teach.py collect CKPT DATA SECONDS --saves runs/<run>/boss_saves [--share Boss=1,Elite=.5,Monster=.3]
    python scripts/search_teach.py fit CKPT DATA OUT.pt [--tau 0.02] [--lr 1e-4] [--epochs 1]

collect: the policy plays Ascension 10 as in training (half of the runs start at a boss save, each act's as often; half of
the others carry a commitment). At a share of its unsure fight decisions the search (sts2_env/game/search.py) scores its best
moves in re-sampled copies of the fight, and the run goes on with the best. Each run's observations go to DATA/<worker>_<n>.npz.
    Outside fights: collect ... --boss 0 --share Outside=1 --tau 0.02 --k 4 --worlds 4 --commit 0.25 --greedy
    Event options: collect ... --boss 0 --events TABLE.json --tau 0.03 --eps 0.05 --commit 0.25: no search; scripts/event_lab.py's table scores
    every option of an event page. Then fit with the same --tau and --eps: an option the network has given up (12-28: e^-25) comes back at once
    where the table has it some 3 points of winning ahead; elsewhere the network's first choice keeps about 95%.
fit: where the search looked the network learns goal_of() and its value the goal's score, elsewhere its own former policy and value.
STS2_CLI_DIR: an engine built with patches/sts2-cli-search.patch. Nothing else may use the GPU.
"""
import argparse
import functools
import glob
import json
import os
import random
import sys
import time

import numpy as np

sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "scripts")]
from eval_rules import at_home, gpu_free, on_gpu  # noqa: E402
from event_lab import gains, lesson  # noqa: E402

K = 16  # moves a row has room for (--eps: every option)
ROOMS = {"Boss": 0, "Elite": 1, "Monster": 2, "Outside": 4}


class Table:
    """In the search's place: the options of an event page scored by the *table*, in units of the critic (*win*: what a won run pays)."""

    def __init__(self, think, table: dict, win: float, tau: float, eps: float):
        self.think, self.table, self.win, self.tau, self.eps, self.last, self.stats, self.reasons = think, table, win, tau, eps, None, {"events": 0, "changed": 0}, {}

    def choose(self, env, e, logits):
        s = env._state or {}
        if s.get("decision") != "event_choice":
            return None
        text, legal = {o.get("index", i): o.get("text_key") for i, o in enumerate(s.get("options") or [])}, env._legal()
        gain = self.win * gains([text.get((legal[int(a)].get("args") or {}).get("option_index")) for a in e["cand_action"]], logits, self.table)
        moves, k = np.argsort(-logits, kind="stable"), int(np.argmax(lesson(logits, gain, self.tau, self.eps)))
        self.last = moves, moves, self.think(env, e)[1] + (gain[moves] - gain[moves[0]])[:, None] + np.arange(len(gain))[:, None] * [-1e-4, 1e-4]  # (fit() asks for some noise)
        self.stats["events"] += 1
        self.stats["changed"] += int(k != moves[0])
        return k

    def close(self):
        pass


def record(seeds, asc, rules, think, out, until, share, rewards, settings, keep, commit=0.5, greedy=False, events=None):
    from sts2_env.game.env import STS2GameEnv
    from sts2_env.game.rollout_worker import choose, commit_pool, flatten, is_combat, pack
    from sts2_env.game.search import Search, keep_room_saves
    env = STS2GameEnv(character_id="Ironclad", ascension_level=asc, max_acts=3, reuse_engine=True, reward_shaping=True,
                      rewards=rewards, flat_obs=False)
    finder = Table(think, events, rewards["REWARD_WIN"], settings["tau"], settings["eps"]) if events else Search(think, seed=os.getpid(), **settings)
    rng, pool = np.random.default_rng(os.getpid()), commit_pool()
    for n, seed in enumerate(seeds):
        obs, top, score, noise, value, where = [], [], [], [], [], []
        if time.time() < until:
            opts = {"load_save": seed, "run_seed": "0"} if seed.endswith(".save") else {"run_seed": seed}
            if "load_save" not in opts and rng.random() < commit:
                opts["commit"] = [str(c) for c in rng.choice(pool, int(rng.integers(1, 3)), replace=False)]
                if rng.random() < 0.5:
                    opts["start_cards"] = opts["commit"]
            env.reset(options=opts)
            if not events:
                keep_room_saves(env)
            term = trunc = False
            while not (term or trunc) and time.time() < until:
                e = env.entities()
                if len(e["cand_action"]) < 2:
                    a = int(e["cand_action"][0]) if len(e["cand_action"]) else int(np.flatnonzero(env.action_masks())[0])
                else:
                    logits, v = think(env, e)
                    k = int(np.argmax(logits)) if greedy else choose(logits, rng)[0]
                    room = ((env._state or {}).get("context") or {}).get("room_type") if is_combat(e) else "Outside"
                    found = finder.choose(env, e, logits) if rng.random() < share.get(room, 0) else None
                    if finder.last is not None or rng.random() < keep:
                        t, s, err = np.full(K, -1), np.zeros(K), np.zeros(K)
                        if finder.last is not None:
                            moves, _, x = (v[:K] for v in finder.last)
                            t[:len(moves)], s[:len(moves)] = moves, x.mean(1)
                            err[:len(moves)] = (x - x[0]).std(1, ddof=1) / np.sqrt(x.shape[1])  # of the difference to the policy's own
                            k = found
                        obs.append(pack(e)); top.append(t); score.append(s); noise.append(err); value.append(v); where.append((ROOMS.get(room, 3), env._act))  # noqa: E702
                        finder.last = None
                    a = int(e["cand_action"][k])
                _, _, term, trunc, _ = env.step(a)
            if obs:
                np.savez(os.path.join(out, f"{os.getpid()}_{n}.npz"), top=np.array(top, np.int16), score=np.array(score, np.float32), noise=np.array(noise, np.float32),
                         value=np.array(value, np.float32), where=np.array(where, np.uint8), **flatten(obs))
        yield {"obs": len(obs), "searched": sum(t[0] >= 0 for t in top), "stats": dict(finder.stats), "why": dict(finder.reasons), "pid": os.getpid()}
    finder.close()
    env.close()


def collect(a) -> None:
    if not gpu_free() and not a.share_gpu:
        raise SystemExit("another process uses the GPU")
    at_home(os.getcwd())
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.makedirs(a.data)  # not into an older one
    rng = random.Random(a.seed)
    saves = [sorted(glob.glob(os.path.abspath(f"{a.saves}/*_A10_a{g}_f*.save"))) for g in (1, 2, 3, 4)]
    seeds = [rng.choice(rng.choice(saves)) if rng.random() < a.boss else str(rng.randrange(2_000_000, 1 << 30)) for _ in range(a.runs)]
    share = {"Outside": 1.0} if a.events else {k: float(v) for k, v in (x.split("=") for x in a.share.split(","))}
    run = functools.partial(record, out=os.path.abspath(a.data), until=time.time() + 10 + a.seconds, share=share, keep=a.keep,
                            rewards=json.load(open(a.rewards, encoding="utf-8")), settings={"k": a.k, "worlds": a.worlds, "z": a.z, "tau": a.tau, "eps": a.eps},
                            commit=a.commit, greedy=a.greedy, events=json.load(open(a.events, encoding="utf-8")) if a.events else None)
    res = on_gpu(a.ckpt, seeds, 10, set(), a.workers, run)
    last = {r["pid"]: r["stats"] for r in res}
    tot = {k: sum(s[k] for s in last.values()) for k in next(iter(last.values()))}
    print(f"{sum(r['obs'] for r in res):,} observations of {sum(r['obs'] > 0 for r in res):,} runs, {sum(r['searched'] for r in res):,} searched; {tot}")


def goal_of(lb, top, score, noise, tau: float, spread: float, eps: float = 0.0):
    """The lesson at a batch of decisions: log of the former policy (*lb*) times exp(score / tau), and each row's scores as
    they enter it. A score is that move's difference to the policy's own move, drawn towards 0 the less its few copies
    agree (*spread*: how far apart true scores are); moves the search left out count as good as the policy's mix.
    eps > 0: the former policy is mixed with this much of an even choice, as Search had it, so a move it had unlearned can come back."""
    import torch
    found = top >= 0
    at = top.clamp(min=0)
    if eps:
        tried = torch.zeros_like(lb).scatter_add_(1, at, found.to(lb.dtype))
        lb = torch.log((1 - eps) * lb.exp() + eps * tried / tried.sum(1, keepdim=True).clamp(min=1)).clamp(min=-1e9)
    d = torch.where(found, (score - score[:, :1]) * spread ** 2 / (spread ** 2 + noise ** 2), 0.0)
    p = torch.where(found, lb.gather(1, at).exp(), 0.0)
    mean = (p * d).sum(1, keepdim=True) / p.sum(1, keepdim=True).clamp(min=1e-9)
    bonus = torch.zeros_like(lb).scatter_add_(1, at, torch.where(found, (d - mean) / tau, 0.0))
    return torch.log_softmax(lb + bonus, -1), d


def fit(a) -> None:
    import contextlib
    import torch
    from sts2_env.game.entity_model import Flat
    from train_entity import chunks, half_precision, load, save
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, base = load(a.ckpt, dev), load(a.ckpt, dev).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    rng = np.random.default_rng(0)
    runs = [{k: v for k, v in np.load(f).items()} for d in a.data.split(",") for f in sorted(glob.glob(os.path.join(d, "*.npz")))]
    held, train = (runs[::20], [r for i, r in enumerate(runs) if i % 20]) if a.check else ([], runs)  # every twentieth run only checks
    d = np.concatenate([(r["score"] - r["score"][:, :1])[(r["noise"] > 0)] for r in runs])
    err = np.concatenate([r["noise"][r["noise"] > 0] for r in runs])
    spread = max(float(np.mean(d ** 2) - np.mean(err ** 2)), 1e-6) ** 0.5
    print(f"{len(runs)} runs, {sum(len(r['n_tok']) for r in runs):,} decisions, {sum((r['top'][:, 0] >= 0).sum() for r in runs):,} searched; differences between moves "
          f"{spread:.3f}, their noise {np.mean(err ** 2) ** 0.5:.3f}", flush=True)
    total, done = a.epochs * sum(len(r["n_tok"]) for r in train), 0
    amp = half_precision(dev) if dev == "cuda" else contextlib.nullcontext()

    def blocks(runs):
        part, n = [], 0
        for i, r in enumerate(runs):
            part.append(r)
            n += len(r["n_tok"])
            if n >= 65536 or i == len(runs) - 1:
                yield Flat(part, dev), [torch.from_numpy(np.concatenate([p[k] for p in part])).to(dev) for k in ("top", "score", "noise")]
                part, n = [], 0

    def losses(obs, lesson, ids):
        b, sel = obs.batch(ids), torch.as_tensor(ids, device=dev)
        top, score, noise = (x[sel] for x in lesson)
        top = top.long()
        looked = top[:, 0] >= 0
        with torch.no_grad():
            lb, vb = base(b)[:2]
            lb = torch.log_softmax(lb.float(), -1)
            goal, diff = goal_of(lb, top, score, noise, a.tau, spread, a.eps)
            q = torch.where(top >= 0, goal.gather(1, top.clamp(min=0)).exp(), 0.0)
            v_goal = torch.where(looked, score[:, 0] + (q * diff).sum(1) / q.sum(1).clamp(min=1e-9), vb.float())
        l, v = model(b)[:2]
        lp = torch.log_softmax(l.float(), -1)
        kl = torch.where(b["cand_mask"], goal.exp() * (goal - lp), 0.0).sum(-1)
        with torch.no_grad():  # what each policy's choice among the searched moves is worth, over the policy's own best
            worth = []
            for x in (lb, lp, goal):
                q = torch.where(top >= 0, x.gather(1, top.clamp(min=0)).exp(), 0.0)
                worth.append((q * (score - score[:, :1])).sum(1) / q.sum(1).clamp(min=1e-9))
        return kl, (v.float() - v_goal) ** 2, looked, worth

    def check():
        model.eval()
        out = np.zeros(9)
        with torch.no_grad(), amp:
            for obs, lesson in blocks(held):
                for ids in chunks(np.arange(len(obs)), obs.n_tok):
                    kl, dv, looked, worth = losses(obs, lesson, ids)
                    m = looked.float()
                    out += np.array([float(x) for x in (m.sum(), (kl * m).sum(), (dv * m).sum(), (1 - m).sum(), (kl * (1 - m)).sum(), (dv * (1 - m)).sum(), *((w * m).sum() for w in worth))])
        model.train()
        n, r = max(out[0], 1), max(out[3], 1)
        print(f"  {done / max(total, 1):4.0%}: searched: KL to the goal {out[1] / n:.4f}, value error {(out[2] / n) ** 0.5:.3f}, a choice is worth {1000 * out[7] / n:+.1f} "
              f"(former policy {1000 * out[6] / n:+.1f}, goal {1000 * out[8] / n:+.1f}) thousandths; elsewhere: KL {out[4] / r:.4f}, value {(out[5] / r) ** 0.5:.3f}", flush=True)

    model.train()
    if held:
        check()
    for _ in range(a.epochs):
        for obs, lesson in blocks([train[i] for i in rng.permutation(len(train))]):
            order = rng.permutation(len(obs))
            for mb in np.array_split(order, max(1, round(len(order) / a.minibatch))):
                for g in opt.param_groups:  # up in the first 5%, then down to 0
                    g["lr"] = a.lr * min(1.0, 20 * done / total + 0.05) * (1 - done / total)
                opt.zero_grad()
                for ids in chunks(mb, obs.n_tok):
                    with amp:
                        kl, dv, *_ = losses(obs, lesson, ids)
                        loss = (kl + a.vf_coef * dv).sum() / len(mb)
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                done += len(mb)
            if held:
                check()
    save(model.eval(), a.out, taught_from=a.ckpt)
    print("saved", a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("ckpt")
    c.add_argument("data")
    c.add_argument("seconds", type=float)
    c.add_argument("--saves", default="", help="folder of boss saves (--boss)")
    c.add_argument("--share-gpu", action="store_true", help="beside another evaluation")
    c.add_argument("--boss", type=float, default=0.5, help="share of runs that start at one")
    c.add_argument("--share", default="Boss=1,Elite=0.5,Monster=0.3", help="how often an unsure decision is searched, by room; Outside=1 (with --tau): outside fights")
    c.add_argument("--tau", type=float, default=0.0, help="> 0: outside fights the best log-probability + score / tau (eval_search.py)")
    c.add_argument("--eps", type=float, default=0.0, help="> 0: ... and every option is tried (eval_search.py)")
    c.add_argument("--commit", type=float, default=0.5, help="share of the runs from the start with a commitment")
    c.add_argument("--events", default="", help="score the event options by this table (scripts/event_lab.py --write), no search")
    c.add_argument("--greedy", action="store_true", help="the policy's best move where nothing is searched, as in an evaluation, not one drawn from it")
    c.add_argument("--keep", type=float, default=0.15, help="share of the other decisions that are kept")
    c.add_argument("--k", type=int, default=3)
    c.add_argument("--worlds", type=int, default=6)
    c.add_argument("--z", type=float, default=1.0)
    c.add_argument("--workers", type=int, default=56)
    c.add_argument("--runs", type=int, default=20000, help="more than SECONDS allow")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--rewards", default="configs/rewards_commit.json", help="as the checkpoint was trained with")
    f = sub.add_parser("fit")
    f.add_argument("ckpt")
    f.add_argument("data", help="folders of collect, comma separated")
    f.add_argument("out")
    f.add_argument("--tau", type=float, default=0.02)
    f.add_argument("--eps", type=float, default=0.0, help="as collected")
    f.add_argument("--lr", type=float, default=1e-4)
    f.add_argument("--vf-coef", type=float, default=0.25)
    f.add_argument("--epochs", type=int, default=1)
    f.add_argument("--minibatch", type=int, default=2048)
    f.add_argument("--check", action="store_true", help="hold every twentieth run out and report on them")
    a = p.parse_args()
    collect(a) if a.cmd == "collect" else fit(a)
