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

Seeds: evaluation uses fixed pools ("dev" for choosing, "test" for reporting, see
SEED_POOLS); training draws run seeds from TRAIN_SEED_MIN up, so it never plays an
evaluation seed. ppo / distill write last.pt (model + optimizer) every fifth update and
continue from it with --resume.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import glob
import json
import os
import shutil
import time
import zlib
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from sts2_env.game.entities import COMMIT, KEEP_ALIVE, NUMS, PARTNER, TYPES
from sts2_env.game.entity_model import (EntityPolicy, Flat, GraphedPolicy, SIZES, collate, hl_loss, in_fight, mixed_log_softmax,
                                        n_params, raised, to_card)
from sts2_env.game.rollout_worker import OPTION, OPTIONS, flatten, is_combat

SEED_POOLS = {"dev": 1_000_000, "test": 2_000_000}  # run seeds str(base + i), i < 1,000,000
TRAIN_SEED_MIN = 10_000_000


def pool_seeds(pool: str, n: int, offset: int = 0) -> list[str]:
    return [str(SEED_POOLS[pool] + offset + i) for i in range(n)]


def save(model: EntityPolicy, path: str, opt=None, **meta) -> None:
    """Atomic: a run killed mid-write keeps the previous file."""
    ck = {"config": model.config, "state": model.state_dict(), "meta": meta}
    if opt is not None:
        ck["opt"] = opt.state_dict()
    with open(path + ".tmp", "wb") as f:  # on the disk before the rename: when the PC died (12-24) last.pt was left full of zeros
        torch.save(ck, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


def drop_zeroed(folder: str) -> int:
    """Remove the files a dead PC left full of zeros (12-24: 967 of 8,335 boss saves, all of the last 40 seconds): each
    one a worker draws costs it an engine process."""
    n = 0
    for f in glob.glob(os.path.join(folder, "*")):
        with open(f, "rb") as h:
            empty = not h.read(64).strip(b"\0")
        if empty:
            os.remove(f)
            n += 1
    return n


def swap(tmp: str, path: str) -> None:
    """os.replace for a file the workers read while the learner rewrites it. On Windows it fails while a
    reader holds the file open (PermissionError): the trainer died of it twice on 12-19 (updates 1294 and
    3041, each time leaving ascension.json.<pid>.tmp behind). Wait for the reader; if the file is not free
    within a second the old one stays: the readers keep what they have and the next update writes again."""
    for _ in range(50):
        try:
            return os.replace(tmp, path)
        except PermissionError:
            time.sleep(0.02)
    os.remove(tmp)


# added later, zero at the start: older checkpoints act unchanged
ZERO_INIT = ("cand_num.", "num3.", "boss_head.", "alive_bias", "id_emb2.", "stat_emb.")


class Team(torch.nn.Module):
    """Several networks as one player or teacher: the mean of their log-probabilities and of their values. All else (config,
    offsets) is the first one's."""

    def __init__(self, nets):
        super().__init__()
        self.nets = torch.nn.ModuleList(nets)

    def __getattr__(self, k):
        try:
            return super().__getattr__(k)
        except AttributeError:
            return getattr(super().__getattr__("nets")[0], k)

    def forward(self, b):
        out = [net(b)[:2] for net in self.nets]
        return sum(torch.log_softmax(x.float(), -1) for x, _ in out) / len(out), sum(v.float() for _, v in out) / len(out)


def load(path: str, device="cpu", hl: dict | None = None) -> EntityPolicy | Team:
    """hl (hl_bins, hl_range): a scalar critic's checkpoint gets HL-Gauss heads that start at its values.
    "a.pt+b.pt": a Team of them."""
    if "+" in path:
        return Team([load(p, device, hl) for p in path.split("+")])
    ck = torch.load(path, map_location=device, weights_only=False)
    m = EntityPolicy(**{**ck["config"], **({k: v for k, v in hl.items() if k not in ck["config"]} if hl else {})}).to(device)
    missing, unexpected = m.load_state_dict(ck["state"], strict=False)
    # Layers added later start at zero (EntityPolicy.cand_num), so older checkpoints act unchanged.
    if unexpected or any(not k.startswith(ZERO_INIT) for k in missing):
        raise RuntimeError(f"{path}: missing {missing}, unexpected {unexpected}")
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
def play(model, env, run_seed: str, next_seed: str | None = None, greedy: bool = True) -> dict:
    """One run; returns the final info (+ "last_moves" when the run hit the step limit).
    next_seed lets the env start that run's engine early."""
    from collections import deque
    dev = next(model.parameters()).device
    env.reset(options={"run_seed": run_seed, "next_run_seed": next_seed})
    recent: deque = deque(maxlen=12)
    while True:
        e = env.entities()
        if len(e["cand_action"]) == 0:
            action = int(np.flatnonzero(env.action_masks())[0])
        elif len(e["cand_action"]) == 1:  # nothing to choose: no forward pass (the workers do the same)
            action = int(e["cand_action"][0])
        else:
            logits, _ = model(collate([e], dev))
            k = int(logits[0].argmax()) if greedy else int(torch.distributions.Categorical(logits=logits[0]).sample())
            action = int(e["cand_action"][k])
        recent.append(f'{(env._state or {}).get("decision")}:{env._legal().get(action)}')
        _, _, term, trunc, info = env.step(action)
        if term or trunc:
            if info.get("truncated_by_max_steps"):
                info["last_moves"] = list(recent)
            return info


def _eval_worker(job) -> list[dict]:
    import logging
    logging.disable(logging.WARNING)
    from sts2_env.game.env import STS2GameEnv
    torch.set_num_threads(1)
    ckpt, seeds, env_kwargs, greedy = job
    model = load(ckpt).eval()
    env = STS2GameEnv(**env_kwargs)
    out = []
    for j, s in enumerate(seeds):
        info = play(model, env, s, seeds[j + 1] if j + 1 < len(seeds) else None, greedy=greedy)
        out.append({"seed": s, "floor": int(info["floor"]), "won": bool(info["player_won"]),
                    "act": info.get("act"), "steps": info.get("step"),
                    "timed_out": bool(info.get("truncated_by_max_steps")),
                    "engine_error": info["engine_error"] or None, "last_moves": info.get("last_moves")})
    env.close()
    return out


def evaluate(a) -> None:
    """Fixed seed pool, one engine per worker; per-seed results go to --out (JSON)."""
    import multiprocessing as mp
    seeds = pool_seeds(a.pool, a.episodes, a.offset)
    kw = dict(character_id=a.character, ascension_level=a.ascension, max_acts=a.acts, reuse_engine=a.reuse_engine, flat_obs=False)
    w = max(1, min(a.workers, len(seeds)))
    jobs = [(a.ckpt, seeds[i::w], kw, not a.sample) for i in range(w)]
    t0 = time.time()
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # see Collector: ~0.7 GB commit per worker otherwise
    with mp.get_context("spawn").Pool(w) as pool:
        results = sorted((r for rs in pool.map(_eval_worker, jobs) for r in rs), key=lambda r: int(r["seed"]))
    floors = [r["floor"] for r in results]
    wins = sum(r["won"] for r in results)
    errors = sum(bool(r["engine_error"]) for r in results)
    stuck = sum(r["timed_out"] for r in results)
    summary = {"n": len(results), "win": wins / len(results), "mean_floor": float(np.mean(floors)),
               "engine_errors": errors, "timed_out": stuck, "seconds": round(time.time() - t0)}
    print(f"{summary['n']} runs ({a.pool} pool): win {summary['win']:.1%}, mean floor {summary['mean_floor']:.2f}, "
          f"engine errors {errors}, step limit hit {stuck}, {summary['seconds']}s")
    if a.out:
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        meta = {k: os.path.basename(v) if isinstance(v, str) and os.path.isabs(v) else v  # no local paths in shared results
                for k, v in ck.get("meta", {}).items()}
        rec = {"ckpt": a.ckpt, "ckpt_meta": meta, "pool": a.pool, "offset": a.offset,
               "greedy": not a.sample, **kw, "summary": summary, "results": results, "env": run_info()}
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
        print(f"-> {a.out}")


def run_info() -> dict:
    """What a paper's reproducibility section needs: code, engine, game and library versions."""
    import platform
    import subprocess

    def git(*args, cwd=None):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, cwd=cwd, timeout=10, check=False).stdout.strip()
        except OSError:
            return None
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cli = os.environ.get("STS2_CLI_DIR")
    game = None
    try:  # the engine runs the game's own assembly; its hash identifies the game build
        import hashlib
        with open(os.path.join(cli or "", "lib", "sts2.dll"), "rb") as f:
            game = {"sts2_dll_sha256": hashlib.sha256(f.read()).hexdigest()[:16]}
    except OSError:
        pass
    dotnet = None
    try:  # runtime version only: the install path names the machine's user folder
        out = subprocess.run([os.environ.get("STS2_DOTNET", "dotnet"), "--list-runtimes"], capture_output=True,
                             text=True, timeout=10, check=False).stdout
        dotnet = next((ln.split()[1] for ln in out.splitlines() if ln.startswith("Microsoft.NETCore.App")), None)
    except OSError:
        pass
    return {"time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_commit": git("rev-parse", "HEAD", cwd=repo), "git_dirty": bool(git("status", "--porcelain", cwd=repo)),
            "sts2_cli_commit": git("rev-parse", "HEAD", cwd=cli) if cli else None, "game": game,
            "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cpu": platform.processor(), "dotnet": dotnet}


def resources() -> dict:
    """RAM of this process and its children (engine workers + their dotnet), free RAM, GPU peak."""
    import psutil
    me = psutil.Process()
    procs = [me] + me.children(recursive=True)
    rss = 0
    for p in procs:
        try:
            rss += p.memory_info().rss
        except psutil.Error:
            pass
    engines = 0
    for p in procs:
        try:
            engines += "dotnet" in p.name().lower()
        except psutil.Error:
            pass
    out = {"ram_gb": rss / 2**30, "free_gb": psutil.virtual_memory().available / 2**30, "engines": engines,
           "main_gb": getattr(me.memory_info(), "private", me.memory_info().rss) / 2**30,  # the learner alone
           "threads": me.num_threads()}
    if torch.cuda.is_available():
        out["gpu_gb"] = torch.cuda.max_memory_allocated() / 2**30
        out["gpu_res_gb"] = torch.cuda.memory_reserved() / 2**30
    return out


# ---------------------------------------------------------------- collection

class Collector:
    """N engine workers; collect(n) plays n decisions with *policy* and returns per-worker trajectories."""

    def __init__(self, n: int, env_kwargs: dict, seed: int = 0, explore_eps: float = 0.0, keep: float = 0.0):
        self.explore_eps, self.keep = explore_eps, keep  # see entity_model.mixed_log_softmax, raised
        import multiprocessing as mp
        import sys
        from sts2_env.game.rollout_worker import worker
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        # Spawned children normally re-run this script (and import torch, ~1.6 GB commit each on Windows);
        # without __main__.__file__ they import only the worker's own module.
        # numpy's OpenBLAS also commits ~0.7 GB per process for one buffer per CPU thread; workers do no math.
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        main = sys.modules["__main__"]
        path = main.__dict__.pop("__file__", None)
        try:
            for i in range(n):
                a, b = ctx.Pipe()
                p = ctx.Process(target=worker, args=(b, env_kwargs, seed * 1000 + i, TRAIN_SEED_MIN), daemon=True)
                p.start()
                self.conns.append(a)
                self.procs.append(p)
        finally:
            if path is not None:
                main.__file__ = path
        self.obs = {i: c.recv()[0] for i, c in enumerate(self.conns)}  # obs waiting for an action
        self.episodes: list[dict] = []
        self.graphed: dict[int, GraphedPolicy] = {}  # per acting model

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
                if dev.type == "cuda":
                    fast = self.graphed.setdefault(id(policy), GraphedPolicy(policy, len(self.conns)))
                    logits, value = fast([self.obs[i] for i in ready])
                else:
                    logits, value = policy(collate([self.obs[i] for i in ready], dev))
                # On the CPU after one copy: the distribution's argument checks each waited for the GPU,
                # which --overlap keeps busy with the update (30% of the collector's time in a profile).
                logits = logits.float().cpu()
                explore = torch.tensor([self.obs[i].get("explore", 0.0) for i in ready])
                if self.keep:
                    flag = np.zeros(logits.shape, np.int64)
                    for j, i in enumerate(ready):
                        flag[j, :len(self.obs[i]["cand_flag"])] = self.obs[i]["cand_flag"]
                    logits = raised(logits, torch.from_numpy(flag), self.keep)[0]
                lp = mixed_log_softmax(logits, explore, self.explore_eps)
                k = logits.argmax(-1) if greedy else torch.distributions.Categorical(logits=lp, validate_args=False).sample()
                logp = lp.gather(1, k[:, None]).squeeze(1)
                value = value.float().cpu()
                for j, i in enumerate(ready):
                    o = self.obs[i]
                    kk = int(k[j])
                    trajs[i].append({"obs": o, "k": kk, "logp": float(logp[j]), "value": float(value[j]),
                                     "act": o.get("act"), "at_boss": o.get("at_boss", False), "combat": is_combat(o)})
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
                    trajs[i][-1]["ep"] = ep
        return trajs

    def close(self) -> None:
        for c in self.conns:
            c.send(None)
        for p in self.procs:
            p.join(timeout=30)


# tokens, candidates: 99.8% of the observations fit (12-22, 6,131 decisions of 16 runs). With (64, 32), set on 12-18 when
# 97% fitted, 83% still did (half of act 3 did not: bigger decks): nearly every round of the acting loop ran two forwards.
# One of 12 rows padded to 96 takes 1.46 ms; 10 rows at 64 and 2 at 96 took 1.25 + 0.82, and a batch each to build.
SMALL = (96, 32)


class _All:
    """Several locks taken together."""

    def __init__(self, locks):
        self.locks = locks

    def __enter__(self):
        for lock in self.locks:
            lock.acquire()

    def __exit__(self, *exc):
        for lock in reversed(self.locks):
            lock.release()


class SharedCollector:
    """Collection for --overlap (from 12-18). Until then this process unpickled every observation, padded
    it and kept the trajectories, all on one core next to the learner thread: 32 engines used 1.7 cores
    between them and the GPU sat at 50%. Now each worker writes its observation into its row of
    rollout_worker.Slots, samples from the logits it gets back and keeps its own trajectory; the thread
    here only copies the waiting rows to the GPU and runs the acting model on them. It waits a moment for
    most rows first: a forward costs the same for 5 rows as for all of them. cut() asks every worker for
    what it played since the last cut. *spawn* starts a worker (tests use threads)."""

    def __init__(self, n: int, env_kwargs: dict, seed: int, explore_eps: float, policy, n_steps: int,
                 wait_ms: float = 3.0, frac: float = 0.8, spawn=None, threads: int = 1, keep: float = 0.0,
                 per_process: int = 1, temps: tuple = (1.0, 1.0)):
        import multiprocessing as mp
        import sys
        import threading
        from sts2_env.game.rollout_worker import C_MAX, T_MAX, Slots, worker, workers
        assert T_MAX <= GraphedPolicy.T_BUCKETS[-1] and C_MAX <= GraphedPolicy.C_BUCKETS[-1]
        ctx = mp.get_context("spawn")
        self.slots, self.policy, self.n_steps = Slots(n), policy, n_steps
        self.S = self.slots.a
        self.ask, self.go = ctx.Semaphore(0), [ctx.Semaphore(0) for _ in range(n)]
        self.conns, self.procs, self.episodes = [], [], []
        os.environ["OPENBLAS_NUM_THREADS"] = "1"  # as in Collector
        main = sys.modules["__main__"]
        path = main.__dict__.pop("__file__", None) if spawn is None else None
        try:
            runs = []
            for i in range(n):
                a, b = ctx.Pipe()
                self.conns.append(a)
                runs.append((b, env_kwargs, seed * 1000 + i, TRAIN_SEED_MIN, (i, n, self.slots.name, self.ask, self.go[i], explore_eps, keep, temps)))
                if spawn is not None:
                    spawn(worker, runs[-1])
            for i in range(0, n if spawn is None else 0, per_process):
                self.procs.append(ctx.Process(target=workers, args=(runs[i:i + per_process],), daemon=True))
                self.procs[-1].start()
        finally:
            if path is not None:
                main.__file__ = path
        # self.lock (below): held for a forward; the learner takes it to swap the acting weights
        self.want = threading.Event()  # the learner waits for a cut
        self.cutting = False           # ... and has not yet heard from every worker:
        self.unsent = np.zeros(n, bool)  # these
        self.owed = [0] * n            # hand-overs a worker was not waited for at earlier cuts
        self.coming = set()            # workers that have announced a hand-over and not finished it
        self.grace = 0.3               # seconds a cut waits for the rest once one worker has handed over
        self.hold = False              # no forwards for now (train_entity --alternate)
        self.strict = False            # --alternate: a cut answers only the workers it still waits for
        self.version = 0               # of the acting weights: the learner raises it when it swaps them
        self.served = self.cut_at = 0
        self.count = Counter()  # since the last cut: forwards, rows, seconds per part of the acting loop
        self.error: BaseException | None = None
        self.stall_s = 180.0  # cut() gives up when no worker has sent anything for this long
        self.claim = threading.Lock()
        self.locks = [threading.Lock() for _ in range(threads)]  # one per acting thread, held for its forward
        self.lock = _All(self.locks)
        self.threads = [threading.Thread(target=self._serve, args=(k, wait_ms / 1000, frac), daemon=True) for k in range(threads)]
        for t in self.threads:
            t.start()

    def _serve(self, k: int, wait_s: float, frac: float) -> None:
        """Acting thread k. Each has its own CUDA graphs and stream; self.claim makes taking the waiting
        rows, the counts and the epoch one thread's business at a time."""
        from sts2_env.game.rollout_worker import take
        try:
            S, n = self.S, len(self.conns)
            dev = next(self.policy.parameters()).device
            fast = GraphedPolicy(self.policy, n)
            stream = torch.cuda.Stream() if dev.type == "cuda" else None  # its own, like the learner's
            with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
                while S["epoch"][0] >= 0:
                    if self.hold:  # --alternate: the learner has the GPU
                        time.sleep(0.001)
                        continue
                    with self.claim:
                        if self.served - self.cut_at >= self.n_steps and self.want.is_set():
                            self.cut_at = self.served
                            self.want.clear()
                            S["epoch"][0] += 1
                        # the learner is behind: the engines wait (below: all but those a cut still waits for)
                        paused = not self.cutting and self.served - self.cut_at >= 1.5 * self.n_steps
                    if paused:
                        time.sleep(0.005)
                        with self.claim:
                            self.count["paused_s"] += 0.005
                        continue
                    t_idle = time.perf_counter()
                    # a release says "a row waits"; after 0.2 s without one, look all the same: rows left
                    # waiting below (past the cap) have used theirs up
                    self.ask.acquire(timeout=0.2)
                    t0 = time.perf_counter()
                    while True:
                        ready = np.flatnonzero(S["state"] == 1)
                        left = wait_s - (time.perf_counter() - t0)
                        if len(ready) >= frac * n or left <= 0:
                            break
                        self.ask.acquire(timeout=left)
                    with self.claim:
                        ready = waiting = np.flatnonzero(S["state"] == 1)  # under the lock: what no other thread has taken
                        if self.hold:  # set while this thread waited for rows
                            ready = ready[:0]
                        elif self.cutting and (self.strict or self.served - self.cut_at >= 1.5 * self.n_steps):
                            # A worker that was in a long step when the cut was called still needs an answer to
                            # learn of it (without one: a deadlock, 12-18). The others wait: while one worker
                            # sat in a 30 s step the rest played 73,000 steps into the next rollout. With
                            # --alternate (strict) they wait from the start: what they played before the update
                            # would be a rollout of the old policy (update 178: KL 0.03 before the first step).
                            ready = ready[self.unsent[ready]]
                        S["state"][ready] = 2  # taken
                    if len(ready) == 0:
                        if len(waiting):  # rows wait that may not be answered now: no spinning on their releases
                            time.sleep(0.002)
                            with self.claim:
                                self.count["paused_s"] += 0.002
                        continue
                    took = Counter({"t_idle": t0 - t_idle, "t_gather": time.perf_counter() - t0})
                    # a forward is padded to its longest row: the few long ones (a map, a shop: 1% over 96
                    # tokens) go in a forward of their own instead of stretching everyone's
                    small = (S["n_tok"][ready] <= SMALL[0]) & (S["n_cand"][ready] <= SMALL[1])
                    for rows in (ready[small], ready[~small]) if 0 < small.sum() < len(ready) else (ready,):
                        S["t_take"][rows] = t1 = time.perf_counter()
                        room = fast.room(len(rows), *(int(S[key + "_n"][rows].sum()) for key in NUMS))
                        tb, cb = fast.bucket(max(int(S["n_tok"][rows].max()), room), int(S["n_cand"][rows].max()))
                        with self.locks[k]:
                            take(S, rows, fast.inputs(len(rows), tb, cb), tb, cb)
                            t2 = time.perf_counter()
                            logits, value = fast.run(len(rows))
                            S["ver"][rows] = self.version
                        t3 = time.perf_counter()
                        S["logits"][rows, :cb], S["value"][rows] = logits.numpy(), value.numpy()
                        S["state"][rows] = 0
                        S["t_done"][rows] = time.perf_counter()
                        for i in rows:
                            self.go[i].release()
                        took.update({"fwd": 1, "rows": len(rows), "t_batch": t2 - t1, "t_fwd": t3 - t2,
                                     "t_out": time.perf_counter() - t3})
                    with self.claim:
                        self.served += len(ready)
                        self.count.update(took)
        except BaseException as e:  # noqa: BLE001 (cut() raises it in the learner's thread)
            self.error = e

    def cut(self) -> tuple[dict[int, list[dict]], dict[int, float], list[dict], dict]:
        """Everything played since the last cut, once that is n_steps or more: (trajectory per worker,
        the value of the observation each worker goes on from, the observations of all these steps in the same
        order (rollout_worker.flatten of each hand-over), the acting thread's counts).
        A worker in a long step (a run starting: 0.3 s, sometimes 2.5; an engine that does not answer:
        10 s) is not waited for beyond *grace* seconds after the first worker has handed over: what it
        played comes with the next cut, in front of that cut's own (self.owed counts the hand-overs it
        still owes). Until 12-18 every cut waited for the slowest step, 2.5 s of an 18 s cycle."""
        from multiprocessing.connection import wait
        n = len(self.conns)
        self.unsent[:] = True
        self.cutting = True
        self.want.set()
        t_cut = time.time()
        trajs: dict[int, list[dict]] = {i: [] for i in range(n)}
        obs: dict[int, list[dict]] = {i: [] for i in range(n)}
        last: dict[int, float] = dict.fromkeys(range(n), 0.0)  # of a worker that hands over nothing this time: unused
        need = {i: 1 + self.owed[i] for i in range(n)}  # hand-overs to read from each worker
        got = Counter()
        left = dict(enumerate(self.conns))  # workers that have not sent everything yet
        where, slowest = Counter(), 0.0
        heard, first = time.time(), None  # the last message; the first complete hand-over of this cut
        while left:
            if self.error is not None:
                raise RuntimeError("the acting thread stopped") from self.error
            if time.time() - heard > self.stall_s:  # nothing from any worker: say where everyone is, then end the run
                import sys
                import traceback
                frame = sys._current_frames().get(self.threads[0].ident)
                raise RuntimeError(
                    f"no worker has sent anything for {self.stall_s:.0f} s; still waiting for workers {sorted(left)}; "
                    f"rows waiting for the model {np.flatnonzero(self.S['state'] == 1).tolist()}; served {self.served}, "
                    f"last cut at {self.cut_at}, epoch {int(self.S['epoch'][0])}, a cut is wanted: {self.want.is_set()}; "
                    f"acting threads alive: {[t.is_alive() for t in self.threads]}, the first at:" + chr(10)
                    + ("".join(traceback.format_stack(frame)) if frame is not None else "(no frame)"))
            some = list(left.values())  # (Windows waits for 63 at most)
            ready = wait(some[:60], timeout=1.0 if first is None else 0.05) + (wait(some[60:], timeout=0) if some[60:] else [])
            # late = has not even announced its hand-over by now. One that is on its way is not late: 56 workers packing
            # theirs at once take longer than the grace, and a cut that leaves them behind gets the steps of the one before
            # (long14, updates 277-285: KL 0.27; p6_fresh, 301-304). Asked only once nothing is left to read: reading the
            # first 60 took longer than the grace, and the other 24 of 84 were late in every cut (12-23).
            if not ready and first is not None and time.time() - first > self.grace and not self.coming.intersection(left):
                break
            for c in ready:
                heard = time.time()
                i = self.conns.index(c)
                msg = c.recv()
                if msg is None:
                    self.coming.add(i)
                    continue
                self.coming.discard(i)
                steps, flat, last[i], spent = msg
                trajs[i] += steps
                obs[i] += [flat] if steps else []
                for k, v in spent.items():
                    where[k] += v
                slowest = max(slowest, spent.get("longest", 0.0))
                got[i] += 1
                if got[i] == need[i]:
                    self.unsent[i] = False
                    del left[i]
                    first = first or time.time()
        self.owed = [need[i] - got[i] for i in range(n)]
        if max(self.owed) >= 10:  # not slow: gone (its engine or its process); the run starts over with all of them
            raise RuntimeError(f"workers {[i for i in range(n) if self.owed[i] >= 10]} have not handed over for 10 cuts")
        # --alternate: the engines wait from here on (the learner lets them go with the new weights). Until
        # 12-19 they waited from the update's start only: what they played while the labels and advantages
        # were made came with the next rollout, one update behind the weights that learned from it (a played
        # Elite started more than 0.1 off in log-probability in 7% of updates: gap_elite).
        self.hold = self.strict
        self.cutting = False
        self.episodes += [t["ep"] for tr in trajs.values() for t in tr if "ep" in t]
        with self.claim:
            count, self.count = self.count, Counter()
        where.pop("longest", None)
        total = (where["model"] + where["step"] + where["end"]) or 1.0  # queue and wake are parts of model
        count.update({"w_" + k: v / total for k, v in where.items()})  # where the workers' time went
        count["step_max_s"], count["cut_s"] = slowest, time.time() - t_cut  # the longest single step; the hand-over
        count["late"] = len(left)  # workers not waited for
        count["engine_errors"] = sum(bool(t["ep"].get("engine_error")) for tr in trajs.values() for t in tr if "ep" in t)
        return trajs, last, sum(obs.values(), []), count

    def close(self) -> None:
        self.S["epoch"][0] = -1
        for g in self.go:
            g.release()
        for t in self.threads:
            t.join(timeout=10)
        end = time.time() + 30  # for all of them together: a worker stuck in its engine is ended below
        for p in self.procs:
            p.join(timeout=max(0.0, end - time.time()))
        for p in self.procs:
            if p.is_alive():
                p.terminate()


def _priv_values(model, trajs, obs: Flat, amp, n: int = 1024) -> dict:
    """--priv-critic: the steps whose observation carries the draw order (entities.PRIV_MAX) get the privileged
    critic's value before the advantages; the actor only has the plain one (its rows in shared memory carry no p_
    tokens). The bootstrap value at a cut stays the actor's: ponytail, ~32 of 32768 steps per update; send the
    cut's observation to the learner if that ever matters. priv_dv: mean |privileged - actor's value|."""
    steps = [t for tr in trajs.values() for t in tr]
    ids = np.flatnonzero(obs.n_priv if obs.n_priv is not None else [])
    model.eval()
    dv = 0.0
    with torch.no_grad(), amp:
        for i in range(0, len(ids), n):
            part = ids[i:i + n]
            for j, v in zip(part, model(obs.batch(part))[1].float().tolist()):
                dv += abs(v - steps[j]["value"])
                steps[j]["value"] = v
    return {"priv_steps": len(ids), "priv_dv": dv / max(len(ids), 1)}


def _promise_free_ends(model, trajs, obs: Flat, amp, n: int = 1024) -> int:
    """A promise stays out of the fights (env._show_promise), so the value in which a fight's credit ends (_gae with *cut*),
    that of the first decision behind it, is taken without the promise's marks (the card itself, what goes with it): t["plain"].
    Else the promised card among the rewards (+0.63 on average, 440M network, 150 offers) would count for the last moves of the fight before it.
    ponytail: where a rollout is cut right behind a fight the end value keeps the mark, about one fight in 32,768 steps."""
    steps, first = [], []
    for tr in trajs.values():
        first += [len(steps) + k for k in range(1, len(tr)) if tr[k - 1]["combat"] and not tr[k]["combat"] and not tr[k - 1]["done"]]
        steps += tr
    model.eval()
    marked = 0
    with torch.no_grad(), amp:
        for i in range(0, len(first), n):
            part = np.array(first[i:i + n])
            b = obs.batch(part)
            mark, goes = b["tok_num3"][..., COMMIT] != 0, torch.isin(b["stat_id"], torch.tensor(PARTNER, device=b["stat_id"].device))
            on = mark.any(1)
            on[b["stat_at"][goes] // mark.shape[1]] = True
            on = on.cpu().numpy()
            if on.any():  # without the mark, and without the token of a promised card the deck does not hold (count 0)
                b["tok_mask"] = b["tok_mask"] & ~(mark & (b["tok_type"] == TYPES.index("deck")) & (b["tok_num"] == 0).all(-1))
                b["tok_num3"] = b["tok_num3"].masked_fill(torch.arange(b["tok_num3"].shape[-1], device=mark.device) == COMMIT, 0.0)
                b["stat_val"] = b["stat_val"].masked_fill(goes, 0.0)
                for j, v in zip(part[on], model(b)[1].float().cpu().numpy()[on]):
                    steps[j]["plain"] = float(v)
                marked += int(on.sum())
    return marked


def _gae(trajs, last_values, gamma, lam, cut=False):
    """Flatten trajectories with advantages and returns. *cut* (--cut-fights, as AlphaDefect does): a fight's credit ends with
    the fight, in the value of the first decision behind it. Without it the luck of the rewards and of the next fight
    reaches its last 20 or so decisions: on 900,000 of them (12-23) the policy gradient had a third more noise (squared)
    for the same direction."""
    out = []
    for i, tr in trajs.items():
        adv, nxt, fight = 0.0, last_values[i], True  # fight: the decision behind this one belongs to a fight
        end = nxt  # its value in the eyes of a fight (_promise_free_ends)
        for t in reversed(tr):
            nonterm = 0.0 if t["done"] else 1.0
            if cut and t["combat"] and not fight:
                adv, nxt = 0.0, end
            fight = t["combat"]
            delta = t["reward"] + gamma * nxt * nonterm - t["value"]
            adv = delta + gamma * lam * nonterm * adv
            t["adv"], t["ret"] = adv, adv + t["value"]
            nxt = t["value"]
            end = t.get("plain", nxt)
        out += tr
    return out


_BOSS_OBS: dict[str, dict] = {}  # save -> its decision: 3,000 files read again took 25 s of every 10th update (12-22)


@torch.no_grad()
def score_boss_saves(model, folder: str, dev) -> int:
    """--restart-learn: boss_head's win estimate for each save's decision -> <folder>/learn.json."""
    import pickle
    from concurrent.futures import ThreadPoolExecutor

    def read(f):
        try:
            with open(os.path.join(folder, f[:-5] + ".obs"), "rb") as h:
                return f, pickle.load(h)
        except (OSError, EOFError, pickle.UnpicklingError):  # being written or trimmed
            return f, None
    files = set(os.listdir(folder))
    names = [f for f in files if f.endswith(".save") and f[:-5] + ".obs" in files]
    for f in _BOSS_OBS.keys() - names:
        del _BOSS_OBS[f]
    # Windows takes 4-9 ms to open a file nobody has opened yet (its virus scan): 3,000 of them one after another took
    # 12 s of every 10th update, 32 at a time half a millisecond each (12-23)
    with ThreadPoolExecutor(32) as pool:
        _BOSS_OBS.update((f, o) for f, o in pool.map(read, [f for f in names if f not in _BOSS_OBS]) if o is not None)
    names, obs = list(_BOSS_OBS), list(_BOSS_OBS.values())
    was = model.training
    model.eval()
    p = []
    for i in range(0, len(obs), 256):
        p += torch.sigmoid(model(collate(obs[i:i + 256], dev), aux=True)[2].float()).tolist()
    model.train(was)
    tmp = os.path.join(folder, f"learn.json.{os.getpid()}.tmp")
    json.dump(dict(zip(names, p)), open(tmp, "w", encoding="utf-8"))
    swap(tmp, os.path.join(folder, "learn.json"))
    return len(names)


def _boss_labels(trajs) -> None:
    """t["boss"] for --aux-boss: 1 if the step's episode beat the boss of the act the step is in
    (won, or ended in a later act), 0 if not, -1 for the unfinished episode at a rollout's end."""
    for tr in trajs.values():
        cur = None
        for t in reversed(tr):
            if t.get("ep") is not None:
                ep = t["ep"]
                cur = (bool(ep.get("player_won")), ep.get("act") or 0)
                if "practice" in ep:  # a single fight says so only if it is the boss's
                    cur = (ep["practice"], -1) if ep["start_group"] < 5 else None
            t["boss"] = -1.0 if cur is None or t["act"] is None else float(cur[0] or cur[1] > t["act"])


def _gae_two_chains(trajs, last_values, gamma, lam, lam_ooc, lam_pick=None, cut=False, lam_fight=None):
    """--ooc-chain (AlphaDefect's two advantage chains): combat steps keep the per-step GAE; an
    out-of-combat decision (map, rest site, card pick, shop, event) is credited along the sequence of
    out-of-combat decisions only, with everything earned until the next one (the fights in between)
    folded into it. Per step, lam = 0.95 forgets a path or rest choice within the next fight; per
    out-of-combat decision it reaches about an act ahead. Steps get t["ooc"] for separate normalizing.

    lam_pick (--lam-pick): another lambda for these decisions' advantages, the value targets keep lam_ooc. At 0 a pick is
    judged by the value of the state right behind it, without the luck of the fights that follow: greedy play improved
    that way (search outside fights, 12-23) won 336 of 1,800 runs against 237.
    lam_fight (--lam-fight): the same for the steps in fights, whose value targets keep lam. On 40 rollouts of p20_temp at
    65M (12-24) the signal of a policy gradient was 0.11 of its noise at 0.95, 0.28 at 0.8 and 0.44 at 0.6."""
    lam_pick = lam_ooc if lam_pick is None else lam_pick
    data = _gae(trajs, last_values, gamma, lam, cut)
    if lam_fight is not None:
        ret = [t["ret"] for t in data]
        for t, r in zip(_gae(trajs, last_values, gamma, lam_fight, cut), ret):
            t["ret"] = r
    for i, tr in trajs.items():
        ooc = [j for j, t in enumerate(tr) if not t["combat"]]
        adv, pick, nxt_v = 0.0, 0.0, last_values[i]
        end = len(tr)  # steps [j, end) belong to decision j
        for j in reversed(ooc):
            ret, disc, nt = 0.0, 1.0, 1.0
            for t in tr[j:end]:
                ret += disc * t["reward"]
                disc *= gamma
                if t["done"]:
                    nt = 0.0
                    break
            if nt == 0.0:  # the episode ended before the next out-of-combat decision
                adv = pick = 0.0
            delta = ret + disc * nxt_v * nt - tr[j]["value"]
            adv = delta + disc * lam_ooc * nt * adv
            pick = delta + disc * lam_pick * nt * pick
            tr[j]["adv"], tr[j]["ret"], tr[j]["ooc"] = pick, adv + tr[j]["value"], True
            nxt_v, end = tr[j]["value"], j
    return data


def _critic_credit(critic, trajs, last, obs, amp, credit, judge: float = 1.0, teach: float = 0.0) -> tuple[list, dict]:
    """--critic: another, frozen network's values beside the model's own. --critic-judge: their share in the advantages (*credit*,
    one of the two above). --critic-teach: their share in what the model's own value learns, the rest are its own returns.
    That network's values come from its own play, so its mean gap to these returns goes first, apart in fights and outside.
    The bootstrap at a cut is the actor's value, moved by how far the two were apart one step earlier."""
    data = credit(trajs, last)
    own, adv, ret = (np.array([t[k] for t in data], float) for k in ("value", "adv", "ret"))
    v = np.zeros(len(data))
    with torch.no_grad(), amp:
        for part in chunks(np.arange(len(data)), obs.n_tok):
            v[part] = critic(obs.batch(part))[1].float().cpu().numpy()
    ooc = np.array([bool(t.get("ooc")) for t in data])
    gap = {f"critic_gap_{k}": float((v[g] - ret[g]).mean()) if g.any() else 0.0 for k, g in (("ooc", ooc), ("combat", ~ooc))}
    v -= np.where(ooc, gap["critic_gap_ooc"], gap["critic_gap_combat"])
    for t, x in zip(data, v):
        t["value"] = float(x)
    ends = np.cumsum([len(tr) for tr in trajs.values()]) - 1
    data = credit(trajs, {i: last[i] + v[j] - own[j] for i, j in zip(trajs, ends)})
    for t, x, a, r, y in zip(data, own, adv, ret, v):
        t["value"], t["adv"], t["ret"] = float(x), float(judge * t["adv"] + (1 - judge) * a), float((1 - teach) * r + teach * y)
    return data, {"critic_dv": float(np.abs(v - own).mean()), **gap}


class LongRun:
    """--long-run N: what the credit of a choice misses. It reaches some 20 decisions ahead (--lam, --lam-ooc); from there on the
    critic speaks for the rest of the run, and a critic that cannot tell a strong deck yet goes by the health bar: resting
    looked 0.14 better than upgrading at once and the later surprises took all of it back; an Elite looked 0.06 worse than the
    other paths and came out 0.09 better (9,600 runs, 12-23). So learning led away from Elites, relics and upgrades: more
    runs past act 1, half the wins at the last bosses.
    The real rest of a run is unbiased but 2.5 times as noisy. Its difference to the credit is therefore only fitted on average,
    by kind of option (rollout_worker.OPTIONS), act (in fights: monster, Elite, boss) and health, over the last N whole runs,
    and that is added. Lives in run.state, so --resume keeps it."""

    def __init__(self, state: dict, runs: float, first: str | None = None):
        k = 4 * len(OPTIONS)
        if "long_run" not in state:
            z = np.load(first) if first else {"xx": np.zeros((k, k)), "xy": np.zeros(k), "n": 0.0}  # scripts/... or a run before
            state["long_run"] = {n: torch.as_tensor(np.array(z[n], float)) for n in ("xx", "xy", "n")}
        state["long_run"] = self.s = {n: x.cpu() for n, x in state["long_run"].items()}  # a checkpoint comes back on the GPU
        self.fade, self.open = 1 - 1 / runs, {}
        self.fit()

    def fit(self):  # an effect is about 0.1, the rest of a run varies by 2.15: ridge = (2.15 / 0.1) ** 2
        self.w = np.linalg.solve(self.s["xx"].numpy() + 460 * np.eye(len(self.s["xy"])), self.s["xy"].numpy())

    @staticmethod
    def rows(tr) -> np.ndarray:
        k = len(OPTIONS)
        if not tr:  # a worker that was in one long step all the time
            return np.zeros((0, 4 * k))
        x, u = np.zeros((len(tr), 4, k)), np.array([t["u"] for t in tr], float)
        x[np.arange(len(tr)), [t["where"] for t in tr]] = u
        x[:, 3] = u * (np.array([t["hp"] for t in tr])[:, None] - 0.6)
        return x.reshape(len(tr), 4 * k)

    def add(self, trajs: dict) -> dict:
        """Corrects every t["adv"] with what the runs before taught, then learns from the runs that ended."""
        for i, tr in trajs.items():
            x, w = self.rows(tr), self.w
            new = np.array([(t["value"], t["adv"], t["reward"]) for t in tr]).reshape(len(tr), 3)
            for t, more in zip(tr, x @ w):
                t["adv"] += float(more)
            start = 0
            for j in [j for j, t in enumerate(tr) if t["done"]] + [None]:
                part = self.open.setdefault(i, [])
                part.append((x[start:None if j is None else j + 1], new[start:None if j is None else j + 1]))
                if j is None:
                    break
                start = j + 1
                xs, (v, adv, rew) = np.concatenate([a for a, _ in part]), np.concatenate([b for _, b in part]).T
                self.open[i] = []
                if (tr[j].get("ep") or {}).get("engine_error"):
                    continue
                late = rew[::-1].cumsum()[::-1] - v - adv  # what came minus what was credited
                for n, y in (("xx", xs.T @ xs), ("xy", xs.T @ late), ("n", 1.0)):
                    self.s[n].mul_(self.fade).add_(torch.as_tensor(y))
        self.fit()
        k = len(OPTIONS)
        return {"late_n": float(self.s["n"]), **{f"late_{n.split()[1].lower()}": float(np.mean(self.w[OPTION[n]:3 * k:k]))
                                                 for n in ("map Elite", "rest SMITH", "rest HEAL", "card Power", "fight use_potion")}}


def _env_kwargs(a) -> dict:
    # response_timeout: a request takes milliseconds, 2-3 s at the very most (the engine's own waits);
    # about once in 1,900 runs the engine does not answer at all, and every other worker waits for
    # that one at the next cut (12-18: four 36 s stalls in 62 updates with the default 30 s)
    kw = dict(character_id=a.character, ascension_level=a.ascension, max_acts=a.acts,
              reward_shaping=a.shaping, prefetch_reset=True, reuse_engine=a.reuse_engine, flat_obs=False, response_timeout=10.0)
    if getattr(a, "rewards", None):
        kw["rewards"] = json.loads(open(a.rewards).read() if os.path.isfile(a.rewards) else a.rewards)  # JSON or a file
    if getattr(a, "boss_restart", 0) > 0:  # restart a share of runs at saved act-boss map choices (Zero-Search idea)
        kw.update(boss_restart=a.boss_restart, boss_save_dir=os.path.join(a.out, "boss_saves"),
                  restart_by_act=getattr(a, "restart_by_act", False), restart_learn=getattr(a, "restart_learn", 0.0),
                  restart_act_weights=getattr(a, "restart_act_weights", None),
                  practice=getattr(a, "practice", 0.0), practice_mix=getattr(a, "practice_mix", None), save_rooms=("Elite", "Monster") if getattr(a, "practice", 0) else
                  ("Elite",) if (getattr(a, "restart_act_weights", None) or "").count(",") > 3 else ())
    if getattr(a, "stall_turns", 0):
        kw["stall_turns"] = a.stall_turns
    if getattr(a, "long_run", 0):
        kw["long_run"] = True
    if getattr(a, "log_decks", False):  # finished runs' decks for card-synergy analysis
        kw["deck_log"] = os.path.join(a.out, "decks")
    if getattr(a, "asc_curriculum", False):  # each fresh run's ascension is drawn from this file (Curriculum)
        kw["ascension_file"] = os.path.join(a.out, "ascension.json")
    if getattr(a, "commit_frac", 0) > 0:  # commitment runs (rollout_worker.commit_pool, env reset option "commit")
        kw.update(commit_frac=a.commit_frac, commit_start=a.commit_start)
    if getattr(a, "theme_frac", 0) > 0:
        kw["theme_frac"] = a.theme_frac
    return kw


ASCENSIONS = 11  # 0 .. 10


class Curriculum:
    """--asc-curriculum: fresh runs are played across ascensions, around the highest one the sampling policy
    still wins often enough at (SpireNet's rule). At Ascension 10 alone the win reward almost never fired
    (0.05% of training runs, long10-12) and what a win needs (Smith, elites, removal) lowered the return;
    at Ascension 0 the same model won 35% and those choices raised it (results/diag/20261218).

    frontier = highest ascension with at least *games* recent fresh runs and a win rate >= *win*. The next
    runs: 30% frontier+1, 20% frontier+2, 20% frontier, 10% frontier-1, 10% Ascension 10, 10% spread below.
    The state (recent results per ascension) lives in run.state, so --resume keeps it."""

    def __init__(self, state: dict, path: str, win: float, games: int):
        self.s = state.setdefault("asc", {"frontier": 0, "recent": {}})
        self.path, self.win, self.games = path, win, games
        self.write()

    def probs(self) -> list[float]:
        f, p = self.s["frontier"], [0.0] * ASCENSIONS
        clip = lambda a: min(max(a, 0), ASCENSIONS - 1)
        for a, share in ((f + 1, 0.30), (f + 2, 0.20), (f, 0.20), (f - 1, 0.10), (ASCENSIONS - 1, 0.10)):
            p[clip(a)] += share
        below = list(range(0, f - 1)) or [clip(f - 1)]
        for a in below:
            p[a] += 0.10 / len(below)
        return p

    def write(self) -> None:
        tmp = f"{self.path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"probs": self.probs(), "frontier": self.s["frontier"], "win": self.rates()}, fh)
        swap(tmp, self.path)  # whole file or none for the workers that read it

    def rates(self) -> dict:
        return {a: (sum(r) / len(r), len(r)) for a, r in sorted(self.s["recent"].items(), key=lambda x: int(x[0])) if r}

    def update(self, episodes: list[dict]) -> dict:
        """Count the new fresh runs, move the frontier, rewrite the file; returns numbers for the log."""
        for e in episodes:  # a committed run plays another task, one with cards given (--theme-frac) too: the frontier counts free runs only
            if not e.get("start_floor") and e.get("ascension") is not None and not e.get("engine_error") and not e.get("commit") and not e.get("given"):
                r = self.s["recent"].setdefault(str(e["ascension"]), [])
                r.append(int(bool(e["player_won"])))
                del r[:-self.games]
        ok = [int(a) for a, r in self.s["recent"].items() if len(r) >= self.games and sum(r) / len(r) >= self.win]
        if ok:
            self.s["frontier"] = max(ok)
        self.write()
        rate = lambda a: (lambda r: sum(r) / len(r) if r else None)(self.s["recent"].get(str(a)) or [])
        f = self.s["frontier"]
        return {"asc_frontier": f, "asc_win_frontier": rate(f), "asc_win_next": rate(min(f + 1, ASCENSIONS - 1)),
                "asc_win_top": rate(ASCENSIONS - 1)}


KEEP_EPISODES = 4000  # finished runs kept in memory: the log looks back 200 of each kind, about 130 end per update


LAST_EVERY = 5  # updates between two saves of last.pt (140 MB, every 6 s until 12-23): what a crash can cost


class Run:
    """A run folder: model + optimizer from last.pt on --resume, meta.jsonl, log.jsonl,
    TensorBoard events, and a clean stop (checkpoint kept) when free RAM runs low."""

    def __init__(self, a, model, opt, kind: str):
        os.makedirs(a.out, exist_ok=True)
        self.a, self.model, self.opt, self.kind = a, model, opt, kind
        self.steps, self.upd, self.episodes = 0, 0, 0
        self.state: dict = {}  # controller state that must survive --resume
        self.beside = ()  # another network to keep with last.pt: (network, file)
        last = os.path.join(a.out, "last.pt")
        if a.resume and os.path.exists(last):
            ck = torch.load(last, map_location=next(model.parameters()).device, weights_only=False)
            missing, unexpected = model.load_state_dict(ck["state"], strict=False)
            if unexpected or any(not k.startswith(ZERO_INIT) for k in missing):
                raise RuntimeError(f"{last}: missing {missing}, unexpected {unexpected}")
            frozen = {n for n, q in model.named_parameters() if not q.requires_grad}
            same = all(v.shape == ck["state"][k].shape for k, v in model.named_parameters() if k in ck["state"])
            # Adam's moments only fit the same parameters: a fork with a new head (--pick-gain) starts them over
            fits = "opt" in ck and same and all(k in frozen for k in missing) and _groups(ck["opt"]) == _groups(opt.state_dict())
            if fits:
                rates = [g["lr"] for g in opt.param_groups]
                opt.load_state_dict(ck["opt"])
                if not getattr(a, "kl_target", 0):  # the checkpoint's rates are --kl-target's to keep; without it the arguments count
                    for g, lr in zip(opt.param_groups, rates):
                        g["lr"] = lr
            m = ck.get("meta", {})
            self.steps, self.upd, self.episodes = m.get("steps", 0), m.get("update", 0), m.get("episodes", 0)
            self.state = m.get("state", {})
            if n := drop_zeroed(os.path.join(a.out, "boss_saves")):
                print(f"removed {n} boss saves that were full of zeros", flush=True)
            print(f"resumed {last}: {self.steps:,} steps, update {self.upd}"
                  f"{'' if fits else ' (no optimizer state, or not of these parameters: it starts over)'}", flush=True)
        elif a.resume:
            print(f"--resume: no {last}, starting fresh", flush=True)
        with open(os.path.join(a.out, "meta.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"start_steps": self.steps, "start_update": self.upd, "args": vars(a),
                                "parameters": n_params(model), **run_info()}) + "\n")
        self.log = open(os.path.join(a.out, "log.jsonl"), "a", encoding="utf-8")  # noqa: SIM115 (open for the run)
        from torch.utils.tensorboard import SummaryWriter
        self.tb = SummaryWriter(os.path.join(a.out, "tb"))
        self.t0, self.steps0 = time.time(), self.steps

    @property
    def seed(self) -> int:  # a resumed run must not replay the seeds it already played
        return self.a.seed + 1000 * self.upd

    def done(self) -> bool:
        return self.steps >= self.a.steps

    def end_update(self, n: int, col, **stats) -> bool:
        """Log, checkpoint; False when the run should stop because RAM is short."""
        self.steps += n
        self.upd += 1
        eps = [e for e in col.episodes if not e.get("start_floor") and not e.get("commit") and not e.get("given")][-200:]  # whole free runs only
        cs = [e for e in col.episodes if e.get("commit")][-200:]  # committed runs (--commit-frac): c_* below
        rs = [e for e in col.episodes if e.get("start_floor") and "practice" not in e][-200:]  # boss restarts
        pf = [(e["start_group"], e["practice"]) for e in col.episodes[-1500:] if "practice" in e]  # single fights
        b2 = [e["player_won"] for e in rs if e.get("start_group", 0) == self.a.acts + 1]  # ... at Ascension 10's second final boss
        el = [e["floor"] > e["start_floor"] + 1 for e in rs if e.get("start_group", 0) > 4]  # ... at an Elite
        rs = [e for e in rs if e.get("start_group", 0) <= self.a.acts]  # restart_pass: at an act's (first) boss, as before
        row = {"update": self.upd, "steps": self.steps,
               "sps": (self.steps - self.steps0) / (time.time() - self.t0),
               "episodes": self.episodes + len(col.episodes),
               "win": float(np.mean([e["player_won"] for e in eps])) if eps else None,
               "floor": float(np.mean([e["floor"] for e in eps])) if eps else None,
               **({"restart_pass": float(np.mean([e["floor"] > e["start_floor"] + 1 for e in rs])),
                   "restarts": len(rs)} if rs else {}),
               **({"boss2_win": float(np.mean(b2)), "boss2_n": len(b2)} if b2 else {}),
               **({"elite_pass": float(np.mean(el)), "elite_n": len(el)} if el else {}),
               **({"pf_n": len(pf), **{f"pf_a{g}": float(np.mean([w for h, w in pf if h == g])) for g in sorted({h for h, _ in pf})}} if pf else {}),
               # committed runs: win, floor, share of (fight, committed card) pairs where the card was played,
               # share of the committed cards the deck still holds at the end, and of those it had to take when offered
               **({"c_win": float(np.mean([e["player_won"] for e in cs])), "c_floor": float(np.mean([e["floor"] for e in cs])),
                   "c_play": sum(e["commit_paid"] for e in cs) / max(1, sum(e["commit_fights"] * e["commit"] for e in cs)),
                   "c_held": sum(e["commit_held"] for e in cs) / sum(e["commit"] for e in cs),
                   "c_took": (lambda f: sum(e["commit_held"] for e in f) / sum(e["commit"] for e in f) if f else None)(
                       [e for e in cs if not e["commit_start"]]), "c_n": len(cs)} if cs else {}),
               **stats, **resources()}
        self.log.write(json.dumps(row) + "\n")
        self.log.flush()
        for k, v in row.items():
            if isinstance(v, (int, float)) and k not in ("update", "steps"):
                self.tb.add_scalar(k, v, self.steps)
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        meta = dict(steps=self.steps, update=self.upd, episodes=row["episodes"], kind=self.kind,
                    init=getattr(self.a, "init", None), teacher=getattr(self.a, "teacher", None), state=self.state)
        stop = os.path.join(self.a.out, "STOP")
        asked, short = os.path.exists(stop), row["free_gb"] < self.a.min_free_gb
        if self.upd % LAST_EVERY == 0 or asked or short or self.done():
            save(self.model, os.path.join(self.a.out, "last.pt"), opt=self.opt, **meta)
            if self.beside:
                save(*self.beside, steps=self.steps)
        if self.upd % self.a.save_every == 0:
            save(self.model, os.path.join(self.a.out, f"{self.kind}_{self.steps}.pt"), **meta)
        if asked:
            os.remove(stop)
            # for keep_running.ps1: which launch was stopped (stdout.log may be replaced before it looks)
            try:
                shutil.copyfile(os.path.join(self.a.out, "pid.txt"), os.path.join(self.a.out, "STOPPED"))
            except OSError:
                pass
            print("STOP file found: checkpoint saved, continue with --resume", flush=True)
            return False
        drop = max(0, len(col.episodes) - KEEP_EPISODES)  # 160,000 runs with their decks took 0.6 GB by the end of a
        del col.episodes[:drop]                           # 40M-step branch (12-22)
        self.episodes += drop
        if short:
            print(f"STOP: {row['free_gb']:.1f} GB RAM free < --min-free-gb {self.a.min_free_gb}; "
                  f"checkpoint saved, continue with --resume", flush=True)
            return False
        return True

    def close(self) -> None:
        self.log.close()
        self.tb.close()


def half_precision(dev: str):
    """--amp: bf16 autocast around a whole update. The weight cache has to be off: autocast otherwise keeps the bf16
    copies it made at the first forward until the block ends, and optimizer steps inside the block do not refresh
    them. So it was from 12-11 (long1, update 50) to 12-22 in every run with --amp: all 16 steps of an update were
    computed at the weights from before it. The clip, --kl-stop and --kl-target saw a policy that hardly moved, the
    learning rate went to its cap, steps overshot (the value loss jumped from 0.07 to 0.19 when --amp came on), and the
    share of silent units went from 25-35% to 60-90% within 5M steps; without --amp it had stayed at 20-35% for 7.4M."""
    return torch.autocast(dev, torch.bfloat16, cache_enabled=False)


def _groups(state) -> list[int]:
    """Parameters per group of an optimizer's state_dict (AdamMuon's is a list of two)."""
    return [len(g["params"]) for o in (state if isinstance(state, list) else [state]) for g in o["param_groups"]]


class StackedMuon(torch.optim.Muon):
    """The same steps with the matrices of one shape in one stack: the encoder's 24 in 4 stacks, 0.14 s less an update (12-24)."""

    @torch.no_grad()
    def step(self) -> None:
        for g in self.param_groups:
            same = defaultdict(list)
            for q in g["params"]:
                if q.grad is not None:
                    same[q.shape].append(q)
                    if "momentum_buffer" not in self.state[q]:
                        self.state[q]["momentum_buffer"] = torch.zeros_like(q)
            a, b, c = g["ns_coefficients"]
            for shape, qs in same.items():
                grads, held = [q.grad for q in qs], [self.state[q]["momentum_buffer"] for q in qs]
                torch._foreach_lerp_(held, grads, 1 - g["momentum"])
                x = torch.stack(torch._foreach_lerp(grads, held, g["momentum"])).to(torch.bfloat16)  # (nesterov)
                x = x.mT if shape[0] > shape[1] else x
                x = x / torch.linalg.vector_norm(x, dim=(1, 2), keepdim=True).clamp(min=g["eps"])
                for _ in range(g["ns_steps"]):
                    gram = x @ x.mT
                    x = torch.baddbmm(x, torch.baddbmm(gram, gram, gram, beta=b, alpha=c), x, beta=a)
                x = x.mT if shape[0] > shape[1] else x
                torch._foreach_add_(qs, list(x.float().unbind()), alpha=-g["lr"] * 0.2 * max(shape) ** 0.5)


class AdamMuon:
    """Muon (torch.optim.Muon: each step's momentum matrix made orthogonal, so no few directions take it all) for the
    encoder's weight matrices, Adam for the rest; one optimizer to the trainer. AlphaDefect trained the Ironclad this way
    from scratch (Muon at twice Adam's learning rate); match_rms_adamw: steps as long as Adam's at the same rate."""

    def __init__(self, model, lr: float, muon_lr: float):
        train = [(n, q) for n, q in model.named_parameters() if q.requires_grad]
        hidden = [q for n, q in train if n.startswith("enc.") and q.ndim == 2]
        rest = [q for n, q in train if not (n.startswith("enc.") and q.ndim == 2)]
        self.parts = [torch.optim.AdamW(rest, lr=lr, weight_decay=0.0),
                      StackedMuon(hidden, lr=muon_lr, weight_decay=0.0, adjust_lr_fn="match_rms_adamw")]

    @property
    def param_groups(self) -> list[dict]:
        return [g for o in self.parts for g in o.param_groups]

    def zero_grad(self) -> None:
        for o in self.parts:
            o.zero_grad()

    def step(self) -> None:
        for o in self.parts:
            o.step()

    def state_dict(self) -> list[dict]:
        return [o.state_dict() for o in self.parts]

    def load_state_dict(self, state: list[dict]) -> None:
        for o, x in zip(self.parts, state, strict=True):
            o.load_state_dict(x)
            for s in o.state.values():  # on the card, where a checkpoint puts Adam's counters, a step waited for it 156 times to read them
                if "step" in s:
                    s["step"] = s["step"].cpu()


def ppo(a) -> None:
    # The learner's CPU work is small tensors; with the default thread count each of its two threads kept a
    # team of OpenMP workers spinning: 15.7 cores for nothing (12-18, 32 engines; same steps per second with 1).
    torch.set_num_threads(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    hl = dict(hl_bins=a.hl_bins, hl_range=[float(x) for x in a.hl_range.split(",")]) if getattr(a, "hl_bins", 0) else {}
    if getattr(a, "priv_critic", False):  # the engines this process starts send the draw order (sts2-cli-priv)
        hl["priv"] = True
        os.environ["STS2_PRIVILEGED"] = "1"
    if getattr(a, "pick_gain", False):
        hl["gain"] = True
    if (hl.get("gain") and not a.ooc_chain) or (getattr(a, "pick_all", False) and not hl.get("gain")):
        raise SystemExit("--pick-all needs --pick-gain, --pick-gain needs --ooc-chain")
    if a.keep and a.floor:
        raise SystemExit("--keep takes the place of --floor: give one of them")
    if (getattr(a, "fight_temp", 1.0) != 1 or getattr(a, "ooc_temp", 1.0) != 1 or getattr(a, "act_mean", 0)) and not a.overlap:
        raise SystemExit("--fight-temp, --ooc-temp and --act-mean need --overlap: without it the workers play the plain policy")
    if a.keep or a.keep_card or a.keep_event:  # by cand_flag (rollout_worker.least)
        if a.floor_commit > 0.4:  # two promised cards on one screen and the others' floors have to stay below 1 together
            raise SystemExit("--floor-commit with --keep: 0.4 at most")
        a.keep = tuple([0.0] + [{"card": a.keep_card, "event": a.keep_event, "commit": a.floor_commit or a.keep}.get(k, a.keep) for k in KEEP_ALIVE])
    model = load(a.init, dev, hl) if a.init else EntityPolicy(**SIZES[a.size], **hl).to(dev)
    ref = getattr(a, "anchor", None) or a.init  # a fork from a later checkpoint can keep its parent's anchor
    follow, ema_file = getattr(a, "prior_ema", 0.0), os.path.join(a.out, "ema.pt")
    if follow and a.resume and os.path.exists(ema_file):
        ref = ema_file
    anchor = load(ref, dev).eval() if ref and (a.anchor_coef > 0 or a.teach or getattr(a, "prior", False)) else None
    if follow and (not getattr(a, "prior", False) or anchor.config != model.config):
        raise SystemExit("--prior-ema needs --prior and an --anchor of the learner's own kind")
    critic = load(a.critic, dev).eval() if getattr(a, "critic", None) else None
    if a.teach and not (a.overlap and anchor):
        raise SystemExit("--teach needs --overlap (the teacher plays in the actor's place) and --anchor, the teacher")
    if a.freeze_cand_values:  # control run: the per-candidate engine values stay unused (weights stay 0)
        model.cand_num.requires_grad_(False)
    if not a.obs_v3:  # observation v3 stays unused unless asked for (its layer stays 0): older runs resume unchanged
        model.num3.requires_grad_(False)
    model.critic_pull = getattr(a, "critic_pull", 1.0)
    opt = (AdamMuon(model, a.lr, a.muon) if a.muon else
           torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=a.lr, weight_decay=0.0))
    run = Run(a, model, opt, "ppo")
    if a.reset_value:  # e.g. a critic fit to the WaterfallGiant ~2e6 rewards (fixed in cae953b): start it over
        for m in model.value:
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
        torch.nn.init.zeros_(model.value[-1].weight)
        torch.nn.init.zeros_(model.value[-1].bias)
        for p in model.value.parameters():
            opt.state.pop(p, None)  # Adam's moments saw the huge errors too
    cur = (Curriculum(run.state, os.path.join(a.out, "ascension.json"), a.asc_win, a.asc_games)
           if getattr(a, "asc_curriculum", False) else None)  # before the workers start: they read its file
    later = LongRun(run.state, a.long_run, a.long_run_from) if getattr(a, "long_run", 0) else None
    # --overlap: an actor copy of the model plays all the time while the learner updates (SharedCollector);
    # it takes the new weights after each update, and PPO's ratio uses the log-probabilities it played with.
    actor = copy.deepcopy(model).eval() if a.overlap else model
    actor.half = a.overlap and a.amp and dev == "cuda"  # as the learner computes
    if teach_phase(a, run.steps) == 1:
        actor.load_state_dict(anchor.state_dict())
    stay = 0.5 ** (1 / a.act_mean) if getattr(a, "act_mean", 0) else 0.0  # --act-mean: the share of its weights the actor keeps at an update
    if stay:
        run.beside = (actor, os.path.join(a.out, "actor.pt"))
        if a.resume and os.path.exists(run.beside[1]):
            actor.load_state_dict(load(run.beside[1], dev).state_dict())
    held = {0: actor.alive_bias.clone()} if a.overlap else None  # see _ppo_update
    if a.overlap:
        import sys
        # the acting thread gives the interpreter away ~20 times per forward (GPU copies, waits); at the
        # default 5 ms the learner thread could keep it that long each time
        sys.setswitchinterval(2e-4)
        os.environ.setdefault("STS2_HANG_STACKS", os.path.join(a.out, "engine_hangs.txt"))  # see GameClient._dump_stacks
        if a.own_cores:  # the workers and their engines inherit it
            import psutil
            psutil.Process().cpu_affinity(list(range(2 * a.own_cores, os.cpu_count())))
        col = SharedCollector(a.envs, _env_kwargs(a), run.seed, getattr(a, "explore_eps", 0.0), actor, a.rollout,
                              a.infer_wait_ms, a.infer_frac, threads=a.infer_threads, keep=a.keep, per_process=a.engines_per_worker,
                              temps=(getattr(a, "fight_temp", 1.0), getattr(a, "ooc_temp", 1.0)))
        if a.own_cores:
            psutil.Process().cpu_affinity(list(range(2 * a.own_cores)))
        col.strict = a.alternate and not a.play_on
    else:
        col = Collector(a.envs, _env_kwargs(a), run.seed, getattr(a, "explore_eps", 0.0), a.keep)
    if getattr(a, "priority", "normal") != "normal":
        # The acting thread is what 32 engines wait for: alone its forward takes 0.9 ms, in training 1.4 ms
        # (12-21), descheduled among 64 busy engine and worker processes. Set after the workers started:
        # on Windows a child of a NORMAL / ABOVE / HIGH parent starts at NORMAL whatever the parent's class.
        import psutil
        psutil.Process().nice({"above": psutil.ABOVE_NORMAL_PRIORITY_CLASS, "high": psutil.HIGH_PRIORITY_CLASS}[a.priority])
    print(f"PPO {n_params(model):,} parameters, {a.envs} engines, {dev}", flush=True)
    seen = 0  # episodes the curriculum has counted
    start = copy.deepcopy(model).eval() if a.save_every else None  # what health() measures the policy's way from

    def rollout():
        t = time.time()
        actor.eval()
        trajs = col.collect(actor, a.rollout)
        with torch.no_grad():
            idx = list(col.obs)
            _, v = actor(collate([col.obs[i] for i in idx], dev))
            last = dict(zip(idx, v.tolist()))
        return trajs, last, time.time() - t

    amp = half_precision(dev) if a.amp and dev == "cuda" else contextlib.nullcontext()

    def update(data, obs):
        with amp:  # --amp: bf16 learner, ~2x faster; logits differ from fp32 by < 0.05, gradient cosine 0.9997
            out = _ppo_update(model, opt, data, a, dev, anchor, obs=obs, value_only=run.upd < a.value_warmup, steps=run.steps,
                              held=None if teach_phase(a, run.steps) else held)  # the pupil learns the teacher's play, offsets included
        if follow:
            drift(anchor, model, follow)
            if (run.upd + 1) % a.save_every == 0:
                save(anchor, ema_file, steps=run.steps)
        if dev == "cuda":  # pieces of many shapes fragment the allocator's cache (2 -> 12 GB reserved for 3 GB
            torch.cuda.empty_cache()  # used), and on Windows that cache is held in system RAM too
        return out

    try:
        cut_t = time.time()
        while not run.done():
            t = time.time()
            trajs = data = obs = None  # the last rollout goes before the next one arrives, not after
            if a.overlap:  # the engines play on (--alternate: until the update): labels, advantages and the checkpoint happen meanwhile
                trajs, last, parts, count = col.cut()
                obs, parts = Flat(parts, dev), None
                wait_s, collect_s, cut_t = time.time() - t, time.time() - cut_t, time.time()
                failed = [t["ep"] for tr in trajs.values() for t in tr if "ep" in t and t["ep"].get("engine_error")]
                if failed:  # what the engine was asked when it failed (env.py), for the next fix
                    with open(os.path.join(a.out, "engine_errors.jsonl"), "a", encoding="utf-8") as f:
                        f.writelines(json.dumps({"update": run.upd + 1, **ep}, ensure_ascii=False) + chr(10) for ep in failed)
            else:
                trajs, last, collect_s = rollout()
                obs = flat([t["obs"] for tr in trajs.values() for t in tr], dev)
            t = time.time()
            if getattr(a, "aux_boss", 0):
                _boss_labels(trajs)
            priv = _priv_values(model, trajs, obs, amp) if getattr(a, "priv_critic", False) else {}
            cut = getattr(a, "cut_fights", False)
            if cut and getattr(a, "commit_frac", 0):
                priv["promised_ends"] = _promise_free_ends(model, trajs, obs, amp)
            credit = ((lambda tr, end: _gae_two_chains(tr, end, a.gamma, a.lam, a.lam_ooc, a.lam_pick, cut, a.lam_fight)) if getattr(a, "ooc_chain", False)
                      else (lambda tr, end: _gae(tr, end, a.gamma, a.lam, cut)))
            data, judged = _critic_credit(critic, trajs, last, obs, amp, credit, a.critic_judge, a.critic_teach) if critic else (credit(trajs, last), {})
            if later:
                judged.update(later.add(trajs))
            if cut:  # how a fight's last decision looks on average: below 0 the two value heads disagree there and dragging on pays
                ends = [t["adv"] for tr in trajs.values() for t, u in zip(tr, tr[1:]) if t["combat"] and not u["combat"] and not t["done"]]
                judged["fight_end"] = float(np.mean(ends)) if ends else None
            teach = teach_phase(a, run.steps)
            if teach:  # straight down from --teach-lr to --lr, after five updates of warm-up
                for g in opt.param_groups:
                    g["lr"] = (a.lr + (a.teach_lr - a.lr) * (1 - run.steps / a.teach)) * min(1.0, (run.upd + 1) / 5)
            if a.overlap and a.play_on:
                col.hold = True
            stats = {**update(data, obs), **priv, **judged, **({"teach": teach} if teach else {})}
            update_s = time.time() - t
            warm = run.upd < a.value_warmup or teach  # nothing steers the offsets or the learning rate yet
            # Before the actor takes the weights: it plays the next rollout with the offsets the next update reads.
            # One step behind (until 12-19) a rising offset started each played flagged choice at a ratio above the
            # clip, where only a negative advantage has a gradient: the policy's own logit fell as fast as the
            # offset rose (Elite: offset 0 -> 20 in 30 updates at p = 0.02, then p = 0.7 while it fell back; card
            # removal: to the cap within 120 updates, p = 0.0003 since). gap_<option> in the log is that start.
            if getattr(a, "floor", 0) > 0 and not warm:
                hold_all_open(model.alive_bias, stats, a)
            if a.overlap:
                with col.lock:
                    if teach_phase(a, run.steps + len(data)) != 1:  # else the teacher plays on
                        if stay:
                            drift(actor, model, 1 - stay)
                        else:
                            actor.load_state_dict(model.state_dict())  # in place: the actor's CUDA graphs stay valid
                        col.version += 1
                        held[col.version] = actor.alive_bias.clone()
                        held.pop(col.version - 20, None)  # a late worker hands over 10 cuts later at most
                col.hold = False
                stats["wait_collect_s"] = wait_s  # the learner waiting for the rollout
                f = max(count["fwd"], 1)
                stats["rows_per_fwd"], stats["paused_s"] = count["rows"] / f, count["paused_s"]
                stats.update({k.replace("t_", "ms_"): 1000 * v / f for k, v in count.items() if k.startswith("t_")})
                stats.update({k: v for k, v in count.items() if k.startswith("w_") or k in ("step_max_s", "cut_s", "engine_errors", "late")})
            stats["collect_s"], stats["update_s"] = collect_s, update_s
            stats["r_absmax"] = max(abs(x["reward"]) for ts in trajs.values() for x in ts)
            if getattr(a, "stall_turns", 0):
                stats["stalls"] = sum(bool(x["ep"].get("stalled")) for ts in trajs.values() for x in ts if "ep" in x)
            if a.kl_target > 0 and not warm:  # keep the per-update policy change near a target (idea from SpireZero, own code)
                # one update counts for at most 3x the target: a single outlier (0.27 from data that came a
                # cut late, 12-18) otherwise held the learning rate at its minimum for the next 30 updates
                kl = min(stats["approx_kl"], 3 * a.kl_target)
                ema = run.state.get("kl_ema")
                run.state["kl_ema"] = ema = kl if ema is None else 0.9 * ema + 0.1 * kl
                for g in opt.param_groups:
                    g["lr"] = adapt_lr(g["lr"], ema, a.kl_target, a.kl_gain, a.lr_min, a.lr_max)
            stats["lr"] = opt.param_groups[0]["lr"]
            if getattr(a, "restart_learn", 0) and run.upd % 10 == 0:
                stats["saves_scored"] = score_boss_saves(anchor if teach else model, os.path.join(a.out, "boss_saves"), dev)
            if cur is not None:
                stats.update(cur.update(col.episodes[seen:]))
            if start is not None and run.upd % a.save_every == 0:
                stats.update(health(model, obs, start))
            if not run.end_update(len(data), col, **stats):
                break
            seen = len(col.episodes)  # after end_update: it drops the oldest
        if run.done():
            print("DONE: --steps reached", flush=True)
    finally:
        col.close()
        run.close()


@torch.no_grad()
def health(model, obs: Flat, start, n: int = 512) -> dict:
    """Does the network still learn, and does the policy get anywhere? On n decisions of this rollout:
    dorm_<place>: share of hidden units whose mean |activation| is at most 0.1 of their layer's mean (Sokar et al.
    2023), in the layers' MLPs (l0..) and the heads; srank: directions that hold 99% of the global feature's singular
    values; res: length of the last layer's residual stream; w_rms: size of the layers' weights; kl_start, same_start: distance
    from the policy *start* (this launch's first one), which stays flat when the policy circles.
    (12-22: 63-81% of the units of layers 1-5 and 94% of the value heads' had been silent since the first 5.5M steps
    of PPO on 12-11, and nothing in the log showed it.)"""
    spots = {f"l{i}": layer.linear2 for i, layer in enumerate(model.enc.layers)}
    spots.update(score=model.score[2], value=model.value[2], value_ooc=model.value_ooc[2])
    seen: dict = {}
    hooks = [m.register_forward_pre_hook(lambda _, x, k=k: seen.__setitem__(k, x[0].float())) for k, m in spots.items()]
    hooks.append(model.norm.register_forward_hook(lambda _, x, y: seen.update(res=x[0].float(), g=y[:, 0].float())))
    model.train()  # in eval mode a TransformerEncoderLayer may take a fast path that skips its parts
    total, count, g, res, kl, same = {}, Counter(), [], 0.0, 0.0, 0
    try:
        ids = np.random.permutation(len(obs))[:n]
        for piece in chunks(ids, obs.n_tok):
            b = obs.batch(piece)
            now = torch.log_softmax(model(b)[0].float(), -1)
            ref = torch.log_softmax(start(b)[0].float(), -1)
            kl += torch.where(b["cand_mask"], ref.exp() * (ref - now), torch.zeros_like(now)).sum().item()
            same += (ref.argmax(-1) == now.argmax(-1)).sum().item()
            combat = in_fight(b)
            where = {"score": b["cand_mask"], "value": combat, "value_ooc": ~combat}
            for k in spots:
                h = seen[k][where.get(k, b["tok_mask"])]
                total[k] = total.get(k, 0) + h.abs().sum(0)
                count[k] += len(h)
            g.append(seen["g"])
            res += seen["res"][b["tok_mask"]].norm(dim=-1).mean().item() * len(piece) / len(ids)
    finally:
        for h in hooks:
            h.remove()
    out = {}
    for k in spots:
        if count[k]:
            m = total[k] / count[k]
            out["dorm_" + k] = (m <= 0.1 * m.mean()).float().mean().item()
    sv = torch.linalg.svdvals(torch.cat(g))
    out["srank"] = int((torch.cumsum(sv, 0) / sv.sum() < 0.99).sum()) + 1
    w = [q for q in model.enc.parameters() if q.dim() > 1]
    out["w_rms"] = float((sum((q.detach().float() ** 2).sum() for q in w) / sum(q.numel() for q in w)).sqrt())
    return {**out, "res": res, "kl_start": kl / len(ids), "same_start": same / len(ids)}


def hold_open(bias: float, p: float, floor: float, gain: float = 0.5, max_step: float = 2.0) -> float:
    """--floor: the logit offset of an entities.KEEP_ALIVE option after one update in which the policy gave
    it the mean probability *p* where it was offered. The offset moves by gain * log(floor / p), at most
    max_step, and never below 0: it climbs until the option is tried about *floor* of the time, and
    gives way again as the policy's own logits rise, so it ends at 0 once the policy wants the option.
    No reward is attached: what the option earns decides whether PPO takes it up.
    (A loss term for the same purpose overshot: Adam's momentum carried 5% to 60% in two updates, 12-18.)"""
    step = gain * (np.log(floor) - np.log(max(p, 1e-9)))
    return float(min(max(bias + min(max(step, -max_step), max_step), 0.0), 20.0))


def hold_all_open(offsets, stats: dict, a) -> None:
    """After an update: move each KEEP_ALIVE option's offset by the probability it had (stats p_<option>) and log it.
    --floor is for all of them but "commit", which has its own, much higher one: a committed card is to be taken."""
    for i, name in enumerate(KEEP_ALIVE, start=1):
        floor = getattr(a, "floor_commit", 0.0) if name == "commit" else a.floor
        if floor > 0 and "p_" + name in stats:
            offsets[i] = hold_open(float(offsets[i]), stats["p_" + name], floor, a.floor_gain)
        stats["bias_" + name] = float(offsets[i])


def teach_phase(a, steps: int) -> int:
    """--teach: a new network takes over from --anchor, its teacher. 1 = the teacher plays and the pupil learns its
    choices and its critic's values; 2 = the pupil plays, still only imitates (its own mistakes lead it to places the
    teacher does not visit) and its critic learns what its own runs earn; 0 = PPO, as without --teach. A pupil that has
    learned before (--init) plays from the start."""
    n = getattr(a, "teach", 0)
    return 0 if steps >= n else 1 if steps < n / 2 and not getattr(a, "init", None) else 2


def anchor_coef(a, steps: int) -> float:
    """Weight of the KL to --anchor: 1, the only policy loss, while teaching; then --anchor-coef, which --anchor-decay
    takes to 0 in a straight line. (Kickstarting, Schmitt et al. 2018, table 2: a constant weight held the pupil at
    its teacher's level, one that fell to 0 took it half as far again; here the constant 0.03 halved the policy's way
    in 40M steps, 12-22.)"""
    since = steps - getattr(a, "teach", 0)
    if since < 0:
        return 1.0
    fade = getattr(a, "anchor_decay", 0)
    return a.anchor_coef * (max(0.0, 1 - since / fade) if fade else 1.0)


def adapt_lr(lr: float, kl: float, target: float, gain: float = 0.5, lo: float = 1e-6, hi: float = 1e-3,
             max_step: float = 1.5) -> float:
    """Scale lr by (target / kl)^gain, at most max_step-fold per update, within [lo, hi]."""
    f = min(max((target / max(kl, 1e-12)) ** gain, 1 / max_step), max_step)
    return min(max(lr * f, lo), hi)


# samples x tokens^2 per forward pass. On Windows the GPU memory a process holds is charged to the system's
# commit as well: with 512 * 96 * 96 an update held 6.5 GB on the GPU (0.7 GB between updates) and the commit
# charge stood at 42.3 of 44 GB during every update (12-18; a fork failed, background shells were reaped).
# 192 * 96 * 96: 2.9 GB, and the update itself took 5.9 s instead of 7.4. From 12-23 (the limit is 66 GB now, the observations
# are batched on the GPU): twice 96 * 96 * 96, 3.9 GB, 6.1 s instead of 6.9 for 65,536 samples; four times that 6.4.
ATTN_BUDGET = 2 * 96 * 96 * 96


def chunks(ids: np.ndarray, n_tok: np.ndarray, budget: int = ATTN_BUDGET) -> list[np.ndarray]:
    """Split a minibatch (indices into *n_tok*, the tokens of each sample) so each piece holds at most *budget* samples
    x tokens^2. A Crystal Sphere sample has ~300 tokens: padded into a whole 512 minibatch it took ~12 GB of GPU memory,
    and past the card's 16 GB the Windows driver spills into system RAM (the main process grew to 18 GB)."""
    ids = ids[np.argsort(n_tok[ids], kind="stable")]  # similar lengths pad less
    cuts, start = [], 0
    for i, t in enumerate(n_tok[ids].tolist()):
        if i > start and (i - start + 1) * t * t > budget:
            cuts.append(i)
            start = i
    return np.split(ids, cuts)


def flat(obs: list[dict], dev) -> Flat:
    return Flat([flatten(obs)], dev)


@torch.no_grad()
def drift(mean, model, step: float) -> None:
    """A running mean of the learner's weights goes the share *step* of the way to the newest."""
    for p, q in zip(mean.state_dict().values(), model.state_dict().values()):
        p.copy_(torch.lerp(p, q, step) if p.is_floating_point() else q)


def draw_surprises(adv: np.ndarray, logp: np.ndarray, miss: np.ndarray, share: float) -> tuple[np.ndarray, np.ndarray]:
    """--learn-share: the decisions an update learns from and what each counts. A decision's gradient is about as long as its surprise:
    for the policy the credit (*adv*, scaled) times how unsure the choice was, for the critic what it missed the return by (*miss*).
    Each is drawn with a chance in proportion to that (the largest for sure) and counts 1 / its chance, so that on average the update is the one
    of all decisions. Generals.io (arXiv 2606.23348) and Stratego (arXiv 2511.07312) keep the largest |credit| alone: there an option with many
    small gains and a rare large loss looks bad whatever its mean."""
    # 0.1 and 0.03: at 490M half of the decisions drawn so add 0.20 of a rollout's own noise to the policy in fights and 0.44 to the critic (12-28)
    s = np.abs(adv) * (1 - np.exp(logp)) + 0.1 * np.abs(miss) / (miss.std() + 1e-8) + 0.03
    n, p = share * len(s), np.zeros(len(s))
    sure = p > 0
    while not sure.all():  # those that would get more than 1 get 1, the rest share what is left
        p[~sure] = s[~sure] * (n - sure.sum()) / s[~sure].sum()
        if (p <= 1).all():
            break
        sure |= p >= 1
        p[sure] = 1
    order = np.random.permutation(len(s))
    at = np.floor(np.concatenate([[0], p[order].cumsum()]) + np.random.random())  # one start, equal steps: always n of them
    ids = order[np.diff(at) > 0]
    return ids, len(ids) / len(s) / p[ids]


def _expected_gain(model, obs: Flat, ids: np.ndarray, k: torch.Tensor, offsets) -> tuple[torch.Tensor, torch.Tensor]:
    """At the decisions *ids*, before the update: what the gain head expects of the policy's mix of candidates, and of the
    one played (*k*), [all steps]."""
    mix, own = torch.zeros(len(k), device=k.device), torch.zeros(len(k), device=k.device)
    with torch.no_grad():
        for part in chunks(ids, obs.n_tok):
            b, sel = obs.batch(part), torch.as_tensor(part, device=k.device)
            logits, *_, g = model({**b, "bias": offsets[sel]} if offsets is not None else b, gains=True)
            mix[sel] = (torch.softmax(logits.float(), -1) * g.float()).sum(-1)
            own[sel] = g.float().gather(1, k[sel][:, None]).squeeze(1)
    return mix, own


def _scaled(adv: torch.Tensor, place: torch.Tensor, spread: float | None = None) -> torch.Tensor:
    """Advantages with mean 0 and size 1 (or in units of *spread*), each *place* by itself; a place with few steps (200: half
    and half, on the log scale) leans on the size of all."""
    whole, out = adv.std() + 1e-8, adv.clone()
    for p in place.unique():
        m = place == p
        x, size = adv[m] - adv[m].mean(), adv[m].std() + 1e-8
        if len(x) < len(adv):
            size = whole * (size / whole) ** (len(x) / (len(x) + 200)) if len(x) > 1 else whole
        out[m] = x / (spread or size)
    return out


def _ppo_update(model, opt, data, a, dev, anchor, value_only: bool = False, steps: int = 0, held: dict | None = None,
                obs: Flat | None = None) -> dict:
    """*obs*: the observations of the steps in *data*, in their order (None: the steps hold them). *held*: the KEEP_ALIVE
    offsets each version of the acting weights played with. With --overlap the first part of a
    rollout was played before the last update; read with today's offset, a played Elite or removal would start at a ratio
    past the clip because the offset had moved, not the policy."""
    if obs is None:
        obs = flat([t["obs"] for t in data], dev)
    model.train()
    teach = teach_phase(a, steps)
    pull = anchor_coef(a, steps) if anchor is not None and not value_only else 0.0
    prior = getattr(a, "prior", False) and not (value_only or teach)
    adv = torch.tensor([t["adv"] for t in data])
    grp = torch.tensor([t.get("ooc", False) for t in data])
    # --norm-rooms: a win is worth 4, a fight of act 1 a few hundredths: scaled together, the last bosses set the size of a step
    place = torch.tensor([2 * (t.get("act") or 0) + bool(t.get("at_boss")) for t in data])
    rooms = {i: f"{i // 2 + 1}{'b' * (i % 2)}" for i in sorted(set(place[~grp].tolist()))}  # act 1 "1", its boss "1b", ...
    where = torch.where(grp, 7, place).to(dev)
    ret = torch.tensor([t["ret"] for t in data], dtype=torch.float32)
    k_all = torch.tensor([t["k"] for t in data], device=dev)  # built once, indexed per piece
    ver = torch.tensor([t.get("ver", 0) for t in data])
    offsets = None
    if held:
        keys = sorted(held)
        offsets = torch.stack([held[k] for k in keys]).to(dev)[torch.searchsorted(torch.tensor(keys), ver).to(dev)]
    val = torch.tensor([t.get("value", t["ret"] - t["adv"]) for t in data], dtype=torch.float32)
    ev = {}  # how much of the returns' variance the critic that played foresaw: 1 = all of it, 0 = no better than their mean
    gain_goal, pick_all = None, 0.0
    if getattr(model, "gain", None) is not None and grp.any():  # --pick-gain: the change behind a pick, less what the policy's mix was
        gain_goal, mask = adv.to(dev, torch.float32), grp.to(dev)  # expected to bring: the value reads the same run differently on
        mix, own = _expected_gain(model, obs, np.flatnonzero(grp.numpy()), k_all, offsets)  # each kind of screen, whatever is picked
        own -= mix  # how much better than the mix the head thinks the pick
        left, parts = gain_goal[mask], []
        for name, x in (("ev_mix", mix[mask]), ("ev_pick", own[mask])):  # of each as much as lowers the noise (a slope, 0 to 1): a
            c = float(((left - left.mean()) * (x - x.mean())).mean() / (x.var(correction=0) + 1e-8))  # young value moves faster
            parts.append(min(max(c, 0.0), 1.0))  # than the head can follow. ev_...: the share of the noise left that it foresaw
            if name == "ev_mix":
                spread = float((left - parts[0] * x).std()) + 1e-8
            before, left = left.var() + 1e-8, left - parts[-1] * x
            ev[name] = 1 - float(left.var() / before)
        pick_all = parts[1] if getattr(a, "pick_all", False) else 0.0
        adv = torch.where(grp, adv - (parts[0] * mix + pick_all * own).cpu(), adv)
    for name, g in (("ev_ooc", grp), ("ev_combat", ~grp)):  # --ooc-chain: the two chains are normalized apart
        if g.sum() > 1:
            ev[name] = 1 - float((ret[g] - val[g]).var() / (ret[g].var() + 1e-8))
            if name == "ev_ooc":
                ev["adv_ooc"] = float(adv[g].std())
            if name == "ev_combat":
                ev |= {f"adv_{r}": float(adv[g & (place == i)].std(correction=0)) for i, r in rooms.items()}
            adv[g] = _scaled(adv[g], place[g] if getattr(a, "norm_rooms", False) else place[g] * 0, spread if name == "ev_ooc" and pick_all else None)
    heavy = getattr(a, "ooc_weight", 1.0)  # --ooc-weight: the entropy bonus outside fights grows with it (below)
    adv[grp] *= heavy
    adv = adv.to(dev)
    logp_old = torch.tensor([t["logp"] for t in data], device=dev)
    ret_all = ret.to(dev)
    fresh = (ver == ver.max()).float().to(dev)  # played by the newest weights: how far *this* update moves them is read here
    aux_coef = getattr(a, "aux_boss", 0.0)
    hl = bool(getattr(model, "hl_bins", 0))
    chosen, counts, W = np.arange(len(data)), None, 1.0  # W: what each decision of a piece counts
    if getattr(a, "learn_share", 1.0) < 1 and not (value_only or teach):
        if hl or gain_goal is not None:
            raise SystemExit("--learn-share: not with --hl-bins or --pick-gain")
        chosen, w_np = draw_surprises(adv.cpu().numpy(), logp_old.cpu().numpy(), (ret - val).numpy(), a.learn_share)
        counts = torch.zeros(len(data), device=dev)
        counts[torch.as_tensor(chosen, device=dev)] = torch.as_tensor(w_np, dtype=torch.float32, device=dev)
    priv = bool(getattr(model, "priv", False))
    boss_all = torch.tensor([t.get("boss", -1.0) for t in data], device=dev) if aux_coef else None
    # Sums stay on the GPU and are read once per minibatch (the KL stop) and once at the end: reading a number
    # waits for the GPU, and ten reads per piece kept the next piece's padding from overlapping with the
    # backward pass of this one (12-18: those waits were 47% of the learner's time, the padding 18%).
    alive = torch.zeros(2, 1 + len(KEEP_ALIVE), device=dev)  # per KEEP_ALIVE option: summed probability, candidates seen
    gap = torch.zeros_like(alive)  # ... where it was played, before the first step: summed log-ratio, samples
    kl2 = torch.zeros(2, 2, device=dev)  # in / out of combat: summed approx KL, samples
    kl8 = torch.zeros(2, 8, device=dev)  # the same by act and boss fight (*rooms*), 7 = out of combat
    lag = torch.zeros(2, device=dev)  # the same before the first step, where older weights played: the last update's move
    out: dict = defaultdict(lambda: torch.zeros((), device=dev))
    n = 0
    stop = False
    for _ in range(a.teach_epochs if teach else a.epochs):
        if stop:
            break
        order = np.random.permutation(chosen)
        # Equal pieces: a rollout a few samples over a multiple of --minibatch (every second one in long14) ended
        # in a minibatch of 1-16 samples, and Adam gave that one a step as long as the others'.
        for mb_ids in np.array_split(order, max(1, round(len(order) / a.minibatch))):
            opt.zero_grad()
            mb_kl = torch.zeros(2, device=dev)
            for ids in chunks(mb_ids, obs.n_tok):  # gradient accumulation: same step as one whole minibatch
                w = len(ids) / len(mb_ids)
                b, sel = obs.batch(ids), to_card(ids, adv.device)
                if counts is not None:
                    W = counts[sel]
                combat = in_fight(b)
                temp = torch.where(combat, getattr(a, "fight_temp", 1.0), getattr(a, "ooc_temp", 1.0))[:, None]
                res_m = model({**b, "bias": offsets[sel]} if held else b, aux=bool(aux_coef), dist=hl, plain=priv,
                              gains=gain_goal is not None)
                logits, value = res_m[0], res_m[1]
                boss_logit = res_m[2] if aux_coef else None
                i_vl = 2 + bool(aux_coef)  # then the value logits (--hl-bins), then the plain critic's (--priv-critic)
                k, keep, A = k_all[sel][:, None], getattr(a, "keep", 0.0), adv[sel]
                z, low = raised(logits.float() / temp, b["cand_flag"], keep)
                logp_all = mixed_log_softmax(z, b["explore"], getattr(a, "explore_eps", 0.0))
                logp = logp_all.gather(1, k).squeeze(1)
                if keep:  # --keep: a raised option's own logit is not lowered by its bad outcomes, nor by the others' good ones
                    hit = low.gather(1, k).squeeze(1)  # (they compete among themselves); a good outcome of its own lifts it
                    rest = torch.log_softmax(z.masked_fill(low, -1e9), -1).gather(1, k).squeeze(1)
                    logp = torch.where(hit, logp, logp.detach() + rest - rest.detach())
                    A = torch.where(hit, A.clamp(min=0), A)
                log_ratio = logp - logp_old[sel]
                ratio = torch.exp(log_ratio)
                pg = -(torch.min(ratio * A, ratio.clamp(1 - a.clip, 1 + a.clip) * A) * W).mean()
                goal = ret_all[sel]  # what the critic learns
                if pull or prior:
                    with torch.no_grad():
                        ref, ref_v = anchor(b)[:2]
                    ref = torch.log_softmax(ref, -1)
                    if teach == 1:  # the teacher's opinion: a rollout holds the outcomes of some 100 runs only
                        goal = ref_v
                vf = ((value - ret_all[sel]) ** 2 * W).mean()
                vloss = hl_loss(res_m[i_vl], goal, model.hl_edges) if hl else ((value - goal) ** 2 * W).mean()  # --hl-bins: cross-entropy
                if priv:  # the plain heads (the actor's value; play without the draw order) learn the same returns
                    v0, vl0 = res_m[i_vl + hl], res_m[i_vl + hl + 1]
                    vf0 = ((v0 - ret_all[sel]) ** 2 * W).mean()
                    vloss = (vloss + (hl_loss(vl0, ret_all[sel], model.hl_edges) if hl else vf0)) / 2
                    out["vf_plain"] += w * vf0.detach()
                p = logp_all.exp()
                if pick_all:  # --pick-all: every candidate by what the head expects of it (the played one's surprise is in A)
                    d = pick_all * (res_m[-1].detach().float() - mix[sel][:, None])
                    pg = pg - (torch.where(b["cand_mask"], p * d, 0.0).sum(-1) * mask[sel]).mean() / spread
                ent_s = -torch.where(b["cand_mask"], p * logp_all, torch.zeros_like(p)).sum(-1)
                ent = (ent_s * W).mean()
                # out of combat (rewards, map, shop, events) a choice
                # pays off floors later, so it may get its own entropy bonus (--ent-coef-ooc)
                ooc = getattr(a, "ent_coef_ooc", None)
                coef = torch.where(combat, a.ent_coef, heavy * (a.ent_coef if ooc is None else ooc))
                flag, bonus = b["cand_flag"], ent_s  # flag: entities.KEEP_ALIVE options, their probability goes in the log (and to hold_open)
                if prior:
                    held_to = b["cand_mask"] & ~raised(ref, flag, keep)[1]  # what the teacher hardly ever took is --keep's to try out
                    q, t = (torch.log_softmax(x.masked_fill(~held_to, -1e9), -1) for x in (logits.float(), ref))
                    bonus = torch.where(held_to, q.exp() * (t.clamp(min=-7.0) - q), 0.0).sum(-1)  # -KL; a sure "never" weighs as 1 in 1,000
                    out["kl_prior"] -= w * bonus.detach().mean()
                loss = pg + a.vf_coef * vloss - (coef * bonus * W).mean()
                with torch.no_grad():
                    own = torch.softmax(logits.float(), -1)  # the policy's own, without --explore-eps
                    hot = F.one_hot(flag, alive.shape[1]).float()
                    alive += torch.stack([((own.unsqueeze(-1) * hot).sum(1).T * W).sum(1), (hot.sum(1).T * W).sum(1)])
                if value_only or teach:  # --value-warmup: fit the critic to new rewards before it steers the policy
                    loss = a.vf_coef * vloss
                if aux_coef:
                    y = boss_all[sel]
                    known = (y >= 0).float() * W  # a piece without a known label adds 0
                    bl = boss_logit.float()
                    aux = (F.binary_cross_entropy_with_logits(bl, y.clamp(min=0), reduction="none") * known).sum() / known.sum().clamp(min=1)
                    loss = loss + aux_coef * aux
                    out["aux_boss"] += w * aux.detach()
                    out["aux_boss_acc"] += w * ((((bl > 0).float() == y).float() * known).sum() / known.sum().clamp(min=1)).detach()
                if gain_goal is not None:
                    m = mask[sel].float()
                    miss = (res_m[-1].float().gather(1, k_all[sel][:, None]).squeeze(1) - gain_goal[sel]) ** 2
                    loss = loss + a.vf_coef * (miss * m).sum() / m.sum().clamp(min=1)
                if pull:
                    # the network's own choice, without --keep's floor: held against raised probabilities, an option the teacher gives
                    # less than the floor got the same push down at every step, however low its own score was (p12_copy, 12-23)
                    mine = mixed_log_softmax(logits.float(), b["explore"], getattr(a, "explore_eps", 0.0)) if keep else logp_all
                    kl = torch.where(b["cand_mask"], ref.exp() * (ref - mine), torch.zeros_like(p)).sum(-1)
                    fights = getattr(a, "anchor_combat", False) and not teach
                    kl = (kl * combat).sum() / combat.sum().clamp(min=1) if fights else kl.mean()
                    loss = loss + pull * kl
                    out["kl_anchor"] += w * kl.detach()
                    out["same_anchor"] += w * (ref.argmax(-1) == logits.argmax(-1)).float().mean()
                (w * loss).backward()
                with torch.no_grad():
                    out["pg"] += w * pg
                    out["vf"] += w * vf
                    if hl:
                        out["vf_ce"] += w * vloss
                    out["ent"] += w * ent
                    c = combat.float()
                    cw, rw = c * W, (1 - c) * W
                    out["ent_combat"] += w * (ent_s * cw).sum() / cw.sum().clamp(min=1)
                    out["ent_ooc"] += w * (ent_s * rw).sum() / rw.sum().clamp(min=1)
                    # how far this update moved the policy (k3 estimator) and how often clipping bit
                    kl_s, new, old = (ratio - 1) - log_ratio, fresh[sel] * W, (1 - fresh[sel]) * W
                    g = torch.stack([c, 1 - c]) * new  # the anchor holds the fights: the mean over all hides the rest
                    kl2 += torch.stack([(g * kl_s).sum(1), g.sum(1)])
                    kl8 += torch.stack([torch.zeros_like(kl8[0]).index_add_(0, where[sel], x) for x in (new * kl_s, new)])
                    if n == 0:  # no step yet: a played choice starts at the probability the actor gave it
                        lag += torch.stack([(kl_s * old).sum(), old.sum()])
                        played = F.one_hot(flag.gather(1, k_all[sel][:, None]).squeeze(1), alive.shape[1]).float()
                        gap += torch.stack([((log_ratio[:, None] * played).T * W).sum(1), (played.T * W).sum(1)])
                    mb_kl += torch.stack([(kl_s * new).sum(), new.sum()])
                    out["clipfrac"] += w * (((ratio - 1).abs() > a.clip).float() * W).mean()
            mb_kl = mb_kl[0] / mb_kl[1].clamp(min=1)
            out["approx_kl"] += mb_kl
            # the policy already moved this far: no more steps (the mean so far: without --alternate a minibatch has some 100
            # decisions of the newest weights, and one of them alone could pass the limit)
            if getattr(a, "kl_stop", 0) and not teach and float(kl2[0].sum() / kl2[1].sum().clamp(min=1)) > a.kl_stop:
                stop = True
                n += 1  # its stats are in out: count it for the averages, not in steps_taken
                break
            if value_only:  # the critic's heads only: through the trunk the value loss alone moved the policy
                for name, q in model.named_parameters():  # (a KL of 0.004 in one update, 12-18)
                    if not name.startswith(("value.", "value_ooc.", "priv_")):
                        q.grad = None
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            n += 1
    res = {**ev, **{k: float(v) / n for k, v in out.items()}}
    res["steps_taken"] = n - int(stop)
    res["kl_combat"], res["kl_ooc"] = (kl2[0] / kl2[1].clamp(min=1)).tolist()
    moved = (kl8[0] / kl8[1].clamp(min=1)).tolist()
    res |= {f"kl_{r}": moved[i] for i, r in rooms.items()}
    newest = max(held) if held else int(ver.max())  # engines that never wait: the data hold none of its rows
    res["stale"], res["kl_lag"] = float((ver < newest).float().mean()), float(lag[0] / lag[1].clamp(min=1))
    alive, gap = alive.tolist(), gap.tolist()
    for i, name in enumerate(KEEP_ALIVE, start=1):  # mean probability the policy gave each option where it was offered
        if alive[1][i]:
            res["p_" + name] = alive[0][i] / alive[1][i]
        if gap[1][i]:  # 0 = the learner reads the offset the actor played with
            res["gap_" + name] = gap[0][i] / gap[1][i]
    return res


def distill(a) -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    teacher = load(a.teacher, dev).eval()
    student = load(a.init, dev) if a.init else EntityPolicy(**SIZES[a.size]).to(dev)
    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=0.01)
    run = Run(a, student, opt, "distill")
    col = Collector(a.envs, _env_kwargs(a), run.seed, getattr(a, "explore_eps", 0.0))
    print(f"distill {n_params(teacher):,} -> {n_params(student):,} parameters, {a.envs} engines", flush=True)
    try:
        while not run.done():
            # The teacher acts at first (beta) and hands over to the student (DAgger).
            beta = max(0.0, 1.0 - run.steps / max(a.handover, 1))
            actor = teacher if np.random.rand() < beta else student.eval()
            trajs = col.collect(actor, a.rollout)
            obs = [t["obs"] for tr in trajs.values() for t in tr]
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
            if not run.end_update(len(obs), col, beta=beta, **{k: v / n for k, v in tot.items()}):
                break
    finally:
        col.close()
        run.close()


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
    p.add_argument("--pool", default="dev", choices=sorted(SEED_POOLS),
                   help="dev: for choosing checkpoints / settings; test: only for reported numbers")
    p.add_argument("--offset", type=int, default=0, help="first seed index in the pool")
    p.add_argument("--workers", type=int, default=16, help="engines in parallel")
    p.add_argument("--reuse-engine", action="store_true", help="one engine process per worker for all its runs")
    p.add_argument("--out", help="write per-seed results (JSON) here, e.g. results/eval/<name>.json")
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
        p.add_argument("--reuse-engine", action="store_true", help="one engine process per env for all its runs")
        p.add_argument("--steps", type=float, default=1e6)
        p.add_argument("--rollout", type=int, default=4096)
        p.add_argument("--epochs", type=int, default=3)
        p.add_argument("--minibatch", type=int, default=512)
        p.add_argument("--vf-coef", type=float, default=0.5)
        p.add_argument("--hl-bins", type=int, default=0,
                       help="HL-Gauss critic: value heads give logits over this many bins of the return, trained by "
                            "cross-entropy (0 = scalar critic, MSE); a scalar checkpoint's heads start at its values")
        p.add_argument("--hl-range", default="-4,12", help="--hl-bins: the return range the bins cover")
        p.add_argument("--priv-critic", action="store_true",
                       help="privileged critic: in fights the value heads also read the next cards of the draw pile "
                            "(engine sts2-cli-priv as STS2_CLI_DIR; this sets STS2_PRIVILEGED=1 for its engines); "
                            "the policy never does. Start the run with fork_run.py --priv")
        p.add_argument("--critic-pull", type=float, default=1.0,
                       help="share of the critic's and the boss head's gradient that reaches the body they share with the policy (their own "
                            "layers learn in full): a young critic errs much and pulled five times as hard as the policy (12-23)")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--resume", action="store_true", help="continue from <out>/last.pt (model + optimizer)")
        p.add_argument("--min-free-gb", type=float, default=3.0, help="save and stop below this much free RAM")
        p.add_argument("--save-every", type=int, default=50, help="keep a numbered checkpoint every N updates")
        if name == "ppo":
            p.add_argument("--lr", type=float, default=1e-4)
            p.add_argument("--muon", type=float, default=0.0,
                           help="learning rate of Muon for the encoder's weight matrices (AdamMuon), e.g. 6e-4 beside "
                                "--lr 3e-4; 0 = Adam for all. For a run from scratch, without --kl-target")
            p.add_argument("--gamma", type=float, default=0.999)
            p.add_argument("--lam", type=float, default=0.95)
            p.add_argument("--ooc-chain", action="store_true",
                           help="credit out-of-combat decisions along their own sequence (see _gae_two_chains)")
            p.add_argument("--lam-ooc", type=float, default=0.95, help="lambda per out-of-combat decision (--ooc-chain)")
            p.add_argument("--cut-fights", action="store_true", help="a fight's credit ends with the fight (_gae)")
            p.add_argument("--norm-rooms", action="store_true", help="scale the advantages of each act and each act's boss fight by themselves")
            p.add_argument("--long-run", type=float, default=0, metavar="N", help="add to the credit what it misses of the rest of the run, fitted on the last N runs by kind of option (LongRun)")
            p.add_argument("--long-run-from", default=None, metavar="NPZ", help="... starting from the sums in this file")
            p.add_argument("--lam-pick", type=float, default=None,
                           help="... for its advantage alone; its value target keeps --lam-ooc (default: the same)")
            p.add_argument("--lam-fight", type=float, default=None,
                           help="--ooc-chain: lambda of the advantages in fights; their value targets keep --lam (default: the same)")
            p.add_argument("--critic", default=None,
                           help="a checkpoint whose values judge the policy's choices (advantages) instead of the model's own: a new "
                                "network with an old one's judgement (the idea of THOR, Sun, Bagnell & Boots 2018)")
            p.add_argument("--critic-judge", type=float, default=1.0, help="--critic: its share in the advantages, the rest is the model's own")
            p.add_argument("--critic-teach", type=float, default=0.0,
                           help="--critic: its share in what the model's own value learns, the rest are the returns (a young critic gets "
                                "an old one's knowledge without the returns' noise)")
            p.add_argument("--pick-all", action="store_true",
                           help="--pick-gain: the policy also learns from what the head expects of every candidate, not only the "
                                "one played (expected policy gradient; the played one adds only what the head did not foresee)")
            p.add_argument("--pick-gain", action="store_true",
                           help="a head that learns the advantage of each candidate outside fights (with --lam-pick 0: how much "
                                "the value rises right behind it); what it expects of the policy's mix is taken off")
            p.add_argument("--clip", type=float, default=0.2)
            p.add_argument("--ent-coef", type=float, default=0.01)
            p.add_argument("--ent-coef-ooc", type=float, default=None,
                           help="entropy bonus for out-of-combat decisions (default: --ent-coef)")
            p.add_argument("--fight-temp", type=float, default=1.0,
                           help="--overlap: in fights the policy is the softmax of the scores / this, for the play and for the lesson: below 1 it is "
                                "sharper at once (SpireNet plays at 0.85). Lower --ent-coef by the same factor, or the entropy bonus takes it back")
            p.add_argument("--ooc-temp", type=float, default=1.0,
                           help="the same outside fights (with --ent-coef-ooc). At 490M drawing the moves cost 4 points of wins in fights and 13 outside "
                                "them (runs/p2/temp_eval.py, 12-28); the forced tries (--keep) come after it and stay as they are")
            p.add_argument("--act-mean", type=float, default=0.0, metavar="N",
                           help="--overlap: the actor plays with a running mean of the learner's weights whose half-life is N updates (kept in "
                                "actor.pt) instead of the newest: PPO's clip then holds the learner near its own mean (arXiv 2603.06009, SpireNet)")
            p.add_argument("--learn-share", type=float, default=1.0,
                           help="the update learns from this share of the decisions, drawn by how surprising they were (draw_surprises), e.g. 0.25 "
                                "with a quarter of --minibatch: as many steps, a quarter of the arithmetic, while which the engines wait")
            p.add_argument("--ooc-weight", type=float, default=1.0,
                           help="weight of the choices outside fights in the policy's loss, entropy bonus included: a sixth of the decisions, "
                                "a tenth of an update's noise (12-24), and Adam and Muon take steps of one length whoever fills them")
            p.add_argument("--aux-boss", type=float, default=0.0,
                           help="weight of the auxiliary 'beats this act's boss' prediction (shared trunk)")
            p.add_argument("--anchor-coef", type=float, default=0.0, help="KL to the --init policy")
            p.add_argument("--anchor", default=None, help="checkpoint --anchor-coef pulls toward (default: --init)")
            p.add_argument("--anchor-decay", type=float, default=0,
                           help="steps (after --teach) over which --anchor-coef falls to 0 in a straight line; 0 = it stays")
            p.add_argument("--teach", type=float, default=0,
                           help="the run's first N steps only imitate --anchor, on all decisions: it plays the first "
                                "half, the pupil the second (teach_phase). For a new network: fork_run.py --fresh")
            p.add_argument("--teach-epochs", type=int, default=1, help="passes over a rollout while teaching: with --overlap "
                           "a second one costs as much time as new decisions do (3 passes, 12-22: the engines waited 23 of 35 s)")
            p.add_argument("--teach-lr", type=float, default=3e-4, help="falls to --lr over --teach")
            p.add_argument("--prior", action="store_true",
                           help="the entropy bonus pulls toward --anchor's choices instead of toward chance (-KL(policy || anchor) in its place, "
                                "same coefficients): where nothing new is learned, what the teacher knew stays")
            p.add_argument("--prior-ema", type=float, default=0.0,
                           help="F: the network --prior holds to moves this share of the way to the learner after every update (a running mean of about "
                                "1/F updates; starts at --anchor, kept in ema.pt): fast changes, mostly noise, are held back, lasting ones go through")
            p.add_argument("--anchor-combat", action="store_true",
                           help="--anchor-coef on the decisions inside a fight only: the rest is free to leave the --init policy")
            p.add_argument("--reset-value", action="store_true", help="re-initialise the value head (and its Adam state) once")
            p.add_argument("--value-warmup", type=int, default=0, help="the run folder's first N updates train the value head only")
            p.add_argument("--rewards", default=None, help="JSON overrides of run_env reward constants, e.g. '{\"REWARD_WIN\": 4}'")
            p.add_argument("--kl-target", type=float, default=0.0,
                           help="adapt lr so the per-update approx KL (moving average) stays near this; 0 = fixed lr")
            p.add_argument("--kl-gain", type=float, default=0.5)
            p.add_argument("--lr-min", type=float, default=1e-6)
            p.add_argument("--lr-max", type=float, default=1e-3)
            p.add_argument("--amp", action="store_true", help="bf16 autocast for the PPO update")
            p.add_argument("--kl-stop", type=float, default=0.0,
                           help="end the update when a minibatch's approx KL to the acting policy exceeds this")
            p.add_argument("--log-decks", action="store_true",
                           help="write each finished training run's deck, relics and floor to <out>/decks/")
            p.add_argument("--obs-v3", action="store_true",
                           help="train the observation v3 layer (card selection purpose, upgrade gains, routes)")
            p.add_argument("--explore-eps", type=float, default=0.0,
                           help="mix this share of uniform choice into the policy at rest sites (no collapse to one option)")
            p.add_argument("--freeze-cand-values", action="store_true",
                           help="keep the per-candidate engine values unused (A/B control)")
            p.add_argument("--infer-wait-ms", type=float, default=3.0,
                           help="--overlap: how long the acting model waits for more engines before a forward")
            p.add_argument("--infer-frac", type=float, default=0.8,
                           help="--overlap: ... or until this share of the engines is waiting")
            p.add_argument("--infer-threads", type=int, default=1,
                           help="--overlap: acting threads (each takes the rows that wait when it is free)")
            p.add_argument("--play-on", action="store_true",
                           help="--overlap: the engines wait for the update alone (--alternate: from the cut on, 0.5 s more of 6 in which "
                                "nothing works); a seventh of a rollout is then played by the weights before the newest. Without --alternate "
                                "the engines never wait and all of it is: PPO's clip, which drops the good outcomes of an option that already "
                                "rose and keeps the bad ones, then takes back every update 1.4 times as far as it went (12-23)")
            p.add_argument("--own-cores", type=int, default=0,
                           help="--overlap: processor cores this process keeps for itself, without the workers and engines (0: they share all)")
            p.add_argument("--engines-per-worker", type=int, default=1,
                           help="--overlap: engines one Python process plays, each on a thread of its own")
            p.add_argument("--priority", default="normal", choices=("normal", "above", "high"),
                           help="Windows priority class of the learner process (it runs the acting thread)")
            p.add_argument("--alternate", action="store_true",
                           help="--overlap: the engines wait during the update (acting and learning do not share the GPU)")
            p.add_argument("--overlap", action="store_true",
                           help="collect the next rollout with a copy of the model during each update")
            p.add_argument("--boss-restart", type=float, default=0.0,
                           help="share of runs that start at a saved act boss's map choice (saves in <out>/boss_saves)")
            p.add_argument("--practice", type=float, default=0.0,
                           help="share of the workers that play only single fights from saves of earlier runs, each judged on its own "
                                "(env._practice_reward). Needs --boss-restart > 0 (it takes the saves)")
            p.add_argument("--practice-mix", default=None,
                           help="--practice: weights of the save groups a1-a10, e.g. 10,17,20,8,4,11,4,4,4,6 for a policy that reaches "
                                "the final bosses; default: rollout_worker.PRACTICE_MIX, for a new one")
            p.add_argument("--stall-turns", type=int, default=0,
                           help="> 0: a training fight is lost after this many turns without a new low of the enemies' HP (env._no_progress)")
            p.add_argument("--restart-act-weights", default=None,
                           help="--restart-by-act: weights of the save groups a1,a2,a3,a4 (a4 = Ascension 10's second final "
                                "boss), e.g. 1,1,2,2; default: uniform. With a5,a6,a7 too (4,4,1,0,1,3,1): in front of an Elite "
                                "of act 1, 2, 3, which the run then fights")
            p.add_argument("--restart-by-act", action="store_true",
                           help="boss restarts pick an act uniformly first (more act 2/3 boss practice)")
            p.add_argument("--commit-frac", type=float, default=0.0,
                           help="share of fresh runs committed to 1-2 random Ironclad cards (rollout_worker.commit_pool): "
                                "the policy sees them (entities.COMMIT); pair with SHAPING_COMMIT_BONUS in --rewards")
            p.add_argument("--commit-start", type=float, default=0.5,
                           help="--commit-frac: share of committed runs that start with the cards in the deck (the rest "
                                "must take them when offered)")
            p.add_argument("--theme-frac", type=float, default=0.0,
                           help="share of fresh runs that start with 2-4 cards that belong together (rollout_worker.THEMES); a "
                                "committed run gets 1-3 partners of its card, whether it holds the card already or must find it")
            p.add_argument("--floor", type=float, default=0.0,
                           help="hold the mean probability of an Elite node, Smith and card removal (entities.KEEP_ALIVE) "
                                "near this where they are offered and the policy gives less, e.g. 0.05 (hold_open); 0 = off")
            p.add_argument("--floor-commit", type=float, default=0.0,
                           help="with --floor and --commit-frac: the same for taking or buying a committed card the deck "
                                "does not hold yet, e.g. 0.5; 0 = off. With --keep: its least probability, 0.4 at most (0: --keep's)")
            p.add_argument("--floor-gain", type=float, default=0.5)
            p.add_argument("--keep", type=float, default=0.0,
                           help="in place of --floor: such an option is played with at least this probability wherever it is offered, "
                                "e.g. 0.05 (entity_model.raised). --floor's offset and the policy raced each other: every forced try that "
                                "went wrong lowered the option's own logit, the offset followed, and at its limit the option was gone")
            p.add_argument("--keep-card", type=float, default=0.0,
                           help="--keep for every option of a card reward, e.g. 0.02: a card that is never taken is never learned")
            p.add_argument("--keep-event", type=float, default=0.0,
                           help="--keep for every option of an event page, 0.2 at most (scripts/event_lab.py shows what the passed-by options are worth)")
            p.add_argument("--asc-curriculum", action="store_true",
                           help="fresh runs across ascensions, around the highest one still won often enough (Curriculum)")
            p.add_argument("--asc-win", type=float, default=0.15, help="win rate an ascension needs to be the frontier")
            p.add_argument("--asc-games", type=int, default=200, help="recent fresh runs per ascension the rate is taken over")
            p.add_argument("--restart-learn", type=float, default=0.0,
                           help="k: draw boss saves by [p(1-p)]^k, p = boss_head's win estimate (AlphaDefect uses 3; "
                                "needs --aux-boss); rescored every 10 updates")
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
