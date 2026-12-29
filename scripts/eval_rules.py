"""What the options the policy never picks are worth right now: greedy dev runs where a fixed rule
overrides the policy at one kind of decision, everything else played by the policy.

    python scripts/eval_rules.py CKPT N_SEEDS WORKERS OUT.json RULES [ASCENSION [COMBAT_CKPT]]      (from the repository root)

RULES, comma separated (or "none"):
    elite1   act 1: take an Elite node when another node is offered and HP >= 60%
    elite12  acts 1-2: the same with HP >= 70%
    smith    rest site: Smith instead of Rest when both are offered and HP >= 70%
    remove   shop: remove a card whenever it is affordable (curse, then Strike, then Defend)
    noelite1 act 1: never an Elite node when another node is offered (the policy's next choice instead)
    rest1    act 1 rest site: Rest instead of anything else when HP < 70%
    skip30   card reward: skip it when the deck has 30 cards or more (any number)
COMBAT_CKPT: this checkpoint plays the decisions inside a fight, CKPT the rest (which half of a policy a change sits in).
Same seeds and greedy play as train_entity.py eval, so results pair seed by seed.
On a GPU no other Python process computes on, one model there answers EVAL_GPU engines (default 44; 0 = never, use the
WORKERS, each with its own model on the CPU): 2,400 runs in minutes instead of 25. If that fails, the WORKERS play.
STS2_STALL=20: a fight without a new low of the enemies' HP for 20 turns is lost ("stalled" in the results; for young networks).
"""
import json
import logging
import os
import queue
import subprocess
import sys
from collections import Counter

import numpy as np

REMOVE_FIRST = ("Curse", "CARD.STRIKE_IRONCLAD", "CARD.DEFEND_IRONCLAD")


def override(s, cmds, k, act, rules, used, order=()):
    """The candidate to play instead of the policy's choice *k*; *order* = the candidates, best first."""
    d = s.get("decision")
    pl = s.get("player") or {}
    hp = (pl.get("hp") or 0) / max(pl.get("max_hp") or 1, 1)
    if d == "map_select" and len(cmds) > 1:
        ok = ("elite1" in rules and act == 1 and hp >= 0.6) or ("elite12" in rules and act <= 2 and hp >= 0.7)
        types = {(c.get("col"), c.get("row")): c.get("type") for c in s.get("choices") or []}
        el = [i for i, c in enumerate(cmds) if types.get(((c.get("args") or {}).get("col"), (c.get("args") or {}).get("row"))) == "Elite"]
        if ok and el and len(el) < len(cmds):
            used["elite"] += k not in el
            return el[0] if k not in el else k
        if "noelite1" in rules and act == 1 and k in el and len(el) < len(cmds):
            used["noelite"] += 1
            return next(i for i in order if i not in el)
    if d == "rest_site":
        ids = {o.get("index"): o.get("option_id") for o in s.get("options") or []}
        opt = [ids.get((c.get("args") or {}).get("option_index")) for c in cmds]
        if "smith" in rules and hp >= 0.7 and "SMITH" in opt and "HEAL" in opt:
            used["smith"] += opt[k] != "SMITH"
            return opt.index("SMITH")
        if "rest1" in rules and act == 1 and hp < 0.7 and "HEAL" in opt:
            used["rest"] += opt[k] != "HEAL"
            return opt.index("HEAL")
    if d == "card_reward":
        n = min((int(r[4:]) for r in rules if r.startswith("skip")), default=1000)
        no = [i for i, c in enumerate(cmds) if c.get("action") == "skip_card_reward"]
        used["reward"] += 1
        used["reward_taken"] += k not in no
        if no and k not in no and len(pl.get("deck") or []) >= n:
            used["skip"] += 1
            return no[0]
    if "remove" in rules:
        if d == "shop":
            rm = [i for i, c in enumerate(cmds) if c.get("action") == "remove_card"]
            if rm:
                used["remove"] += 1
                return rm[0]
        if d == "card_select" and s.get("select_purpose") == "remove":
            cards = s.get("cards") or []

            def rank(c):
                key = "Curse" if c.get("type") == "Curse" else c.get("id")
                return (REMOVE_FIRST.index(key) if key in REMOVE_FIRST else len(REMOVE_FIRST), bool(c.get("upgraded")))
            order = sorted(range(len(cards)), key=lambda i: rank(cards[i]))
            if order and rank(cards[order[0]])[0] < len(REMOVE_FIRST):
                want = str(order[0])  # legal_actions numbers the cards by their place in the list
                hit = [i for i, c in enumerate(cmds) if c.get("action") == "select_cards" and str((c.get("args") or {}).get("indices")) == want]
                if hit:
                    used["remove_basic"] += 1
                    return hit[0]
    return k


def play(seeds, asc, rules, think, search=None):
    """Greedy runs of *seeds* (an iterator; a path is a boss save to start from), one result each; think(env, e) = (the
    logits of the candidates, the value). search: scripts/eval_search.py's settings."""
    from sts2_env.game.env import STS2GameEnv
    env = STS2GameEnv(character_id="Ironclad", ascension_level=asc, max_acts=3, reuse_engine=True, flat_obs=False,
                      stall_turns=int(os.environ.get("STS2_STALL", 0)),  # 20 for young networks (env._no_progress)
                      **({"reward_shaping": True, "rewards": search["rewards"]} if search else {}))
    if search:
        from sts2_env.game.search import Search, keep_room_saves
        finder = Search(think, **search["settings"])
    start = [c for c in os.environ.get("STS2_START_CARDS", "").split(",") if c]  # e.g. RUPTURE: commitment-card probe
    commit = [c for c in os.environ.get("STS2_COMMIT", "").split(",") if c]  # the run's commitment (the policy sees it)
    each = bool(os.environ.get("STS2_COMMIT_EACH"))  # one card of STS2_COMMIT a run, in turn by its seed
    seed = next(seeds, None)
    while seed is not None:
        following = next(seeds, None)
        env.reset(options={**({"load_save": seed, "run_seed": "0"} if seed.endswith(".save") else {"run_seed": seed, "next_run_seed": following}),
                           **({"start_cards": start} if start else {}),
                           **({"commit": [commit[int(seed) % len(commit)]] if each else commit} if commit else {})})
        used, bosses, foes = Counter(), {}, []
        if search:
            keep_room_saves(env)
            before, before_r = dict(finder.stats), Counter(finder.reasons)
        while True:
            s, legal = env._state or {}, env._legal()
            c = s.get("context") or {}
            bosses[c.get("act")] = [c[b]["id"] for b in ("boss", "second_boss") if (c.get(b) or {}).get("id")]
            foes = s.get("enemies") or foes
            e = env.entities()
            if len(e["cand_action"]) == 0:
                action = int(np.flatnonzero(env.action_masks())[0])
            else:
                logits = think(env, e)[0]
                order = np.argsort(-logits, kind="stable").tolist()
                k = override(s, [legal[int(a)] for a in e["cand_action"]], order[0], env._act, rules, used, order)
                if search and (not env._in_combat or (s.get("context") or {}).get("room_type") in search["rooms"]):
                    found = finder.choose(env, e, logits)
                    k = k if found is None else found
                action = int(e["cand_action"][k])
            _, _, term, trunc, info = env.step(action)
            if term or trunc:
                break
        p = (env._state or {}).get("player") or {}
        yield {"seed": seed, "floor": int(info["floor"]), "won": bool(info["player_won"]), "used": dict(used),
               "engine_error": info["engine_error"] or None, "stalled": info["stalled"], "deck": len(p.get("deck") or []),
               "upgraded": sum(bool(c.get("upgraded")) for c in p.get("deck") or []), "relics": len(p.get("relics") or []),
               "cards": [c.get("id", "?") + ("+" if c.get("upgraded") else "") for c in p.get("deck") or []],
               "bosses": bosses, "lost_to": None if info["player_won"] else sorted(x.get("name") or "?" for x in foes),  # the last ones met
               **({"search": {k: v - before[k] for k, v in finder.stats.items()}, "failed_copies": dict(finder.reasons - before_r)} if search else {}),
               **{k: v for k, v in info.items() if k.startswith("commit")}, **({"promised": list(env.commit)} if env.commit else {})}
        seed = following
    if search:
        finder.close()
    env.close()


def own_model(ckpt, combat_ckpt=None):
    """think() for play() with a model of this process, on the CPU."""
    import torch
    torch.set_num_threads(1)
    from train_entity import load
    from sts2_env.game.entity_model import collate
    model = load(ckpt).eval()
    fighter = load(combat_ckpt).eval() if combat_ckpt else model

    def think(env, e):
        with torch.no_grad():
            logits, value = (fighter if env._in_combat else model)(collate([e], "cpu"))
        return logits[0].numpy(), float(value[0])
    return think


def at_home(repo):
    sys.path.insert(0, repo)
    sys.path.insert(0, os.path.join(repo, "scripts"))
    logging.disable(logging.WARNING)


def worker(job):
    ckpt, seeds, asc, repo, rules, combat_ckpt = job
    at_home(repo)
    return list(play(iter(seeds), asc, rules, own_model(ckpt, combat_ckpt)))


def gpu_worker(shared, ckpt, seeds, asc, repo, rules, todo, out, run):
    """An engine whose decisions the one model on the GPU makes (train_entity.SharedCollector's rows); it takes the next
    seed when it is done with one. No torch here, so many of these fit in memory. run: play, or what else to do with them."""
    at_home(repo)
    from sts2_env.game.rollout_worker import C_MAX, T_MAX, Slots, pack, put
    row, n, name, ask, go, *_ = shared
    slots = Slots(n, name)
    S, own = slots.a, []

    def think(env, e):
        c = len(e["cand_action"])
        if len(e["tok_type"]) > T_MAX or c > C_MAX:  # no room in a row (none in 30k decisions, 12-18)
            own.append(own[0] if own else own_model(ckpt))
            return own[0](env, e)
        put(S, row, pack(e))
        ask.release()
        while not go.acquire(timeout=5.0):
            if S["epoch"][0] < 0:
                raise SystemExit
        return S["logits"][row, :c].copy(), float(S["value"][row])

    def next_seed():
        with todo.get_lock():
            i, todo.value = todo.value, todo.value + 1
        return seeds[i] if i < len(seeds) else None

    for r in run(iter(next_seed, None), asc, rules, think):
        out.put(r)


def on_gpu(ckpt, seeds, asc, rules, n, run=play):
    import multiprocessing as mp
    import psutil
    import torch
    from train_entity import SharedCollector, load
    ctx, procs = mp.get_context("spawn"), []
    todo, out = ctx.Value("i", 0), ctx.Queue()

    def start(_, args):
        procs.append(ctx.Process(target=gpu_worker, args=(args[-1], ckpt, seeds, asc, os.getcwd(), rules, todo, out, run), daemon=True))
        procs[-1].start()
    col = SharedCollector(min(n, len(seeds)), {}, 0, 0.0, load(ckpt, "cuda" if torch.cuda.is_available() else "cpu").eval(), 1 << 60, wait_ms=0, frac=0, spawn=start)
    psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS)  # all engines wait for the acting thread (train_entity --priority)
    res = []
    try:
        while len(res) < len(seeds):
            try:
                res.append(out.get(timeout=20))
            except queue.Empty:
                if col.error is not None or any(p.exitcode for p in procs):
                    raise RuntimeError(f"stopped: {col.error!r}, exit codes {[p.exitcode for p in procs]}") from col.error
    finally:
        for p in procs:
            p.join(timeout=10 if len(res) == len(seeds) else 0)
            p.terminate()
        col.close()
    return res


def save(result, path):
    """Whole or not at all: the scripts that start an evaluation take a file that exists for a result, and a power cut leaves half of one."""
    with open(path + ".new", "w") as f:
        json.dump(result, f, indent=1)
    os.replace(path + ".new", path)


def gpu_free() -> bool:
    """A GPU, and no other Python process (a training run) on it."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=process_name", "--format=csv,noheader"], capture_output=True, text=True)
    except OSError:
        return False
    return r.returncode == 0 and "python" not in r.stdout.lower()


if __name__ == "__main__":
    import multiprocessing as mp
    ckpt, n, w, dst, rules = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], set(sys.argv[5].split(",")) - {"none"}
    asc = int(sys.argv[6]) if len(sys.argv) > 6 else 10
    combat_ckpt = sys.argv[7] if len(sys.argv) > 7 else None
    seeds = [str(1_000_000 + i) for i in range(n)]
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)  # now, not behind hours of runs
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    res, g = None, int(os.environ.get("EVAL_GPU", 44))
    if g and not combat_ckpt and gpu_free():
        at_home(os.getcwd())
        try:
            res = on_gpu(ckpt, seeds, asc, rules, g)
        except Exception as x:  # noqa: BLE001 (whatever it is, the CPU can do it)
            print(f"on the GPU: {x!r}; now on the CPU", flush=True)
    if res is None:
        with mp.get_context("spawn").Pool(w) as pool:
            res = [r for rs in pool.map(worker, [(ckpt, seeds[i::w], asc, os.getcwd(), rules, combat_ckpt) for i in range(w)]) for r in rs]
    res.sort(key=lambda r: int(r["seed"]))
    used = Counter()
    for r in res:
        used.update(r["used"])
    m = lambda k: float(np.mean([r[k] for r in res]))
    save({"ckpt": ckpt, "combat_ckpt": combat_ckpt, "rules": sorted(rules), "ascension": asc,
          "start_cards": os.environ.get("STS2_START_CARDS") or None, "commit": os.environ.get("STS2_COMMIT") or None, "results": res}, dst)
    print(f"rules {sorted(rules) or ['none']}: {len(res)} runs, win {m('won'):.1%}, mean floor {m('floor'):.2f}, engine errors {sum(bool(r['engine_error']) for r in res)}, "
          f"overrides per run {({k: round(v / len(res), 2) for k, v in used.items()})}, final deck {m('deck'):.1f} upgraded {m('upgraded'):.1f} relics {m('relics'):.1f}"
          + (f", commitment played in {sum(r['commit_paid'] for r in res) / max(1, sum(r['commit_fights'] * r['commit'] for r in res)):.1%} "
             f"of (fight, card) pairs, held at the end {sum(r['commit_held'] for r in res) / sum(r['commit'] for r in res):.1%}"
             if res and "commit" in res[0] else ""))
