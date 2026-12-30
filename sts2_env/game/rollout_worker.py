"""Engine worker process for PPO collection. Kept free of torch: on Windows every process that imports
torch commits ~1.6 GB of virtual memory, and 16 workers alone hit the system commit limit."""
from __future__ import annotations

import json
import logging
import os
import time

import numpy as np

from sts2_env.game.entities import CAND_DIM, KEEP_ALIVE, NUMS, NUMS_ROOM, PRIV_KEYS, STAT_SLOTS, T as TYPE

BOSS_SAVES_KEPT = 4000  # newest saves kept in the folder (~70 KB each)
# What the practice fights are (train_entity --practice), by save group: a1-a4 the bosses, a5-a7 an Elite of act 1, 2, 3, a8-a10 a
# monster of act 1, 2, 3. The shares AlphaDefect's Ironclad starts with, without its random decks: most of it is act 2,
# which a new policy seldom sees.
PRACTICE_MIX = {"a1": 7, "a2": 11, "a3": 1.5, "a4": 0.5, "a5": 4, "a6": 27, "a7": 4, "a8": 4, "a9": 20, "a10": 6}
T_MAX, C_MAX = 512, 256  # tokens / candidates a shared row holds: the largest shapes GraphedPolicy has graphs for
_TOK = ("tok_type", "tok_id", "tok_slot", "tok_id2", "tok_stat", "tok_stat_val")
_CAND = ("cand_kind", "cand_src", "cand_tgt", "cand_num", "cand_flag")
# Never a commitment: the starting cards, and two pool cards the engine never dealt in 85,740 training runs (12-22).
COMMIT_SKIP = {"STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "BASH", "DEMONIC_SHIELD", "TANK",
               "STRIKE_SILENT", "DEFEND_SILENT", "NEUTRALIZE", "SURVIVOR", "FLANKING", "SNEAKY"}  # ... the last two of each: several players only


def commit_pool(character: str | None = None) -> tuple[str, ...]:
    """Cards a training run can be committed to: the character's pool, as the engine names them ("RUPTURE")."""
    from sts2_env.core import card_pools
    pool = getattr(card_pools, (character or os.environ.get("STS2_CHARACTER", "Ironclad")).upper() + "_CARD_POOL")
    names = (c.name[:-len("_CARD")] if c.name.endswith("_CARD") else c.name for c in pool)
    return tuple(n for n in names if n not in COMMIT_SKIP)


def promise(rng, pool, start: float, hold_out=()) -> dict:
    """One or two promised cards; a share *start* of these runs begins with them in the deck. The cards of *hold_out* (STS2_HOLD_OUT,
    docs/PROMISE_TEST.md T4) are drawn and lie in the decks as often as the others, but a run is never told it promised one."""
    cards = [str(c) for c in rng.choice(pool, int(rng.integers(1, 3)), replace=False)]
    told = [c for c in cards if c not in hold_out]
    return {**({"commit": told} if told else {}), **({"start_cards": cards} if rng.random() < start else {})}


# What belongs together, from the cards' texts: the cards that feed a theme, the cards that live on it (train_entity --theme-frac).
# 12-24: four cards of one theme in the deck from the start won 9.8 +-1.0 points more than the same cards mixed; the critic saw 1.6 of
# them, and a policy that held one took no more of its partners: 1-2 random cards of 82 hardly ever fit together.
THEMES = tuple(tuple(tuple(side.split()) for side in theme) for theme in (
    ("ASHEN_STRIKE PERFECTED_STRIKE POMMEL_STRIKE SETUP_STRIKE TWIN_STRIKE", "HELLRAISER PERFECTED_STRIKE"),
    ("BLOODLETTING BLOOD_WALL BRAND BREAKTHROUGH CRIMSON_MANTLE HEMOKINESIS INFERNO OFFERING", "INFERNO RUPTURE SPITE TEAR_ASUNDER"),
    ("BRAND BURNING_PACT CINDER CORRUPTION FIEND_FIRE HAVOC SECOND_WIND STOKE THRASH TRUE_GRIT",
     "ASHEN_STRIKE DARK_EMBRACE DRUM_OF_BATTLE EVIL_EYE FEEL_NO_PAIN FORGOTTEN_RITUAL HOWL_FROM_BEYOND PACTS_END"),
    ("BREAK DOMINATE TAUNT THUNDERCLAP TREMBLE UPPERCUT", "BULLY COLOSSUS CRUELTY DISMANTLE DOMINATE MOLTEN_FIST VICIOUS"),
    ("ARMAMENTS BLOOD_WALL COLOSSUS CRIMSON_MANTLE FLAME_BARRIER IMPERVIOUS IRON_WAVE RAGE SHRUG_IT_OFF STONE_ARMOR TAUNT TRUE_GRIT",
     "BARRICADE BODY_SLAM JUGGERNAUT UNMOVABLE"),
    ("BRAND DEMON_FORM DOMINATE FIGHT_ME INFLAME RUPTURE SETUP_STRIKE", "CONFLAGRATION EXPECT_A_FIGHT FIGHT_ME SWORD_BOOMERANG THRASH TWIN_STRIKE WHIRLWIND"),
    ("ANGER INFERNAL_BLADE PILLAGE POMMEL_STRIKE TWIN_STRIKE UNRELENTING", "AGGRESSION JUGGLING RAGE STAMPEDE STOMP"),
    ("BLOODLETTING FORGOTTEN_RITUAL OFFERING ONE_TWO_PUNCH PYRE UNRELENTING", "BLUDGEON CASCADE FEED MANGLE PRIMAL_FORCE RAMPAGE WHIRLWIND")))


def partners(card: str, n: int, rng) -> list[str]:
    """*n* cards of one of *card*'s themes, the first from the other side of it ([] if the card has none)."""
    sides = [(own, other) for a, b in THEMES for own, other in ((a, b), (b, a)) if card in own]
    if not sides:
        return []
    own, other = sides[int(rng.integers(len(sides)))]
    first = str(rng.choice([c for c in other if c != card]))
    rest = sorted({*own, *other} - {card, first})
    return [first, *map(str, rng.choice(rest, min(n - 1, len(rest)), replace=False))]


class Slots:
    """One row per engine in a block of shared memory (train_entity.SharedCollector): the worker writes its
    observation into its row, the acting model writes logits and value back. name=None creates the block.
    state: 1 = the row waits for the model. epoch: raised by the learner to ask for the trajectories, -1 = stop.
    t_take, t_done: time.perf_counter() when a forward took the row and when its answer was written.
    ver: which weights answered (SharedCollector.version)."""

    def __init__(self, n: int, name: str | None = None):
        from multiprocessing import shared_memory
        T, C, f4, i2 = T_MAX, C_MAX, np.float32, np.int16  # (two bytes hold every id; as int64 half of take()'s time was their way
        layout = {  # from the workers' cores, 12-23). The wide fields first, so every array is aligned
            "epoch": ((1,), np.int64), "t_take": ((n,), np.float64), "t_done": ((n,), np.float64),
            "tok_stat_val": ((n, T, 2 * STAT_SLOTS), f4), "cand_num": ((n, C, CAND_DIM), f4), "logits": ((n, C), f4), "value": ((n,), f4),
            **{k + x: ((n, T * NUMS_ROOM), d) for k in NUMS for x, d in (("_val", f4), ("_at", np.int32))},
            **{k + "_n": ((n,), np.int32) for k in NUMS}, "n_tok": ((n,), np.int32), "n_cand": ((n,), np.int32), "ver": ((n,), np.int32),
            **{k: ((n, T), i2) for k in ("tok_type", "tok_id", "tok_slot", "tok_id2")}, "tok_stat": ((n, T, 2 * STAT_SLOTS), i2),
            **{k: ((n, C), i2) for k in ("cand_kind", "cand_src", "cand_tgt", "cand_flag")}, "state": ((n,), np.uint8),
        }
        size = sum(int(np.prod(shape)) * np.dtype(d).itemsize for shape, d in layout.values())
        self.shm = shared_memory.SharedMemory(create=True, size=size) if name is None else shared_memory.SharedMemory(name=name)
        self.name, self.a, off = self.shm.name, {}, 0
        for k, (shape, d) in layout.items():
            self.a[k] = np.ndarray(shape, d, self.shm.buf, off)
            off += self.a[k].nbytes


def put(S: dict, row: int, e: dict) -> None:
    """A packed observation (pack) into its shared row. What lies past its tokens and candidates is left as it
    was: take() masks by n_tok / n_cand. state last: the row is complete when the reader sees it."""
    n, c = len(e["tok_type"]), len(e["cand_kind"])
    for k in _TOK:
        S[k][row, :n] = e[k]
    for k in _CAND:
        S[k][row, :c] = e[k]
    for k in NUMS:
        at, val = e[k]
        S[k + "_at"][row, :len(at)], S[k + "_val"][row, :len(at)], S[k + "_n"][row] = at, val, len(at)
    S["n_tok"][row], S["n_cand"][row] = n, c
    S["state"][row] = 1


def take(S: dict, rows: np.ndarray, x: dict, tb: int, cb: int) -> None:
    """The shared rows into the first rows of *x*, the arrays of entity_model.GraphedPolicy.inputs()."""
    n, cm = len(rows), np.arange(cb) < S["n_cand"][rows, None]
    for k in _TOK:
        x[k][:n] = S[k][rows, :tb]
    for k in _CAND:
        x[k][:n] = S[k][rows, :cb]
    x["tok_mask"][:n], x["cand_mask"][:n] = np.arange(tb) < S["n_tok"][rows, None], cm
    for k in ("cand_src", "cand_tgt"):  # past a row's candidates lies what an earlier observation left
        x[k][:n][~cm] = -1
    for k, width in NUMS.items():  # (all rows at once: a loop over them took 1.7 times as long, 12-24)
        m, at, val = S[k + "_n"][rows], x[k + "_at"], x[k + "_val"]
        most, end = int(m.max()), int(m.sum())
        there = np.arange(most) < m[:, None]
        at[:end] = (S[k + "_at"][rows, :most] + np.arange(0, n * tb * width, tb * width, dtype=np.int32)[:, None])[there]
        val[:end] = S[k + "_val"][rows, :most][there]
        at[end:] = len(x["tok_mask"]) * tb * width  # entity_model.spread's spare place


def pack(e: dict) -> dict:
    """The observation as a trajectory and a shared row keep it: the two big arrays (entities.NUMS), 83% of its 28 KB and
    97% zeros, as (flat index, value) of their other entries. entity_model.collate() reads both forms. A rollout of
    65,536 took 1.8 GB (12-22)."""
    out = dict(e)
    for k in NUMS:
        if isinstance(e[k], tuple):  # encode_entities(packed=True)
            continue
        x = e[k].ravel()
        at = np.flatnonzero(x)
        out[k] = (at.astype(np.int32), x[at])
    return out


# The fields of flatten() with one entry per token or candidate, in types just wide enough.
FLAT = {"tok_type": np.uint8, "tok_slot": np.uint8, "tok_id": np.int16, "tok_id2": np.int16, "cand_kind": np.uint8,
        "cand_src": np.int16, "cand_tgt": np.int16, "cand_flag": np.uint8, "cand_num": np.float32}


def flatten(obs: list[dict]) -> dict:
    """Observations (encode_entities, packed or not) as one array per field: all tokens one after the other, all
    candidates one after the other, n_tok and n_cand of them per observation. The wide, mostly empty arrays are lists:
    <name>_at (place in the array over all these tokens) and <name>_val. entity_model.Flat makes batches of it on the GPU.
    Until 12-23 a hand-over was a pickled dict of 17 arrays per step: 65,536 of them took 2 s to read, in which neither
    the engines nor the GPU worked, and 2.2 s more of every update to pad."""
    n_tok = np.array([len(o["tok_type"]) for o in obs], np.int32)
    f = {"n_tok": n_tok, "n_cand": np.array([len(o["cand_kind"]) for o in obs], np.int32),
         "explore": np.array([o.get("explore", 0.0) for o in obs], np.float32)}
    for k, d in FLAT.items():
        f[k] = np.concatenate([o[k] for o in obs]).astype(d)
    first = (np.cumsum(n_tok) - n_tok).astype(np.int64)
    for k, width in NUMS.items():
        lists = [o[k] if isinstance(o[k], tuple) else pack({k: o[k] for k in NUMS})[k] for o in obs]
        at = np.concatenate([at for at, _ in lists]) + np.repeat(first * width, [len(at) for at, _ in lists])
        f[k + "_at"] = at.astype(np.int32)
        f[k + "_val"] = np.concatenate([val for _, val in lists])
    stat = np.concatenate([o["tok_stat"] for o in obs]).ravel()
    at = np.flatnonzero(stat)
    f["tok_stat_at"], f["tok_stat_id"] = at.astype(np.int32), stat[at].astype(np.int16)
    f["tok_stat_val"] = np.concatenate([o["tok_stat_val"] for o in obs]).ravel()[at]
    if any("p_tok_id" in o for o in obs):  # the privileged critic's tokens (train_entity --priv-critic): n_priv per observation
        f["n_priv"] = np.array([len(o.get("p_tok_id", ())) for o in obs], np.int32)
        f.update({"p_" + k: np.concatenate([o["p_" + k] for o in obs if "p_tok_id" in o]) for k in PRIV_KEYS})
    return f


def is_combat(e: dict) -> bool:
    """A decision inside a fight (entity_model.in_fight): it offers an end-turn or play-card candidate (cand_kind 0/1) or
    has the enemies in view (the choice of a card in a fight, from the engine of 12-23 on)."""
    return bool((e["cand_kind"] <= 1).any() or (e["tok_type"] == TYPE["enemy"]).any())


OPTIONS = ["map Elite", "map Monster", "map Shop", "map RestSite", "map other", "rest HEAL", "rest SMITH", "rest other", "card Attack", "card Skill",
           "card Power", "card skip", "shop buy_card", "shop buy_relic", "shop buy_potion", "shop remove_card", "shop leave_room", "other",
           "fight end_turn", "fight Attack", "fight Skill", "fight Power", "fight use_potion", "fight other"]  # train_entity --long-run
OPTION = {name: i for i, name in enumerate(OPTIONS)}
ROOMS = {"Elite": 1, "Boss": 2}


def option_kinds(s: dict, cmds: list[dict], fight: bool) -> np.ndarray:
    """The kind (OPTIONS) of every command open in the engine state *s*."""
    d = s.get("decision")
    of = lambda key, what: {x.get("index", j): x.get(what) for j, x in enumerate(s.get(key) or [])}
    if fight:
        hand = of("hand", "type")
        name = lambda a, g: f"fight {hand.get(g.get('card_index')) if a == 'play_card' else a}"
    elif d == "map_select":
        nodes = {(x.get("col"), x.get("row")): x.get("type") for x in s.get("choices") or []}
        name = lambda a, g: f"map {nodes.get((g.get('col'), g.get('row')))}"
    elif d == "rest_site":
        spots = of("options", "option_id")
        name = lambda a, g: f"rest {spots.get(g.get('option_index'))}"
    elif d == "card_reward":
        cards = of("cards", "type")
        name = lambda a, g: "card skip" if a == "skip_card_reward" else f"card {cards.get(g.get('card_index'))}"
    else:
        name = lambda a, g: f"{d} {a}"
    rest = OPTION["fight other" if fight else {"map_select": "map other", "rest_site": "rest other"}.get(d, "other")]
    return np.array([OPTION.get(name(c.get("action"), c.get("args") or {}), rest) for c in cmds], np.int64)


def against(kinds: np.ndarray, logits: np.ndarray, k: int, flag: np.ndarray, keep) -> np.ndarray:
    """The kind played minus how likely each kind was: on average 0 in every state, whatever the state."""
    p = np.exp(behaviour(logits, 0.0, flag, keep))
    u = -np.bincount(kinds, p / p.sum(), len(OPTIONS))
    u[kinds[k]] += 1.0
    return u.astype(np.float32)


def least(keep) -> np.ndarray:
    """train_entity --keep as the least probability of a candidate by its cand_flag; a number: every flagged one's."""
    return np.array(keep if np.ndim(keep) else [0.0] + [keep] * len(KEEP_ALIVE))


def behaviour(logits: np.ndarray, eps: float, flag: np.ndarray | None, keep) -> np.ndarray:
    """What the worker draws from: log-softmax of the logits, the flagged candidates at least *keep* of it
    (least, entity_model.raised), a share eps of it uniform (entity_model.mixed_log_softmax)."""
    lp = logits.astype(np.float64)
    lp -= lp.max()
    lp -= np.log(np.exp(lp).sum())
    if keep and (low := np.exp(lp) < (floor := least(keep)[flag])).any():
        lp += np.log1p(-floor[low].sum()) - np.log(np.exp(lp[~low]).sum())
        lp[low] = np.log(floor[low])
    if eps > 0:
        lp = np.logaddexp(lp + np.log1p(-eps), np.log(eps / len(lp)))
    return lp


def choose(logits: np.ndarray, rng, eps: float = 0.0, flag: np.ndarray | None = None, keep=0.0) -> tuple[int, float]:
    """Draw a candidate: (index, its log-probability)."""
    lp = behaviour(logits, eps, flag, keep)
    p = np.exp(lp)
    cdf = (p / p.sum()).cumsum()
    k = int((cdf / cdf[-1]).searchsorted(rng.random(), side="right"))  # what rng.choice(len(p), p=p) does and draws, in a third of the time
    return k, float(lp[k])


def situation(env, e: dict) -> dict:
    """What --long-run sorts choices by: the options' kinds, the act (in a fight the kind of room), the share of health left."""
    s, legal, fight = env._state or {}, env._legal(), is_combat(e)
    p = s.get("player") or {}
    where = ROOMS.get((s.get("context") or {}).get("room_type"), 0) if fight else min(env._act, 3) - 1
    return {"kinds": option_kinds(s, [legal[int(a)] for a in e["cand_action"]], fight), "where": where, "hp": (p.get("hp") or 0) / max(p.get("max_hp") or 1, 1)}


def play_shared(conn, e: dict, step, shared, rng) -> None:
    """The worker's loop with shared rows: ask the acting model through the row, sample here, keep the
    trajectory here. When the learner raises the epoch, everything played so far goes to it through the pipe, from a
    thread of its own (the engine may play on meanwhile): first None = it is coming, then (the steps without their
    observations, flatten() of those, value of the observation the next hand-over starts with: the bootstrap value of what
    was sent, seconds spent where)."""
    import multiprocessing as mp
    import queue
    import threading
    row, n, name, ask, go, eps, keep, temps = shared  # temps: train_entity --fight-temp, --ooc-temp
    slots = Slots(n, name)
    S, parent, out = slots.a, mp.parent_process(), queue.Queue()

    def sender():
        while True:
            traj, value, spent = out.get()
            conn.send(None)
            conn.send((traj, flatten([t.pop("obs") for t in traj]) if traj else None, value, spent))

    threading.Thread(target=sender, daemon=True).start()
    traj, epoch = [], 0  # not the epoch of now: an engine that starts after the first cut owes that one too (else it counted as
    # late in every cut, and each cut waited out its grace of 0.3 s for it: 2 of 56 engines, 8 of 72, until 12-23)
    # seconds: waiting for the model (of that: asked -> a forward took the row, answered -> awake), in a step, in a step that ended a run
    spent = {"model": 0.0, "queue": 0.0, "wake": 0.0, "step": 0.0, "end": 0.0, "longest": 0.0}  # longest: one step
    while True:
        t = time.perf_counter()
        packed = pack(e)
        put(S, row, packed)
        asked = time.perf_counter()
        ask.release()
        while not go.acquire(timeout=5.0):  # the learner left without a word: do not stay behind with the engine
            if S["epoch"][0] < 0 or (parent is not None and not parent.is_alive()):
                return
        if S["epoch"][0] < 0:
            return
        spent["queue"] += S["t_take"][row] - asked            # the acting thread wrote when a forward took the row
        spent["wake"] += time.perf_counter() - S["t_done"][row]  # ... and when it answered (one clock for all processes)
        logits = S["logits"][row, :len(e["cand_kind"])] / temps[not is_combat(e)]
        k, logp = choose(logits, rng, eps if e.get("explore") else 0.0, e["cand_flag"], keep)
        value, ver = float(S["value"][row]), int(S["ver"][row])
        for epoch in range(epoch + 1, int(S["epoch"][0]) + 1):  # one for every cut: two can go by within one long step (until 12-23
            out.put((traj, value, spent))  # that was one hand-over for both, and every later cut waited in vain for the other)
            traj, spent = [], dict.fromkeys(spent, 0.0)
        spent["model"] += time.perf_counter() - t
        t = time.perf_counter()
        nxt, r, done, ep = step(int(e["cand_action"][k]))
        took = time.perf_counter() - t
        spent["end" if done else "step"] += took
        spent["longest"] = max(spent["longest"], took)
        traj.append({"obs": packed, "k": k, "logp": logp, "value": value, "ver": ver, "reward": r, "done": done,
                     "act": e.get("act"), "at_boss": e.get("at_boss", False), "combat": is_combat(e)})
        if "kinds" in e:  # --long-run
            traj[-1].update(u=against(e["kinds"], logits, k, e["cand_flag"], keep), where=e["where"], hp=e["hp"])
        if ep:
            traj[-1]["ep"] = ep
        e = nxt


def worker(conn, env_kwargs: dict, seed: int, seed_min: int, shared=None) -> None:
    logging.disable(logging.WARNING)
    from sts2_env.game.env import STS2GameEnv
    env_kwargs = dict(env_kwargs)
    restart = env_kwargs.pop("boss_restart", 0.0)  # share of runs that start at a saved act boss's map choice
    by_act = env_kwargs.pop("restart_by_act", False)
    act_w = env_kwargs.pop("restart_act_weights", None)  # "1,1,2,2": weights of groups a1..a4 (more act 3 practice)
    weights = lambda s: {f"a{i + 1}": float(x) for i, x in enumerate(s.split(","))} if s else None
    act_w, mix = weights(act_w), weights(env_kwargs.pop("practice_mix", None))
    # share of the workers that play only single fights (env option "practice"), each from a save drawn by PRACTICE_MIX
    practice = shared is not None and shared[0] < env_kwargs.pop("practice", 0.0) * shared[1]
    env_kwargs.pop("practice", None)
    if practice:
        restart, by_act, act_w = 1.0, True, mix or PRACTICE_MIX
    learn_k = env_kwargs.pop("restart_learn", 0.0)  # weight saves by [p(1-p)]^k, p = boss_head's estimate
    learn = {"mtime": None, "p": {}}  # pick the act first, so act 2/3 bosses get as much practice as act 1
    listing = {"at": -9e9, "saves": []}
    deck_log = env_kwargs.pop("deck_log", None)  # folder: one JSON line per finished run (deck, relics, floor, won)
    long_run = env_kwargs.pop("long_run", False)  # train_entity --long-run: the options' kinds come with every step
    asc_file = env_kwargs.pop("ascension_file", None)  # train_entity --asc-curriculum: {"probs": [p(A0) ... p(A10)]}
    asc = {"mtime": None, "probs": None}
    commit_frac = env_kwargs.pop("commit_frac", 0.0)  # train_entity --commit-frac: share of fresh runs with a commitment
    commit_start = env_kwargs.pop("commit_start", 0.5)  # ... of those, the share that starts with the cards in its deck
    theme_frac = env_kwargs.pop("theme_frac", 0.0)  # train_entity --theme-frac: share of fresh runs that start with cards of one theme
    pool = commit_pool(env_kwargs.get("character_id")) if commit_frac or theme_frac else ()
    hold_out = frozenset(filter(None, os.environ.get("STS2_HOLD_OUT", "").split(",")))
    assert not commit_frac or hold_out <= set(pool), hold_out - set(pool)
    if deck_log:
        os.makedirs(deck_log, exist_ok=True)
        deck_file = open(os.path.join(deck_log, f"w{seed}.jsonl"), "a", encoding="utf-8")  # noqa: SIM115 (worker lifetime)
    env = STS2GameEnv(**env_kwargs)
    rng = np.random.default_rng(seed)
    draw = lambda: str(int(rng.integers(seed_min, 1 << 30)))  # never an evaluation seed

    def boss_save():
        folder = env.boss_save_dir
        if not folder or not os.path.isdir(folder) or rng.random() >= restart:
            return None

        def age(f):  # another worker may trim the file away meanwhile; a missing save then fails to load (a fresh run)
            try:
                return os.path.getmtime(os.path.join(folder, f))
            except OSError:
                return 0.0
        if time.monotonic() - listing["at"] > 60.0 or not listing["saves"]:  # (at every run's end: 3% of a worker's time, 12-23)
            listing.update(at=time.monotonic(), saves=[f for f in os.listdir(folder) if f.endswith(".save")])
        saves = listing["saves"]
        if seed % 1000 == 0 and len(saves) > BOSS_SAVES_KEPT:  # one worker trims the folder
            # (the ages only here: asking for them at every run's end, 3,000 files each time, was 28% of a
            # worker's CPU time, 12-18)
            saves.sort(key=age)
            for f in saves[:-BOSS_SAVES_KEPT]:
                for g in (f, f[:-len(".save")] + ".obs"):
                    try:
                        os.remove(os.path.join(folder, g))
                    except OSError:
                        pass
            saves = listing["saves"] = saves[-BOSS_SAVES_KEPT:]
        if by_act and saves:
            acts = sorted({f.rsplit("_", 2)[1] for f in saves})  # name: <seed>_a<act>_f<floor>.save
            if act_w:
                w = np.array([act_w.get(x, float(int(x[1:]) < 5)) for x in acts])
                act = acts[int(rng.choice(len(acts), p=w / w.sum()))]
            else:
                act = acts[int(rng.integers(len(acts)))]
            saves = [f for f in saves if f.rsplit("_", 2)[1] == act]
        if not saves:
            return None
        if learn_k:
            path = os.path.join(folder, "learn.json")  # written by the learner: {save name: p}
            try:
                mt = os.path.getmtime(path)
                if mt != learn["mtime"]:
                    learn["p"], learn["mtime"] = json.load(open(path, encoding="utf-8")), mt
            except (OSError, ValueError):  # not written yet, or being replaced: keep the last one
                pass
            if learn["p"]:
                w = np.array([(lambda p: (p * (1 - p)) ** learn_k)(learn["p"][f]) if f in learn["p"] else np.nan
                              for f in saves])
                known = w[~np.isnan(w)]
                w = np.nan_to_num(w, nan=known.mean() if len(known) else 1.0) + 1e-12  # unscored: average weight
                # The ten heaviest share one weight. Of 21 saves at the second final boss, one easy one (p 0.43,
                # the others ~0) held 93% of the weight: played 83 times in five minutes, won 72 times (12-19).
                w = np.minimum(w, np.sort(w)[-min(10, len(w))])
                return os.path.join(folder, saves[int(rng.choice(len(saves), p=w / w.sum()))])
        return os.path.join(folder, saves[int(rng.integers(len(saves)))])

    def ascension():
        """The next fresh run's ascension, drawn from the learner's file (None: the env's own)."""
        if not asc_file:
            return None
        try:
            mt = os.path.getmtime(asc_file)
            if mt != asc["mtime"]:
                asc["probs"], asc["mtime"] = json.load(open(asc_file, encoding="utf-8"))["probs"], mt
        except (OSError, ValueError, KeyError):  # not written yet, or being replaced: keep the last one
            pass
        return int(rng.choice(len(asc["probs"]), p=asc["probs"])) if asc["probs"] else None

    def pick():  # the next run: a saved boss map choice or a fresh seed (its engine is prefetched)
        save = boss_save()
        if save:
            return {"load_save": save, "run_seed": draw(), "practice": practice}
        a = ascension()
        run = {"run_seed": draw()} if a is None else {"run_seed": draw(), "ascension": a}
        if commit_frac and rng.random() < commit_frac:  # 1 or 2 cards; drawn only then, so other runs keep their seeds
            run.update(promise(rng, pool, commit_start, hold_out))
        if theme_frac and rng.random() < theme_frac:  # a committed run gets partners of its card (in the deck already or still to be found)
            card = run["commit"][0] if "commit" in run else str(rng.choice(pool))
            held = run.get("start_cards", [] if "commit" in run else [card])
            run["start_cards"] = held + [c for c in partners(card, int(rng.integers(1, 4)), rng) if c not in run.get("commit", ())]
        return run

    upcoming, given = [pick()], [()]  # given: the cards the present run started with

    def fresh():
        # Trimmed away since it was picked, a run ago: pick again. A load that fails costs the engine process, and a new
        # one runs slowly at first (12-23: 18 a minute, the 56 engines were 2 minutes old in the median)
        while not os.path.exists(upcoming[0].get("load_save", os.curdir)):
            listing["saves"] = []
            upcoming[0] = pick()
        cur, upcoming[0] = upcoming[0], pick()
        given[0] = cur.get("start_cards") or ()
        if "load_save" in upcoming[0]:
            nxt = {"next_load_save": upcoming[0]["load_save"]}
        else:
            nxt = {"next_run_seed": upcoming[0]["run_seed"], "next_ascension": upcoming[0].get("ascension")}
        env.reset(options={**cur, **nxt})
        if env.start_group > 4:  # saved in front of an Elite or a monster (env._save_at_boss): into it
            kind = "Elite" if env.start_group < 8 else "Monster"
            rooms = [(c.get("col"), c.get("row")) for c in env._state.get("choices") or [] if c.get("type") == kind]
            into = [a for a, c in env._legal().items() if ((c.get("args") or {}).get("col"), (c.get("args") or {}).get("row")) in rooms]
            if not into or any(env.step(into[int(rng.integers(len(into)))])[2:4]):  # (an engine error on the way in)
                fresh()

    def observe(reward):
        """(obs with a choice to make, reward, done, episode info). Steps with nothing to choose are
        taken here and their reward added: one candidate (the only map node, "leave", an end of turn
        with nothing playable: 13% of all decisions, 12-18) or none (the env's default). A run that
        ends on the way is followed by a fresh one, so the returned obs always has two candidates or more."""
        while True:
            e = env.entities(packed=shared is not None)
            n = len(e["cand_action"])
            if n > 1 and (shared is None or (len(e["tok_type"]) <= T_MAX and n <= C_MAX)):
                e["act"] = getattr(env, "_act", 1) - 1  # 0-based like info["act"]: train_entity --aux-boss labels
                e["at_boss"] = ((getattr(env, "_state", None) or {}).get("context") or {}).get("room_type") == "Boss"
                if long_run:
                    e.update(situation(env, e))
                return e, reward, False, None
            # n > 1 here: an observation too large for a shared row (none in 30k decisions, 12-18): a random legal action
            only = int(e["cand_action"][rng.integers(n)]) if n else int(np.flatnonzero(env.action_masks())[0])
            _, r, term, trunc, info = env.step(only)
            reward += r
            if term or trunc:
                return end(reward, info)

    start_floor = [0]

    def end(reward, info):
        start_floor[0], group = env.start_floor, env.start_group  # of the run that just ended
        played_at = getattr(env, "ascension_level", None)
        commit = {k: v for k, v in info.items() if k.startswith(("commit", "practice"))}  # train_entity's c_* and pf_* numbers
        if deck_log:
            p = (env._state or {}).get("player") or {}
            deck_file.write(json.dumps({
                "floor": info.get("floor"), "won": bool(info.get("player_won")), "start_floor": env.start_floor,
                "start_group": group, "ascension": played_at,
                "deck": [c.get("id", "?") + ("+" if c.get("upgraded") else "") for c in p.get("deck") or []],
                "relics": [r.get("id") for r in p.get("relics") or []],
                **({"given": list(given[0])} if given[0] else {}), **({**commit, "commit": list(env.commit)} if env.commit else {})}) + chr(10))
            deck_file.flush()
        more = {**commit, **({"given": len(given[0])} if given[0] else {})}
        fresh()
        e, _, _, _ = observe(0.0)
        return e, reward, True, {**{k: info.get(k) for k in ("floor", "player_won", "engine_error", "act", "stalled")},
                                 "start_floor": start_floor[0], "start_group": group, "ascension": played_at, **more}

    def step(action):
        _, r, term, trunc, info = env.step(action)
        return end(r, info) if term or trunc else observe(r)

    fresh()
    if shared is not None:
        play_shared(conn, observe(0.0)[0], step, shared, rng)
        env.close()
        return
    conn.send(observe(0.0))
    while True:
        a = conn.recv()
        if a is None:
            env.close()
            return
        conn.send(step(int(a)))


def workers(runs: list[tuple]) -> None:
    """worker() for several engines in one process (*runs*: the arguments of each), every one on a thread of its own
    (train_entity --engines-per-worker): 56 Python processes beside 56 engines slowed each other to a third of their speed."""
    import threading
    threads = [threading.Thread(target=worker, args=args) for args in runs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
