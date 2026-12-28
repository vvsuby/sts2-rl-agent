"""Teach the policy's scoring head which option of an event is worth more, once the network is told what the options name (12-29).

    python scripts/teach_pages.py pages CKPT SAVES OUT.pkl [--minutes 60] [--seed 0]    every option of such a page (entities.NAMED) tried in fresh copies of the game
    python scripts/teach_pages.py plain CKPT SAVES OUT.pkl [--minutes 15] [--seed 0]    ordinary decisions: these must stay as they are
    python scripts/teach_pages.py fit CKPT [OUT.pt] --pages A.pkl,B.pkl --plain C.pkl    OUT.pt = CKPT with the taught head; without it a check: five parts by save, each judged by a head that has not seen it
    python scripts/teach_pages.py apply CKPT OUT.pt last.pt [actor.pt ...]              adds what the head has learned to the states a training goes on from

Until 12-29 the network was not told which relics the Relic Trader takes and gives, which card the Slippery Bridge takes and so on: it chose blind (at the trader worse than an even
draw) and had been sure of most of these choices since its first days, so practice alone would unlearn them slowly. pages: a practice save (SAVES/*.save, a choice of the way) is loaded, the
event entered, each option taken in its own copy, and the network plays on to the map: score = the rewards on the way + the critic there. fit: maximise sum p (score - tau log p) on these pages, which
is fair to noisy scores, while the ordinary decisions keep their probabilities (--beta x KL). Only `score`, the last two layers of the policy, learns.
pages and plain run on the CPU (one thread, 0.9 GB) and stop by themselves when less than --min-free-gb is left for the training beside them.
"""
import argparse
import copy
import glob
import logging
import os
import pickle
import random
import re
import sys
import time
import zlib

import numpy as np

sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "scripts")]

# event: the groups of saves it can stand in (a1-a3 the acts' bosses, a4 the last but one, a5 / a6 / a7 fights and elites of acts 1 / 2 / 3)
WHEN = {"RELIC_TRADER": "2367", "SLIPPERY_BRIDGE": "123567", "THE_FUTURE_OF_POTIONS": "123567", "RANWID_THE_ELDER": "2367", "MUSEUM_OF_TORTURE": "26",
        "STONE_OF_ALL_TIME": "26", "WELCOME_TO_WONGOS": "15"}


def _player(a):
    """(the network's play on the CPU: e -> (logits, value), a game without a flat observation, an rng, a function: time or memory is up)"""
    import json
    import psutil
    import torch
    from sts2_env.game.entity_model import collate
    from sts2_env.game.env import STS2GameEnv
    from train_entity import load
    logging.disable(logging.WARNING)
    torch.set_num_threads(1)
    model, until = load(a.ckpt).eval(), time.time() + 60 * a.minutes

    def think(e):
        with torch.no_grad():
            logits, value = model(collate([e]))[:2]
        return logits[0].numpy()[:len(e["cand_action"])], float(value[0])
    env = STS2GameEnv(character_id="Ironclad", ascension_level=10, max_acts=3, reuse_engine=True, flat_obs=False, reward_shaping=True, rewards=json.load(open(a.rewards, encoding="utf-8")))
    return think, env, random.Random(a.seed), lambda: time.time() > until or psutil.virtual_memory().available < a.min_free_gb * 2 ** 30


def _enter(env, path: str, event: str) -> bool:
    """The page of *event* in the run of the save *path*, if the game would offer it there."""
    env.reset(options={"load_save": path, "run_seed": "0"})
    p = env._state.get("player") or {}
    relics, potions, gold = len(p.get("relics") or []), len(p.get("potions") or []), p.get("gold") or 0
    if event in ("RELIC_TRADER", "RANWID_THE_ELDER") and relics < 6 or event == "THE_FUTURE_OF_POTIONS" and potions < 2 \
            or event in ("RANWID_THE_ELDER", "STONE_OF_ALL_TIME") and not potions or event in ("RANWID_THE_ELDER", "WELCOME_TO_WONGOS") and gold < 100:
        return False
    env._send({"cmd": "enter_room", "type": "event", "event": event})
    while (env._state or {}).get("decision") == "event_choice" and len(env._legal()) == 1:
        env.step(next(iter(env._legal())))
    return (env._state or {}).get("decision") == "event_choice" and any(o.get("names") for o in env._state["options"])


def _to_the_map(env, think) -> float | None:
    total = 0.0
    for _ in range(40):
        if env._episode_ended:
            return total
        e = env.entities()
        if len(e["cand_action"]):
            logits, value = think(e)
            if env._state.get("decision") == "map_select":
                return total + value
            a = int(e["cand_action"][int(logits.argmax())])
        else:
            a = int(np.flatnonzero(env.action_masks())[0])
        _, r, _, trunc, _ = env.step(a)
        total += r
        if trunc:
            return None
    return None


def pages(a) -> None:
    think, env, rng, full = _player(a)
    paths, out, bad = sorted(glob.glob(a.saves + "/*.save")), [], 0
    rng.shuffle(paths)
    for i, path in enumerate(paths):
        group = re.search(r"_a(\d)_f(\d+)\.save", path).group(1)
        events = [ev for ev, groups in WHEN.items() if group in groups]
        if not events:
            continue
        event = events[i % len(events)] if i % 5 else "RELIC_TRADER" if group in WHEN["RELIC_TRADER"] else "SLIPPERY_BRIDGE"
        try:
            if not _enter(env, path, event):
                continue
            options, e = env._state["options"], env.entities()
            (logits, value), scores = think(e), []
            for act in e["cand_action"]:
                assert _enter(env, path, event) and env._state["options"] == options, "another page"
                _, r, _, _, _ = env.step(int(act))
                rest = _to_the_map(env, think)
                assert rest is not None, "no way to the map"
                scores.append(r + rest)
            out.append({"event": event, "save": os.path.basename(path), "e": e, "scores": scores, "logits": logits, "value": value, "options": options})
        except Exception as exc:  # an engine error costs one page
            bad += 1
            print(event, os.path.basename(path), repr(exc)[:200], flush=True)
            if env._client._proc is None or env._client._proc.poll() is not None:
                env._client.close()
        if full() or len(out) % 100 == 0:
            pickle.dump(out, open(a.out, "wb"), 4)
            print(len(out), "pages,", bad, "bad", flush=True)
        if full():
            break
    env.close()


def plain(a) -> None:
    from sts2_env.game.entities import NAMED
    think, env, rng, full = _player(a)
    paths, out, runs = sorted(glob.glob(a.saves + "/*.save")), [], 0
    while not full():
        env.reset(options={"load_save": rng.choice(paths), "run_seed": "0"} if runs % 2 else {"run_seed": str(rng.randrange(3_000_000, 1 << 30))})
        term = trunc = False
        runs += 1
        while not (term or trunc or full()):
            e, s = env.entities(), env._state or {}
            n = len(e["cand_action"])
            if n < 2:
                act = int(e["cand_action"][0]) if n else int(np.flatnonzero(env.action_masks())[0])
            else:
                logits, _ = think(e)
                told = s.get("decision") == "bundle_select" or any(str(o.get("text_key")).startswith(NAMED) for o in s.get("options") or [])
                if not told and rng.random() < 0.3:
                    out.append({"e": e, "decision": s.get("decision")})
                p = np.exp((logits - logits.max()) / 0.7)
                act = int(e["cand_action"][rng.choices(range(n), p)[0]])
            _, _, term, trunc, _ = env.step(act)
    pickle.dump(out, open(a.out, "wb"), 4)
    print(runs, "runs,", len(out), "decisions")
    env.close()


def fit(a) -> None:
    import torch
    from sts2_env.game.entity_model import collate
    from train_entity import load, save
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, t0, seen, train = load(a.ckpt, dev).eval(), time.time(), set(), []
    for f in a.pages.split(","):
        for p in pickle.load(open(f, "rb")):
            if (p["event"], p["save"]) not in seen:
                seen.add((p["event"], p["save"]))
                train.append(p)
    fights, others = [], []
    for p in pickle.load(open(a.plain, "rb")):
        (fights if p["decision"] == "combat_play" else others).append(p["e"])
    fights, others = fights[:a.most], others[:a.most]
    grabbed = []
    hook = model.score.register_forward_pre_hook(lambda m, x: grabbed.append(x[0].detach().float()))

    def table(es, scores=None):
        """(what the head reads [N, C, 4d], the network's log-probabilities, which candidates there are, their scores less the page's mean)"""
        feats, logits = [], []
        for i in range(0, len(es), 64):
            grabbed.clear()
            b = collate(es[i:i + 64], dev)
            with torch.no_grad():
                out = model(b)[0].float()
            for j, n in enumerate(b["cand_mask"].sum(-1).tolist()):
                feats.append(grabbed[0][j, :n].clone())
                logits.append(out[j, :n].clone())
        most = max(map(len, logits))
        x, l, s = torch.zeros(len(es), most, feats[0].shape[1], device=dev), torch.full((len(es), most), -1e9, device=dev), torch.zeros(len(es), most, device=dev)
        for i, (f, o) in enumerate(zip(feats, logits)):
            x[i, :len(o)], l[i, :len(o)] = f, o
            if scores is not None:
                s[i, :len(o)] = torch.as_tensor(np.array(scores[i]) - np.mean(scores[i]), dtype=torch.float32, device=dev)
        return x, torch.log_softmax(l, -1), l > -1e8, s

    def tables(es):  # those with few candidates and those with many apart: less padding
        es = sorted(es, key=lambda e: len(e["cand_action"]))
        return [table(es[i:i + 512]) for i in range(0, len(es), 512)]
    lesson, keep = table([p["e"] for p in train], [p["scores"] for p in train]), tables(fights)
    k = len(keep)  # the first k tables are fights: half of the lessons, whatever their number
    keep += tables(others)
    hook.remove()
    share = np.array([len(t[1]) for t in keep], float)
    share = np.concatenate([share[:k] / share[:k].sum(), share[k:] / share[k:].sum()]) / 2
    print(f"{len(train)} pages, {len(fights)} decisions in fights and {len(others)} outside to keep; {time.time() - t0:.0f} s", flush=True)
    fold, event, rng = np.array([zlib.crc32(p["save"].encode()) % 5 for p in train]), np.array([p["event"] for p in train]), np.random.default_rng(0)
    held = np.arange(sum(len(t[1]) for t in keep)) % 5  # rows of the ordinary decisions, by part

    def logp(head, x, mask):
        return torch.log_softmax(head(x).squeeze(-1).masked_fill(~mask, -1e9), -1)

    def kl(head, t, rows):
        x, old, mask, _ = t
        rows = torch.as_tensor(rows, device=dev)
        new = logp(head, x[rows], mask[rows])
        return torch.where(mask[rows], old[rows].exp() * (old[rows] - new), 0.0).sum(-1), new.argmax(-1) != old[rows].argmax(-1)

    def learn(rows, part):
        head = copy.deepcopy(model.score)
        opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.0)
        x, _, mask, s = lesson
        for step in range(a.steps):
            for g in opt.param_groups:  # up in the first 5%, then down to 0
                g["lr"] = a.lr * min(1.0, 20 * step / a.steps + 0.05) * (1 - step / a.steps)
            i = torch.as_tensor(rng.choice(rows, min(256, len(rows)), replace=False), device=dev)
            lp = logp(head, x[i], mask[i])
            gain = (lp.exp() * torch.where(mask[i], s[i] - a.tau * lp, 0.0)).sum(-1).mean()
            n = int(rng.choice(len(keep), p=share))
            free = np.flatnonzero(held[:len(keep[n][1])] != part)
            still = kl(head, keep[n], rng.choice(free, min(256, len(free)), replace=False))[0].mean()
            opt.zero_grad()
            (a.beta * still - gain).backward()
            opt.step()
        return head

    def judge(head, rows, part):
        """on pages: score of the head's first choice less that of the network's, and of the best option less that; ordinary decisions: KL and how many first choices change, by table"""
        with torch.no_grad():
            x, old, mask, s = lesson
            i = torch.as_tensor(rows, device=dev)
            r = torch.arange(len(i), device=dev)
            before = s[i][r, old[i].argmax(-1)]
            got = s[i][r, logp(head, x[i], mask[i]).argmax(-1)] - before
            best = s[i].masked_fill(~mask[i], -1e9).max(-1).values - before
            still = [kl(head, t, np.flatnonzero(held[:len(t[1])] == part) if part is not None else np.arange(len(t[1]))) for t in keep]
        return got.cpu().numpy(), best.cpu().numpy(), [[(float(d.mean()), float(c.float().mean()), len(d)) for d, c in half] for half in (still[:k], still[k:])]

    def tell(got, best, still, of):
        print(f"{of}: the first choice is worth {got.mean():+.3f} +-{got.std() / len(got) ** .5:.3f} more, of {best.mean():.3f}; ordinary decisions, in fights / outside: "
              + ", ".join(f"KL {np.average([x[0] for x in half], weights=[x[2] for x in half]):.5f}, another first choice {100 * np.average([x[1] for x in half], weights=[x[2] for x in half]):.2f}%" for half in still)
              + f"; {time.time() - t0:.0f} s", flush=True)
    if not a.out:
        parts = [(np.flatnonzero(fold == f), judge(learn(np.flatnonzero(fold != f), f), np.flatnonzero(fold == f), f)) for f in range(5)]
        got, best, ev = np.concatenate([p[1][0] for p in parts]), np.concatenate([p[1][1] for p in parts]), np.concatenate([event[p[0]] for p in parts])
        tell(got, best, [[x for p in parts for x in p[1][2][h]] for h in (0, 1)], "saves it has not seen")
        for name in sorted(set(ev), key=lambda n: -(ev == n).sum()):
            print(f"  {name:24} {(ev == name).sum():5} pages  {got[ev == name].mean():+.3f} +-{got[ev == name].std() / (ev == name).sum() ** .5:.3f} of {best[ev == name].mean():.3f}")
        return
    head = learn(np.arange(len(train)), None)
    tell(*judge(head, np.arange(len(train)), None), "its own pages")
    model.score.load_state_dict(head.state_dict())
    save(model, a.out, taught_from=a.ckpt)
    print("saved", a.out)


def apply(a) -> None:
    import torch
    old, new = (torch.load(p, map_location="cpu", weights_only=False)["state"] for p in (a.ckpt, a.taught))
    change = {k: new[k] - old[k] for k in new if not torch.equal(new[k], old[k])}
    assert change and all(k.startswith("score.") for k in change), sorted(change)
    for path in a.states:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert "taught" not in ck["meta"], f"{path} is taught already"
        for k, d in change.items():
            ck["state"][k] += d.to(ck["state"][k].dtype)
        ck["meta"]["taught"] = os.path.basename(a.taught)
        with open(path + ".tmp", "wb") as f:
            torch.save(ck, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(path + ".tmp", path)
        print("taught", path, {k: round(float(d.norm() / old[k].norm()), 4) for k, d in change.items()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, func, minutes in (("pages", pages, 60), ("plain", plain, 15)):
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        p.add_argument("ckpt"), p.add_argument("saves"), p.add_argument("out")
        p.add_argument("--minutes", type=float, default=minutes), p.add_argument("--seed", type=int, default=0), p.add_argument("--min-free-gb", type=float, default=3.8)
        p.add_argument("--rewards", default="configs/rewards_promise_clear.json", help="as the checkpoint was trained with")
    p = sub.add_parser("fit")
    p.set_defaults(func=fit)
    p.add_argument("ckpt"), p.add_argument("out", nargs="?", default=""), p.add_argument("--pages", required=True), p.add_argument("--plain", required=True)
    p.add_argument("--tau", type=float, default=0.03), p.add_argument("--beta", type=float, default=30.0), p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--steps", type=int, default=600), p.add_argument("--most", type=int, default=20000, help="ordinary decisions of each kind")
    p = sub.add_parser("apply")
    p.set_defaults(func=apply)
    p.add_argument("ckpt"), p.add_argument("taught"), p.add_argument("states", nargs="+")
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
