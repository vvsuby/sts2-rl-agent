"""Search (plan S5): at a decision, try the policy's best few moves in re-sampled copies of the game.

The real engine keeps the save in front of the room and the action commands since
(patches/sts2-cli-search.patch, keep_room_saves). A second engine rebuilds the fight from them (rebuild) and re-samples
everything the player cannot know (draw order, enemy move rolls, random effects), so no copy follows the real run's
future. Each of the candidates is played in the same W worlds, and the policy plays on to the start of the next turn (or
the fight's end; outside fights to the map); score = the rewards on the way + the value there (the return the value head
was trained on, gamma 1).

The real env must have the training rewards (reward_shaping=True, the run's rewards file): the HP part of the
return is shaped, so the value alone would favour the copy that lost HP. Both engines are built with the patch.
No torch here: *think* is the caller's (eval_rules.gpu_worker asks the one model on the GPU).
"""
from __future__ import annotations

import json
import logging
import os
import pickle
from collections import Counter

import numpy as np

from sts2_env.game.client import GameClient

logger = logging.getLogger(__name__)
_NOT_COPIED = ("_client", "_spare")  # engine processes stay with their env
_SAME = ("player", "hand", "enemies", "energy", "round", "decision", "cards")  # rebuilt fight must match the real one here
# Decisions whose outcome was rolled beforehand and cannot be rolled anew in a copy: the encounters and events behind the
# map's rooms, what lies under the sphere. Neither is the ancient after an act's boss: nothing is searched in its room.
_ROLLED = ("map_select", "crystal_sphere")
ROOM_MAX = 40  # choices searched in one room outside fights: a card was turned on and off again without end (--eps, 12-23)


def keep_room_saves(env) -> None:
    """Turn on the room saves in the env's engine (after each reset: a reused or prefetched process may be new)."""
    env._client.request({"cmd": "keep_room_saves", "on": True})


def twin_key(env, action: int) -> str:
    """The same for two moves that do the same: another copy of the card, in the hand or among the cards to choose from. Of the best
    three moves in a fight 2.4 were different, and of 8% of the choices none (12-24)."""
    cmd, st = env._legal()[action], env._state or {}
    args = dict(cmd.get("args") or {}, **{k: v for k, v in cmd.items() if k == "toggle"})
    what = "toggle" if "toggle" in cmd else cmd["action"]
    at, cards = {"play_card": ("card_index", "hand"), "select_cards": ("indices", "cards"), "toggle": ("toggle", "cards")}.get(what, (None, None))
    if at:
        args[at] = [{k: v for k, v in st[cards][int(i)].items() if k != "index"} for i in str(args[at]).split(",")]
    return json.dumps([what, args], sort_keys=True)


class Search:
    """k: the policy's best k different moves are tried, of those it gives at least p_min. worlds: copies per move. z: another move
    than the policy's is played if it scores better by more than z standard errors (over the worlds) of the difference;
    tau_fight > 0: instead the one with the best log-probability + score / tau_fight.
    tau > 0: decisions outside fights too, where hardly any dice fall on the way to the map and the error is the value
    head's own: the move with the best log-probability + score / tau. eps > 0: there every option is tried, its probability
    mixed with this much of an even choice (the policy may have unlearned one, as card removal in the line until 12-23).
    turns: a fight's copy plays on to the first move of the turn this many turns later. temps: train_entity --fight-temp, --ooc-temp
    of the network's training: its probabilities are those of logits / temperature.
    think(env, e) -> (logits, value)."""

    def __init__(self, think, k: int = 3, worlds: int = 8, p_min: float = 0.02, z: float = 1.0, tau: float = 0.0,
                 tau_fight: float = 0.0, eps: float = 0.0, turns: int = 1, seed: int = 0, cli_dir=None, max_rollout: int = 60,
                 temps: tuple = (1.0, 1.0)):
        self.think, self.k, self.worlds, self.p_min, self.z, self.tau = think, k, worlds, p_min, z, tau
        self.tau_fight, self.eps, self.turns, self.max_rollout, self.temps = tau_fight, eps, turns, max_rollout * turns, temps
        self.client, self.save = GameClient(cli_dir, timeout=30.0), None  # save: the one the engine holds
        self.bad = None  # the save of a room in which a copy failed: not searched any more
        self.here = None, 0  # the save of the present room, choices searched there outside fights
        self.rng = np.random.default_rng(seed)  # world seeds: unrelated to the run's own seed
        self.stats = {"searched": 0, "changed": 0, "sure": 0, "mismatch": 0, "gain": 0.0, "outside": 0, "outside_changed": 0, "outside_gain": 0.0}
        self.reasons: Counter = Counter()  # why copies failed (a decision with any failed copy counts as a mismatch)
        self.last = None  # (candidates, their probabilities, scores [candidate, world]) of the last search

    def close(self) -> None:
        self.client.close()

    def choose(self, env, e: dict, logits: np.ndarray) -> int | None:
        """Index into e["cand_action"] of the move to play, or None (play the policy's own)."""
        self.last = None
        fight, st = env._in_combat, env._state or {}
        if not fight and (not self.tau or st.get("decision") in _ROLLED or (st.get("context") or {}).get("room_type") == "Boss"):
            return None
        p = np.exp((logits - logits.max()) / self.temps[0 if fight else 1])
        p /= p.sum()
        k, p_min = self.k, self.p_min
        if self.eps and not fight:
            p, k, p_min = (1 - self.eps) * p + self.eps / len(p), len(p), 0.0
        top, seen = [], set()
        for j in np.argsort(-p, kind="stable").tolist():
            if len(top) == k or p[j] < p_min:
                break
            if (what := twin_key(env, int(e["cand_action"][j]))) not in seen:
                seen.add(what)
                top.append(j)
        if len(top) < 2:
            self.stats["sure"] += 1
            return None
        room = env._client.request({"cmd": "get_room_save"})
        if room.get("type") != "room_save":
            self.reasons["no room save"] += 1
            return None
        if room["json"] == self.bad:
            self.stats["mismatch"] += 1
            return None
        if not fight:
            self.here = room["json"], self.here[1] + 1 if room["json"] == self.here[0] else 1
            if self.here[1] > ROOM_MAX:
                self.reasons["the same room for too long"] += 1
                return None
        snap = pickle.dumps({k: v for k, v in env.__dict__.items() if k not in _NOT_COPIED}, -1)
        seeds = [int(x) for x in self.rng.integers(1, 2**62, self.worlds)]
        scores, live = np.zeros((len(top), self.worlds)), list(range(len(top)))
        for w, seed in enumerate(seeds):
            if w == 2:  # half of the moves end exactly as the policy's own (the same cards in another order, 12-23)
                live = [i for i in live if i == 0 or (scores[i, :2] != scores[0, :2]).any()]
                if len(live) == 1 or (scores[:, 0] == scores[:, 1]).all():  # ... or no dice on the way
                    scores = scores[:, :2]
                    break
            for i in range(len(top)):
                scores[i, w] = self._world(env, snap, room, seed, int(e["cand_action"][top[i]])) if i in live else scores[0, w]
                if np.isnan(scores[i, w]):  # a copy did not rebuild the real fight: trust the policy
                    self.stats["mismatch"] += 1
                    self.bad = room["json"]
                    return None
        self.last = top, p[top], scores
        better = scores - scores[0]
        mean, err = better.mean(1), better.std(1, ddof=1) / np.sqrt(better.shape[1])
        tau = self.tau_fight if fight else self.tau
        if tau:
            best = int(np.argmax(np.log(p[top]) + mean / tau))
        else:
            best = int(np.argmax(np.where(mean > self.z * err, mean, 0.0)))  # 0: the policy's own
        for k, v in zip(("searched", "changed", "gain") if fight else ("outside", "outside_changed", "outside_gain"), (1, best != 0, float(mean[best]))):
            self.stats[k] += v
        return top[best]

    def _world(self, env, snap: bytes, room: dict, seed: int, action: int) -> float:
        c = self.client
        try:
            if not c.alive:
                c.start()
                self.save = None
            new = {} if room["json"] == self.save else {"json": room["json"]}
            st = c.request({"cmd": "rebuild", "col": room["col"], "row": room["row"], "actions": room["actions"], "seed": seed, **new})
            self.save = room["json"]
            real = env._state or {}
            off = [k for k in (_SAME if env._in_combat else st) if json.dumps(st.get(k), sort_keys=True) != json.dumps(real.get(k), sort_keys=True)]
            if off:
                logger.warning("search: the rebuilt fight differs from the real one (%s); skipping this decision", off)
                err = f" (engine error: {str(st.get('message'))[:60]})" if st.get("type") == "error" else ""
                self.reasons["differs: " + ",".join(off) + err] += 1
                self._note({"why": {k: [st.get(k), real.get(k)] for k in off}, "room": room, "seed": seed})
                c.close()  # whatever it was, not in the next copy too
                return float("nan")
            shell = object.__new__(type(env))
            shell.__dict__.update(pickle.loads(snap))
            shell._client, shell._spare, shell.reuse_engine, shell.boss_save_dir = c, None, True, None
            return self._rollout(shell, action)
        except Exception as exc:  # noqa: BLE001 - a failed copy only costs this decision its search
            logger.warning("search: a copy failed: %s", exc)
            self.reasons[f"error: {type(exc).__name__}: {str(exc)[:80]}"] += 1
            self._note({"why": str(exc), "room": room, "seed": seed, "action": env._legal().get(action)})
            c.close()
            return float("nan")

    @staticmethod
    def _note(failed: dict) -> None:
        """STS2_SEARCH_FAILED=<file>: the rooms whose copies failed, one JSON line each, to build them again."""
        if os.environ.get("STS2_SEARCH_FAILED"):
            with open(os.environ["STS2_SEARCH_FAILED"], "a", encoding="utf-8") as f:
                f.write(json.dumps(failed) + "\n")

    def _rollout(self, shell, action: int) -> float:
        """Score of *action* in this copy: the policy plays on to the next turn's first move (*turns*), or past the fight; outside
        fights to the map or a fight."""
        st = shell._state or {}
        fight, turn = shell._in_combat, st.get("round")
        _, total, term, trunc, _ = shell.step(action)
        for _ in range(self.max_rollout):
            st = shell._state or {}
            if term or trunc or shell._in_combat != fight or (not fight and st.get("decision") == "map_select"):
                break
            # A card choice carries no round: play through it. Stopping there (until 12-22) cut the look-ahead short,
            # and the open choice broke every later fight rebuilt on that engine (the "13% mismatches" of 12-21).
            if fight and st.get("decision") == "combat_play":
                turn = turn or st.get("round")
                if st.get("round") - turn >= self.turns:
                    break
            e = shell.entities()
            if len(e["cand_action"]) == 0:
                a = int(np.flatnonzero(shell.action_masks())[0])
            elif len(e["cand_action"]) == 1:
                a = int(e["cand_action"][0])
            else:
                a = int(e["cand_action"][int(np.argmax(self.think(shell, e)[0]))])
            _, r, term, trunc, _ = shell.step(a)
            total += r
        if shell._engine_error:
            raise RuntimeError(shell._engine_error)
        if term or trunc:
            return float(total)
        if fight:  # no promise in a fight's score (env._show_promise): else the turn that ends it would gain by the promise
            shell._shown, shell._partners = (), {}
        return float(total) + self.think(shell, shell.entities())[1]
