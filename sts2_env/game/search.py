"""Combat search (plan S5): at a fight's decision, try the policy's best few moves in re-sampled copies of the fight.

The real engine keeps the save in front of the room and the action commands since
(patches/sts2-cli-search.patch, keep_room_saves). On a search engine, load_save + the same commands rebuild the
fight exactly; reseed then re-samples everything the player cannot know (draw order, enemy move rolls, random
effects), so no copy follows the real run's future. Each of the top-k moves is played in the same W worlds, and
the policy plays on to the start of the next turn (or the fight's end); score = the rewards on the way + the value
there (the return the value head was trained on, gamma 1). The move with the best mean score is played.

The real env must have the training rewards (reward_shaping=True, the run's rewards file): the HP part of the
return is shaped, so the value alone would favour the copy that lost HP. Search engines run the same patched engine.
"""
from __future__ import annotations

import copy
import json
import logging
import queue
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from sts2_env.game.client import GameClient
from sts2_env.game.entity_model import collate

logger = logging.getLogger(__name__)
_NOT_COPIED = ("_client", "_spare")  # engine processes stay with their env
_SAME = ("player", "hand", "enemies", "energy", "round", "decision")  # rebuilt fight must match the real one here


def keep_room_saves(env) -> None:
    """Turn on the room saves in the env's engine (after each reset: a reused or prefetched process may be new)."""
    env._client.request({"cmd": "keep_room_saves", "on": True})


class Search:
    def __init__(self, model, engines: int = 4, k: int = 3, worlds: int = 8, cli_dir=None, seed: int = 0,
                 max_rollout: int = 60):
        self.model, self.k, self.worlds, self.max_rollout = model, k, worlds, max_rollout
        self.free: queue.Queue = queue.Queue()
        for _ in range(engines):
            c = GameClient(cli_dir, timeout=30.0)
            c.start()
            self.free.put(c)
        self.cli_dir = cli_dir
        self.pool = ThreadPoolExecutor(engines)
        self.lock = threading.Lock()  # one forward pass at a time (the engines are what runs in parallel)
        self.rng = np.random.default_rng(seed)  # world seeds: unrelated to the run's own seed
        self.stats = {"searched": 0, "changed": 0, "skipped": 0, "mismatch": 0}
        self.reasons: Counter = Counter()  # why copies failed (a decision with any failed copy counts as a mismatch)

    def close(self) -> None:
        self.pool.shutdown()
        while not self.free.empty():
            self.free.get().close()

    def _forward(self, e: dict):
        with self.lock, torch.no_grad():
            logits, value = self.model(collate([e]))
        return logits[0].float(), float(value[0])

    def choose(self, env) -> int | None:
        """Index into env.entities()["cand_action"] of the move to play, or None (play the policy's own)."""
        s = env._state or {}
        if s.get("decision") != "combat_play":
            return None
        room = env._client.request({"cmd": "get_room_save"})
        e = env.entities()
        n = len(e["cand_action"])
        if room.get("type") != "room_save" or n < 2:
            self.stats["skipped"] += 1
            return None
        logits, _ = self._forward(e)
        top = [int(j) for j in logits[:n].argsort(descending=True)[: self.k]]
        snap = {k: v for k, v in env.__dict__.items() if k not in _NOT_COPIED}
        seeds = [int(x) for x in self.rng.integers(1, 2**62, self.worlds)]
        jobs = [(j, w) for w in range(self.worlds) for j in range(len(top))]
        scores = np.full((len(top), self.worlds), np.nan)
        for (j, w), sc in zip(jobs, self.pool.map(lambda jw: self._world(env, snap, room, seeds[jw[1]],
                                                                          int(e["cand_action"][top[jw[0]]])), jobs)):
            scores[j, w] = sc
        if np.isnan(scores).any():  # a copy did not rebuild the real fight: trust the policy
            self.stats["mismatch"] += 1
            return None
        best = top[int(scores.mean(1).argmax())]
        self.stats["searched"] += 1
        self.stats["changed"] += best != top[0]
        return best

    def _world(self, env, snap: dict, room: dict, seed: int, action: int) -> float:
        c = self.free.get()
        try:
            if not c.alive:
                c.start()
            st = c.request({"cmd": "load_save", "json": room["json"]})
            acts = [json.loads(a) for a in room.get("actions") or []]
            if st.get("decision") == "map_select" and (not acts or acts[0].get("action") != "select_map_node"):
                st = c.request({"cmd": "action", "action": "select_map_node", "args": {"col": room["col"], "row": room["row"]}})
            for cmd in acts:
                st = c.request(cmd)
            real = env._state or {}
            off = [k for k in _SAME if json.dumps(st.get(k), sort_keys=True) != json.dumps(real.get(k), sort_keys=True)]
            if off:
                logger.warning("search: the rebuilt fight differs from the real one (%s); skipping this decision", off)
                err = f" (engine error: {str(st.get('message'))[:60]})" if st.get("type") == "error" else ""
                self.reasons["differs: " + ",".join(off) + err] += 1
                return float("nan")
            c.request({"cmd": "reseed", "seed": seed})  # before the first move: nothing below sees the real future
            shell = object.__new__(type(env))
            shell.__dict__.update(copy.deepcopy(snap))
            shell._client, shell._spare, shell.reuse_engine, shell.boss_save_dir = c, None, True, None
            score, left = self._rollout(shell, action)
            if left:  # the copy finished the fight: a process that has won a fight (A10: entered the second final
                c.close()  # boss) ends the next copy's map move to that boss in game_over; a fresh one does not (12-21)
            return score
        except Exception as exc:  # noqa: BLE001 - a failed copy only costs this decision its search
            logger.warning("search: a copy failed: %s", exc)
            self.reasons[f"error: {type(exc).__name__}: {str(exc)[:80]}"] += 1
            c.close()
            return float("nan")
        finally:
            self.free.put(c)

    def _rollout(self, shell, action: int) -> tuple[float, bool]:
        """Score of *action* in this copy, and whether its engine must be restarted: the copy got past the fight (won
        it, or the run) or ended inside a card choice."""
        start = (shell._state or {}).get("round")
        fight = shell.total_floor
        _, total, term, trunc, _ = shell.step(action)
        for _ in range(self.max_rollout):
            st = shell._state or {}
            # A card choice carries no round: play through it. Stopping there (until 12-22) cut the look-ahead short,
            # and the open choice broke every later fight rebuilt on that engine (the "13% mismatches" of 12-21).
            if term or trunc or not shell._in_combat or (st.get("decision") == "combat_play" and st.get("round") != start):
                break
            e = shell.entities()
            if len(e["cand_action"]) == 0:
                a = int(np.flatnonzero(shell.action_masks())[0])
            else:
                logits, _ = self._forward(e)
                a = int(e["cand_action"][int(logits[: len(e["cand_action"])].argmax())])
            _, r, term, trunc, _ = shell.step(a)
            total += r
        left = (shell._won if term else not shell._in_combat) or shell.total_floor != fight
        left = left or (not term and (shell._state or {}).get("decision") == "card_select")
        if term or trunc:
            return float(total), left
        return float(total) + self._forward(shell.entities())[1], left
