"""STS2GameEnv: the STS2RunEnv interface on top of the real game (sts2-cli).

Same observation Dict (built by ``_build_observation_space`` from the same
include_* flags), same ``Discrete(TOTAL_ACTIONS)`` action space laid out by
``_LAYOUT``, same ``action_masks()`` and info keys, so the training scripts
only swap the class.  One step is one agent decision; engine-internal
decisions ("unknown") are resolved inside step().

Engine failures (process death, response timeout, ``combat_turn_timeout``,
an action rejected twice) end the episode as truncated with reward 0 and
``info["engine_error"]``; the next reset() starts a fresh process.
Differences from the simulator are listed in docs/GAME_BACKEND.md.
"""

from __future__ import annotations

import copy
import pickle
import json
import logging
import os
import re
import threading
import zlib
from types import SimpleNamespace
from collections import Counter
from typing import Any

import gymnasium
import numpy as np
from gymnasium import spaces

from sts2_env.core.constants import (
    ACTION_END_TURN,
    MAX_ENEMIES,
    MAX_HAND_SIZE,
    MAX_POTION_SLOTS,
    POTION_ACTION_START,
    POTION_TARGET_OPTIONS,
)
from sts2_env.core.enums import PotionUsageType
from sts2_env.core.rng import INT_MAX_EXCLUSIVE
from sts2_env.game.client import GameClient, GameEngineError
from sts2_env.game.entities import brings, encode_entities, enemy_hp, from_engine, unpacked
from sts2_env.game.observation import UNMAPPED, encode_state, potion_id, relic_name
from sts2_env.gym_env import run_env as R
from sts2_env.potions.base import get_potion_model
from sts2_env.run.run_manager import RunManager

logger = logging.getLogger(__name__)
L = R._LAYOUT

PHASE_OF_DECISION = {
    "map_select": RunManager.PHASE_MAP_CHOICE,
    "combat_play": RunManager.PHASE_COMBAT,
    "card_reward": RunManager.PHASE_CARD_REWARD,
    "bundle_select": RunManager.PHASE_CARD_REWARD,
    "potion_reward": RunManager.PHASE_CARD_REWARD,
    "shop": RunManager.PHASE_SHOP,
    "rest_site": RunManager.PHASE_REST_SITE,
    "event_choice": RunManager.PHASE_EVENT,
}
AGENT_DECISIONS = set(PHASE_OF_DECISION) | {"card_select", "crystal_sphere", "game_over"}
# Crystal Sphere: one action per (hidden cell, tool), numbered past the flat layout (the token
# policy scores candidates, not slots; the flat policies take fallback_command's first one).
CRYSTAL_TOOLS = ("big", "small")


def crystal_action(x: int, y: int, tool: str) -> int:
    return R.TOTAL_ACTIONS + (y * 11 + x) * len(CRYSTAL_TOOLS) + CRYSTAL_TOOLS.index(tool)


# Offers past a decision's flat slots (shops hold up to ~14 items, an act's first map row 6 nodes) get
# numbers past the Crystal Sphere's: only the token policy, which scores candidates, can pick them.
OVERFLOW = R.TOTAL_ACTIONS + 11 * 11 * len(CRYSTAL_TOOLS)
_COMBAT_ROOMS = {"Monster", "Elite", "Boss"}
# Unmasked when a decision has no mapped action; step() then sends fallback_command().
_DEFAULT_SLOT = {
    "map_select": L.map_start,
    "card_reward": L.card_reward_start,
    "bundle_select": L.card_reward_start,
    "shop": L.shop_start,
    "rest_site": L.rest_start,
    "event_choice": L.event_start,
}
# (list key, slots) per decision, to count offers that do not fit the layout.
_CAPACITY = {
    "map_select": ("choices", L.map_size),
    "card_reward": ("cards", L.card_reward_size - 1 + L.card_reward_extra_size),
    "bundle_select": ("bundles", L.card_reward_size - 1),
    "event_choice": ("options", L.event_size),
    "rest_site": ("options", L.rest_size),
    "card_select": ("cards", L.combat_size - 1),
}


def _cmd(action: str, **args: Any) -> dict:
    cmd: dict[str, Any] = {"cmd": "action", "action": action}
    if args:
        cmd["args"] = args
    return cmd


def _cmd_key(cmd: dict) -> str:
    return json.dumps(cmd, sort_keys=True)


# Moves that cannot help, masked so no policy learns or keeps them (AlphaDefect masks resting at
# full HP too, but its networks still drink heal potions at full HP).
HEAL_ONLY_POTIONS = {"BloodPotion"}  # the game's only potion whose sole effect is a heal
# What goes with a promised card, from our own practice runs (12-29): card -> {card or "R:relic": strength up to 1}, at most 6 cards and 4 relics each
with open(os.path.join(os.path.dirname(__file__), "partners.json"), encoding="utf-8") as _f:
    PARTNERS = json.load(_f)
SAVE_ROOMS = {"Elite": (4, 3), "Monster": (7, 12)}  # room of a map choice: its save group is act + the first; one choice in the second is kept
REST_REWARD_RELICS = {"DREAM_CATCHER", "TINY_MAILBOX", "STONE_HUMIDIFIER"}  # resting gives more than HP


def _full_hp(state: dict) -> bool:
    p = state.get("player") or {}
    return (p.get("hp") or 0) >= (p.get("max_hp") or 1)


def _pointless_rest(state: dict, opts: list) -> bool:
    """Resting heals nothing and gives nothing else, and something else is on offer."""
    relics = {relic_name(r.get("name")) for r in (state.get("player") or {}).get("relics") or []}
    return len(opts) > 1 and _full_hp(state) and not relics & REST_REWARD_RELICS


def _potion_usable(name: str | None) -> bool:
    pid = potion_id(name)
    model = get_potion_model(pid) if pid else None
    return model is None or model.usage_type != PotionUsageType.AUTOMATIC


PURPOSE_WORDS = (("upgrade", "upgrade"), ("remove", "remove"), ("transform", "transform"),
                 ("enchant", "enchant"), ("duplicate", "duplicate"), ("copy", "duplicate"))


# ... and from the line the game shows over the cards (the engine's "prompt", 12-28). Lines that are not here ask for a card to get.
PROMPTS = {"TO_UPGRADE": "upgrade", "COMBAT_REWARD_CARD_UPGRADE": "upgrade", "TO_REMOVE": "remove", "COMBAT_REWARD_CARD_REMOVAL": "remove",
           "TO_TRANSFORM": "transform", "CLAWS": "transform", "TO_ENCHANT": "enchant", "DOLLYS_MIRROR": "duplicate", "DUAL_WIELD": "duplicate",
           "TO_EXHAUST": "exhaust", "ASHWATER": "exhaust", "PURITY": "exhaust",
           "TO_DISCARD": "discard", "GAMBLERS_BREW": "discard", "GAMBLING_CHIP": "discard"}


def select_purpose(before: dict, cmd: dict) -> str | None:
    """What a card selection opened by *cmd* is for, from the choice that opened it (observation v3; engines without "prompt"):
    rest-site Smith, the shop's card removal, or an event option whose text names it."""
    d, a, g = before.get("decision"), cmd.get("action"), cmd.get("args") or {}
    if a == "remove_card":
        return "remove"
    if a == "choose_option" and d in ("rest_site", "event_choice"):
        o = next((x for x in before.get("options") or [] if x.get("index") == g.get("option_index")), {})
        if o.get("option_id") == "SMITH":
            return "upgrade"
        text = f"{o.get('title') or ''} {o.get('description') or ''}".lower()
        return next((p for w, p in PURPOSE_WORDS if w in text), None)
    return None


def save_ascension(path: str, default: int) -> int:
    """The ascension a boss save was taken at: <seed>_A<ascension>_a<act>_f<floor>.save; saves from
    before runs had their own ascension carry none and were all taken at the env's."""
    m = re.search(r"_A(\d+)_a\d+_f\d+\.save$", os.path.basename(path))
    return int(m.group(1)) if m else default


def _merge_routes(rs: list) -> dict | None:
    """Min / max over several routes' summaries (the routes from any of these nodes)."""
    rs = [r for r in rs if r]
    if not rs:
        return None
    out = {k: (min(r[k][0] for r in rs), max(r[k][1] for r in rs)) for k, v in rs[0].items() if isinstance(v, tuple)}
    out["len"] = max(r["len"] for r in rs)
    return out


ROUTE_KINDS = ("RestSite", "Elite", "Shop", "Monster", "Unknown", "Treasure", "Marked")  # Marked: Fur Coat's rooms (12-28), of any kind


def route_summary(m: dict) -> dict:
    """For each node of a get_map reply: min / max rooms of each kind on its routes to the boss
    (itself included), its floors to go and "here", its own mark; ("here", col, row) = the same from the node's children."""
    nodes = {(n["col"], n["row"]): n for row in m.get("rows") or [] for n in row}
    memo: dict = {}

    def walk(key):
        if key not in memo:
            n = nodes.get(key)
            if n is None:  # the boss or off the map
                memo[key] = {**{k: (0, 0) for k in ROUTE_KINDS}, "len": 0}
            else:
                kids = _merge_routes([walk((c["col"], c["row"])) for c in n.get("children") or []]) or                     {**{k: (0, 0) for k in ROUTE_KINDS}, "len": 0}
                marked = bool(n.get("marked"))
                own = {k: tuple(x + (marked if k == "Marked" else n.get("type") == k) for x in kids[k]) for k in ROUTE_KINDS}
                memo[key] = {**own, "len": kids["len"] + 1, "here": int(marked)}
        return memo[key]

    out = {key: walk(key) for key in nodes}
    for key, n in nodes.items():
        out[("here",) + key] = _merge_routes([walk((c["col"], c["row"])) for c in n.get("children") or []])
    return out


def legal_actions(
    state: dict,
    selected: frozenset | set = frozenset(),
    skip: frozenset | set = frozenset(),
) -> dict[int, dict]:
    """Map every legal action index to what it sends.

    Values are engine commands, or ``{"toggle": i}`` for a local multi-select
    toggle.  *selected* holds the toggled card_select indices; *skip* holds
    shop purchases and event options (by :func:`_cmd_key`) that already proved
    to be no-ops.
    """
    d = state.get("decision")
    out: dict[int, dict] = {}
    if d == "combat_play":
        c0 = L.combat_start
        out[c0 + ACTION_END_TURN] = _cmd("end_turn")
        n_enemies = min(len(state.get("enemies") or []), MAX_ENEMIES)
        for i, card in enumerate((state.get("hand") or [])[:MAX_HAND_SIZE]):
            if not card.get("can_play"):
                continue
            idx = card.get("index", i)
            if card.get("target_type") == "AnyEnemy":
                for j in range(n_enemies):
                    out[c0 + 1 + MAX_HAND_SIZE + i * MAX_ENEMIES + j] = _cmd("play_card", card_index=idx, target_index=j)
            else:
                out[c0 + 1 + i] = _cmd("play_card", card_index=idx)
        for pot in (state.get("player") or {}).get("potions") or []:
            slot = pot.get("index", -1)
            if not 0 <= slot < MAX_POTION_SLOTS or not _potion_usable(pot.get("name")):
                continue
            if potion_id(pot.get("name")) in HEAL_ONLY_POTIONS and _full_hp(state):
                continue
            base = c0 + POTION_ACTION_START + slot * POTION_TARGET_OPTIONS
            if pot.get("target_type") == "AnyEnemy":
                for j in range(n_enemies):
                    out[base + 1 + j] = _cmd("use_potion", potion_index=slot, target_index=j)
            else:
                out[base] = _cmd("use_potion", potion_index=slot)
    elif d == "map_select":
        for k, c in enumerate(state.get("choices") or []):
            out[L.map_start + k if k < L.map_size else OVERFLOW + k] = _cmd("select_map_node", col=c["col"], row=c["row"])
    elif d == "card_reward":
        n = len(state.get("cards") or [])
        for k in range(min(n, 3)):
            out[L.card_reward_start + k] = _cmd("select_card_reward", card_index=k)
        for k in range(3, min(n, 3 + L.card_reward_extra_size)):
            out[L.card_reward_extra_start + k - 3] = _cmd("select_card_reward", card_index=k)
        if state.get("can_skip", True):
            out[L.card_reward_start + 3] = _cmd("skip_card_reward")
        for k, o in enumerate(state.get("other_options") or []):  # Driftwood's reroll, Pael's Wing's sacrifice
            out[OVERFLOW + k] = _cmd("card_reward_option", option=o)
    elif d == "potion_reward":  # the belt is full: leave the potion, or take it for one of those held
        out[L.card_reward_start + 3] = _cmd("skip_potion")
        for pot in (state.get("player") or {}).get("potions") or []:
            out[OVERFLOW + pot["index"]] = _cmd("take_potion", potion_index=pot["index"])
    elif d == "bundle_select":
        for k in range(min(len(state.get("bundles") or []), 3)):
            out[L.card_reward_start + k] = _cmd("select_bundle", bundle_index=k)
    elif d == "card_select":
        n = min(len(state.get("cards") or []), L.combat_size - 1)
        lo = min(int(state.get("min_select") or 0), n)
        hi = int(state.get("max_select") or 1)
        if hi <= 1:
            for k in range(n):
                out[L.combat_start + 1 + k] = _cmd("select_cards", indices=str(k))
            if lo <= 0:
                out[L.combat_start] = _cmd("skip_select")
        else:
            for k in range(n):
                # Add-only: a picked card cannot be un-picked, so a greedy policy
                # cannot loop on one card forever; confirm stays open once >= min.
                if k not in selected and len(selected) < hi:
                    out[L.combat_start + 1 + k] = {"toggle": k}
            if len(selected) >= lo:
                out[L.combat_start] = (
                    _cmd("select_cards", indices=",".join(map(str, sorted(selected))))
                    if selected else _cmd("skip_select")
                )
    elif d in ("event_choice", "rest_site"):
        opts = [
            o for o in state.get("options") or []
            if not o.get("is_locked") and o.get("is_enabled", True)
        ]
        if d == "rest_site" and _pointless_rest(state, opts):
            opts = [o for o in opts if o.get("option_id") != "HEAL"]
        start, size = (L.event_start, L.event_size) if d == "event_choice" else (L.rest_start, L.rest_size)
        for k, o in enumerate(opts[:size]):
            c = _cmd("choose_option", option_index=o["index"])
            if _cmd_key(c) not in skip:
                out[start + k] = c
    elif d == "crystal_sphere":
        for y, row in enumerate(state.get("grid") or []):
            for x, cell in enumerate(row):
                if cell == "#":
                    for tool in CRYSTAL_TOOLS:
                        out[crystal_action(x, y, tool)] = _cmd("crystal_sphere_click", x=x, y=y, tool=tool)
    elif d == "shop":
        out[L.shop_start] = _cmd("leave_room")
        gold = (state.get("player") or {}).get("gold") or 0
        buys = [
            _cmd(action, **{arg: item["index"]})
            for kind, action, arg in (
                ("cards", "buy_card", "card_index"),
                ("relics", "buy_relic", "relic_index"),
                ("potions", "buy_potion", "potion_index"),
            )
            for item in state.get(kind) or []
            if item.get("is_stocked", True) and (item.get("cost") or 0) <= gold
        ]
        removal = state.get("card_removal_cost")
        if removal is not None and removal <= gold:
            buys.insert(0, _cmd("remove_card"))
        buys = [b for b in buys if _cmd_key(b) not in skip]
        for k, b in enumerate(buys):
            out[L.shop_start + 1 + k if k < L.shop_size - 1 else OVERFLOW + k] = b
    return out


def fallback_command(state: dict) -> dict:
    """The safe default sent when the agent's action maps to nothing or is rejected."""
    d = state.get("decision")
    if d == "card_select":
        n = min(max(int(state.get("min_select") or 0), 1), len(state.get("cards") or []))
        return _cmd("select_cards", indices=",".join(map(str, range(n)))) if n else _cmd("skip_select")
    legal = {k: v for k, v in legal_actions(state).items() if "toggle" not in v}
    if legal:
        return legal[min(legal)]
    return _cmd("leave_room") if d in ("event_choice", "rest_site", "shop") else _cmd("proceed")


class STS2GameEnv(gymnasium.Env):
    """Full STS2 run on the real game engine, with STS2RunEnv's spaces.

    Takes STS2RunEnv's constructor arguments plus ``cli_dir`` (default
    ``$STS2_CLI_DIR``) and ``response_timeout`` (seconds per engine reply).
    ``boss_practice_mode`` and ``enable_neow=False`` are simulator-only.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        character_id: str = os.environ.get("STS2_CHARACTER", "Ironclad"),
        ascension_level: int = 0,
        max_steps: int = R.DEFAULT_MAX_STEPS,
        max_combat_turns: int = R.DEFAULT_MAX_COMBAT_TURNS,
        stall_turns: int = 0,
        max_acts: int = 3,
        reward_shaping: bool = False,
        terminate_after_first_combat: bool = False,
        boss_practice_mode: bool = False,
        include_deck_features: bool = False,
        enable_neow: bool = True,
        include_map_options: bool = False,
        include_deck_upgrade_counts: bool = False,
        include_enemy_rich_features: bool = False,
        include_pile_contents: bool = False,
        include_map_lookahead: bool = False,
        include_future_intents: bool = False,
        heuristic_shaping: bool = False,
        rewards: dict | None = None,
        end_on_act_clear: bool = False,
        render_mode: str | None = None,
        cli_dir: str | None = None,
        response_timeout: float = 30.0,
        prefetch_reset: bool = True,
        boss_save_dir: str | None = None,
        save_rooms: tuple = (),
        reuse_engine: bool = False,
        flat_obs: bool = True,
    ):
        super().__init__()
        if boss_practice_mode:
            raise ValueError("boss_practice_mode is simulator-only: the game backend cannot spawn a boss directly")
        if not enable_neow:
            raise ValueError("enable_neow=False is simulator-only: the game always starts with Neow")
        self.observation_space = R._build_observation_space(
            include_deck_features=include_deck_features,
            include_map_options=include_map_options,
            include_deck_upgrade_counts=include_deck_upgrade_counts,
            include_enemy_rich_features=include_enemy_rich_features,
            include_pile_contents=include_pile_contents,
            include_map_lookahead=include_map_lookahead,
            include_future_intents=include_future_intents,
        )
        self.action_space = spaces.Discrete(R.TOTAL_ACTIONS)
        self.include_map_lookahead = include_map_lookahead
        self.character_id = character_id
        self.ascension_level = self._base_ascension = ascension_level
        self.max_steps = max_steps
        self.max_combat_turns = max_combat_turns
        self.stall_turns = stall_turns  # > 0: a fight is lost after this many turns without a new low of the enemies' HP
        self.max_acts = max_acts
        self.reward_shaping = reward_shaping
        self.heuristic_shaping = heuristic_shaping
        # reward constants of run_env, with per-env overrides (e.g. {"REWARD_WIN": 4.0})
        self.R = SimpleNamespace(**{k: getattr(R, k) for k in dir(R) if k.startswith(("REWARD_", "SHAPING_"))})
        unknown = set(rewards or {}) - set(vars(self.R))
        assert not unknown, f"unknown reward constants: {unknown}"
        vars(self.R).update(rewards or {})
        self.terminate_after_first_combat = terminate_after_first_combat
        self.end_on_act_clear = end_on_act_clear
        self.render_mode = render_mode
        self._client = GameClient(cli_dir, timeout=response_timeout)
        self._cli_dir, self._timeout = cli_dir, response_timeout
        self.prefetch_reset = prefetch_reset
        # Where to keep the game's own save at each act boss's map choice (boss restarts, train_entity --boss-restart)
        self.boss_save_dir = boss_save_dir
        self.save_rooms = save_rooms  # ... and at map choices with such a room among them (SAVE_ROOMS: "Elite", "Monster"; _save_at_boss)
        # One engine process for many runs (the game's own RunManager.CleanUp between them, sts2-cli patch):
        # skips ~1 s of process start per run; same seed and actions give the same run as a fresh process.
        self.reuse_engine = reuse_engine
        self.flat_obs = flat_obs  # False: step() and reset() return None instead of the flat dict (train_entity reads entities())
        self._runs_in_process = 0
        self._spare = None
        self._state: dict | None = None
        self._episode_ended = False
        self.commit: tuple[str, ...] = ()  # the run's committed cards (reset option "commit")
        self._shown: tuple[str, ...] = ()  # those of them the network sees now (_show_promise)
        self._partners: dict[str, float] = {}  # what on offer goes with them, and how well (PARTNERS)
        self.practice = False  # the run is one fight, judged on its own (reset option "practice", _practice_reward)

    # ------------------------------------------------------------------ API

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        # options={"run_seed": "15TVL3A6FFVV", "acts": [...]} replays a recorded run's setup.
        opts = options or {}
        self._run_seed = opts.get("run_seed") or str(int(self.np_random.integers(0, INT_MAX_EXCLUSIVE)))
        # options={"ascension": n} plays this run at that ascension (train_entity --asc-curriculum);
        # a boss save keeps the ascension it was taken at, written in its name by _save_at_boss
        if opts.get("load_save"):
            self.ascension_level = save_ascension(opts["load_save"], self._base_ascension)
        else:
            self.ascension_level = int(opts.get("ascension", self._base_ascension))
        start = self._start_cmd(self._run_seed)
        if opts.get("acts"):
            start["acts"] = list(opts["acts"])
        self._stats: Counter = Counter()
        load = opts.get("load_save")
        if self.reuse_engine:
            # the process that replaces a used-up one was started during its last run (below)
            state = self._take_spare("load:" + load if load else f"{self._run_seed}@{self.ascension_level}")
            if state is not None:
                self._runs_in_process = 1
            else:
                state = self._reuse({"cmd": "load_save", "path": os.path.abspath(load)} if load else start)
        else:
            state = (self._take_spare("load:" + load) or self._load_save(load)) if load else (
                self._take_spare(f"{self._run_seed}@{self.ascension_level}"))
        loaded = bool(load) and state is not None
        if loaded:  # the save holds its dice: without new ones the same save dealt the same first hand and the same enemy rolls at every try
            self._tell({"cmd": "reseed", "seed": zlib.crc32(self._run_seed.encode())})
        self.practice = loaded and bool(opts.get("practice"))
        error = None
        for _ in range(0 if state is not None else 2):  # one retry with a fresh process
            try:
                self._client.start()
                state = self._auto_resolve(self._client.request(start))
                break
            except GameEngineError as exc:
                error = exc
                self._client.close()
        if state is None:
            raise GameEngineError(f"could not start a {self.character_id} run: {error}")
        if opts.get("start_cards") and not loaded:
            # options={"start_cards": ["RUPTURE"]}: the run starts with these cards in its deck (the
            # commitment-card probe, 12-21). Neow may still remove or transform them.
            deck = [c["id"].split(".", 1)[-1] for c in (state.get("player") or {}).get("deck") or []]
            r = self._client.request({"cmd": "set_player", "deck": deck + list(opts["start_cards"])})
            if r.get("type") != "ok":
                raise GameEngineError(f"set_player failed: {r}")
            state = {**state, "player": r["player"]}
        # options={"commit": ["RUPTURE"]}: the run is committed to these cards (12-22): the policy sees them when it
        # matters (_show_promise) and each fight that plays one pays SHAPING_COMMIT_BONUS once per card.
        self.commit = tuple(opts.get("commit") or ())
        self._shown = self._held = ()
        self._partners = {}
        if os.environ.get("STS2_TOKENS") == "1":  # the engine makes the observation of a fight (entities.from_engine)
            self._tell({"cmd": "observe", "commit": [], "ascension": self.ascension_level})
        self._commit_start = set(self.commit) <= set(opts.get("start_cards") or ()) and not loaded  # (partners may be given without them)
        self._commit_paid: set[str] = set()  # committed cards already paid for in this fight
        self._commit_n, self._commit_due = Counter(), 0.0  # fights, paid; what the last fight earned (_commit_pay)

        self._step_count = 0
        self._episode_ended = self._is_over = self._won = self._timed_out = self._stalled = False
        self._stall: tuple = (None, 0, 0, 0)  # the enemies, the last turn seen, the lowest HP of theirs since the last progress, turns since
        self._engine_error: str | None = None
        self._fallback: str | None = None
        self._act, self._act_floor, self._floor_offset = 1, 0, 0
        self._saved_acts: set[int] = set()  # groups of boss saves (see _save_at_boss) taken or loaded in this run
        self._boss_floor: dict[int, int] = {}  # act -> floor of its first boss fight
        self.start_floor = self.start_group = 0
        if loaded:  # a boss restart: the floors of the acts before this one count too
            ctx = state.get("context") or {}
            self._act = ctx.get("act") or 1
            self.start_group, self.start_floor = map(int, re.search(r"_a(\d+)_f(\d+)\.save$", load).groups())
            self._floor_offset = self.start_floor - (ctx.get("floor") or 0)
            self._saved_acts.add(self.start_group if self.start_group > 4 else self._act)
        self._phase = RunManager.PHASE_MAP_CHOICE
        self._in_combat = False
        self._dead: set[str] = set()
        self._prev_enemy_hp = 0
        self._purpose: str | None = None  # what the next card selection is for (observation v3)
        self._opener: str | None = None
        self._route: dict | None = None   # route summary of this act's map, by node
        self._route_act, self._route_relics, self._pos = None, None, None
        self._set_state(state)
        p = state.get("player") or {}
        self._prev_total_floor = self.total_floor
        self._prev_act_index = self._act - 1
        self._milestones = 0.0            # milestone reward earned this run, before SHAPING_MILESTONE_SCALE
        self._final_boss_floors = set()   # floors of the last act's boss fights seen
        self._max_hp0, self._prev_hp = max(p.get("max_hp") or 0, 1), 0.0
        self._prev_hp = self._hp_worth()  # what a run (or a boss save) starts with costs nothing
        self._prev_share, self._foe0, self._foe = (p.get("hp") or 0) / self._max_hp0, 1, 1  # _practice_reward
        self._prev_build = self._build_worth()  # what a run (or a boss save) starts with earns nothing
        self._prev_enemy_hp = self._enemy_hp()
        self._prev_enemies, self._prev_in_combat = state.get("enemies") or [], self._in_combat
        self._prev_alive = len(state.get("enemies") or [])
        self._prev_player_hp = p.get("hp") or 0
        self._prev_curses = self._curses()
        self._prev_phase_was_rest = self._phase == RunManager.PHASE_REST_SITE
        self._prev_floor = self.total_floor
        # A reused process is replaced after REUSE_MAX_RUNS runs: its successor starts in the background
        # during the last of them, if the caller says what comes next. Starting it at the reset instead
        # was the longest step of most rollouts (3-5 s with 40 engines), and at a cut every worker waits
        # for the slowest.
        last_run = self.reuse_engine and self._runs_in_process >= self.REUSE_MAX_RUNS and (
            opts.get("next_run_seed") or opts.get("next_load_save"))
        if self.prefetch_reset and (not self.reuse_engine or last_run) and self._spare is None:  # a boss restart leaves the next run's spare waiting
            self._prefetch(opts.get("next_run_seed"), opts.get("next_load_save"), opts.get("next_ascension"))
        return self._encode(), self._build_info()

    # The engine process grows with play and gives nothing back: ~1 MB per run on 12-11, ~10 MB per run on
    # 12-18 (32 engines: 4.9 -> 13.5 GB in four minutes, free RAM at 0.3 GB before the 50th run). A fresh
    # process takes 1.2 s, a reused one 0.04 s per run. The fast engine (patches/sts2-cli-fast.patch) does not grow
    # (12-22: 129 MB after 180 runs, the older one 399 MB after 60), and .NET needs some 50 runs to compile the game's
    # hot code well (CPU per command 1.84 -> 0.59 ms): with it, set STS2_REUSE_RUNS=500.
    REUSE_MAX_RUNS = int(os.environ.get("STS2_REUSE_RUNS", 12))

    def _tell(self, cmd: dict) -> None:
        """A command that sets something up; one that fails is only noted (a dead engine: the run's first step reports it)."""
        try:
            r = self._client.request(cmd)
        except GameEngineError as exc:
            r = {"message": exc}
        if r.get("type") != "ok":
            logger.warning("STS2GameEnv: %s failed: %s", cmd["cmd"], r.get("message"))

    def _reuse(self, cmd: dict) -> dict | None:
        """Start the next run in the engine process the last one used (None: start a fresh process)."""
        if not self._client.alive or self._runs_in_process >= self.REUSE_MAX_RUNS:
            self._client.close()
            self._runs_in_process = 0
            if cmd["cmd"] == "load_save":
                return self._load_save(cmd["path"])
            return None
        try:
            self._runs_in_process += 1
            return self._auto_resolve(self._client.request(cmd))
        except GameEngineError as exc:
            logger.warning("STS2GameEnv: reused engine failed, starting a fresh one: %s", exc)
            self._client.close()
            self._runs_in_process = 0
            return None

    def _load_save(self, path: str) -> dict | None:
        """A fresh engine on the game's save at *path* (state at an act boss's map choice)."""
        try:
            self._client.start()
            return self._auto_resolve(self._client.request({"cmd": "load_save", "path": os.path.abspath(path)}))
        except GameEngineError as exc:
            logger.warning("STS2GameEnv: could not load %s, starting a fresh run: %s", path, exc)
            self._client.close()
            return None

    def _save_at_boss(self, s: dict) -> None:
        """At an act boss's map choice, keep the game's own save: <dir>/<seed>_A<ascension>_a<act>_f<total floor>.save.
        Ascension 10's second final boss has no map choice (the engine walks on from the first boss), and
        runs that reach it lose 19 times in 20 (long14, 12-19): its save is taken at the fight's first
        decision. The engine writes the state in front of the room, which loads as a map choice with that
        boss alone. Named a<act + 1>: a group of its own for the workers' --restart-by-act.
        save_rooms: also one map choice an act with an Elite (as a<act + 4>) or a monster (a<act + 7>) among its nodes; a
        run that starts there goes into it (rollout_worker.fresh). A new policy meets Elites only by its own choice of
        path, stops going when they kill it, and then never learns to beat them (p8_zero, 12-23)."""
        if not self.boss_save_dir:
            return
        if s.get("decision") == "map_select" and any(c.get("type") == "Boss" for c in s.get("choices") or []):
            group, floor = self._act, self.total_floor
        elif (s.get("decision") == "combat_play" and (s.get("context") or {}).get("room_type") == "Boss"
              and self.total_floor > self._boss_floor.setdefault(self._act, self.total_floor)):
            group, floor = self._act + 1, self.total_floor - 1
        elif s.get("decision") == "map_select":  # a third of the choices with an Elite, a twelfth of those with a monster:
            kinds, at = {c.get("type") for c in s.get("choices") or []}, int(self._run_seed) // 4 + self.total_floor  # not
            kind = next((k for k in self.save_rooms if k in kinds and at % SAVE_ROOMS[k][1] == 0), None)  # always an act's first
            if kind is None:
                return
            group, floor = self._act + SAVE_ROOMS[kind][0], self.total_floor
        else:
            return
        if group in self._saved_acts:
            return
        self._saved_acts.add(group)
        # One run in four for the first two bosses (they fall 9 times in 10), one in two for the last ones. With every
        # run's saves the folder's 3,000 were replaced every 2.5 minutes, half of them never played, and the files took
        # 6% of the workers' time and a core of the virus scanner (12-23)
        if int(self._run_seed) % (4 if group in (1, 2, 5, 8) else 2):
            return
        os.makedirs(self.boss_save_dir, exist_ok=True)
        path = os.path.join(self.boss_save_dir, f"{self._run_seed}_A{self.ascension_level}_a{group}_f{floor}.save")
        tmp = f"{path}.{os.getpid()}.tmp"
        r = self._client.request({"cmd": "write_continue_save", "path": os.path.abspath(tmp)})
        if r.get("success"):
            os.replace(tmp, path)  # whole file or none for the workers that read the folder
            if group > 4:
                return
            # the decision's tokens beside it, for train_entity --restart-learn (boss_head scores the save)
            with open(f"{tmp}.obs", "wb") as f:
                pickle.dump(self.entities(), f)
            os.replace(f"{tmp}.obs", path[:-len(".save")] + ".obs")
        else:
            self._stats["boss_save_failed"] += 1

    def _start_cmd(self, seed: str, ascension: int | None = None) -> dict:
        return {"cmd": "start_run", "character": self.character_id,
                "seed": seed, "ascension": self.ascension_level if ascension is None else ascension}

    def _prefetch(self, seed: str | None = None, load: str | None = None, ascension: int | None = None) -> None:
        """Start the next run's engine in the background while this run plays.

        Every run needs a fresh process and start_run costs ~0.7 s, which in a
        lockstep VecEnv stalls all envs. Without ``seed`` the next seed is peeked
        from a copy of np_random, so runs are unchanged. A caller that picks its
        own seeds passes the next one as ``options={"run_seed": s,
        "next_run_seed": s2}``; otherwise every reset misses the prefetch, waits
        for the spare engine, kills it and starts another synchronously.
        """
        seed = seed or str(int(copy.deepcopy(self.np_random).integers(0, INT_MAX_EXCLUSIVE)))
        client, box = GameClient(self._cli_dir, timeout=self._timeout), {}
        asc = self._base_ascension if ascension is None else int(ascension)
        cmd = {"cmd": "load_save", "path": os.path.abspath(load)} if load else self._start_cmd(seed, asc)
        key = "load:" + load if load else f"{seed}@{asc}"  # what reset() asks _take_spare for

        def run() -> None:
            try:
                client.start()
                box["state"] = client.request(cmd)
            except GameEngineError as exc:
                box["error"] = exc

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self._spare = (key, client, thread, box)

    def _take_spare(self, seed: str) -> dict | None:
        spare, self._spare = self._spare, None
        if spare is None:
            return None
        spare_seed, client, thread, box = spare
        thread.join()
        if spare_seed != seed or "state" not in box:
            client.close()
            return None
        self._client.close()
        self._client = client
        try:
            return self._auto_resolve(box["state"])
        except GameEngineError:
            self._client.close()
            return None

    def step(self, action: int):
        if self._episode_ended:
            raise gymnasium.error.ClosedEnvironmentError(
                "STS2GameEnv episode has ended (terminated or truncated); call reset() before stepping again."
            )
        assert self._state is not None, "Must call reset() before step()"
        self._step_count += 1
        self._fallback = None
        was_in_combat = self._in_combat

        cmd = self._legal().get(int(action))
        if cmd is None:
            self._note_fallback(f"action {int(action)} not mapped for {self._state.get('decision')}")
            cmd = fallback_command(self._state)
        played = self._committed_play(cmd) if self.commit else None
        try:
            if self._state.get("decision") == "event_choice" and self._dead and not self._legal():
                # Every option proved a no-op (e.g. Crystal Sphere's divination needs a
                # screen the headless engine lacks): end the run instead of looping.
                raise GameEngineError(f"every option of event {self._state.get('event_name')!r} is a no-op")
            if "toggle" in cmd:
                self._selected.add(cmd["toggle"])
            else:
                self._send(cmd)
        except GameEngineError as exc:
            st = self._state or {}
            where = {k: st.get(k) for k in ("decision", "event_name") if st.get(k)}
            where.update(room=(st.get("context") or {}).get("room_type"), act=self._act, floor=self.total_floor,
                         enemies=[e.get("id") or e.get("name") for e in st.get("enemies") or []][:4])
            args = cmd.get("args") or {}
            if cmd.get("action") == "select_map_node":  # the node it was entering
                where["node"] = next((c.get("type") for c in st.get("choices") or []
                                      if (c.get("col"), c.get("row")) == (args.get("col"), args.get("row"))), None)
            where["seed"] = getattr(self, "_run_seed", None)
            self._engine_error = f"{exc} | after {json.dumps(cmd, ensure_ascii=False)} at {json.dumps(where, ensure_ascii=False)}"
            logger.warning("STS2GameEnv: engine failure, truncating episode: %s", self._engine_error)
            self._client.close()

        s = self._state
        d = s.get("decision")
        combat_won = was_in_combat and not self._in_combat and not (d == "game_over" and not s.get("victory"))
        won = lost = False
        if self._engine_error is None:
            if d == "game_over":
                won = bool(s.get("victory"))
                lost = not won
            elif self._act > self.max_acts:
                won = True
            elif combat_won and (
                self.terminate_after_first_combat or self.practice
                or (self.end_on_act_clear and self.max_acts == 1
                    and (s.get("context") or {}).get("room_type") == "Boss")
            ):
                won = True
            elif d == "combat_play":
                self._stalled = self.stall_turns > 0 and self._no_progress()
                lost = self._stalled or (s.get("round") or 0) > self.max_combat_turns
        terminated = won or lost
        truncated = not terminated and (self._engine_error is not None or self._step_count >= self.max_steps)
        self._timed_out = truncated and self._engine_error is None

        if terminated:
            reward = self.R.REWARD_WIN if won else self.R.REWARD_DEATH
        elif self._timed_out:
            reward = self.R.REWARD_TIMEOUT
        else:
            reward = 0.0
        if self.reward_shaping:
            reward += self._shaping_bonus(terminated, combat_won, lost)
            if won:  # refund the scaled-down milestones in one lump at a clear
                reward += (1.0 - self.R.SHAPING_MILESTONE_SCALE) * self._milestones
        if self.heuristic_shaping:
            reward += self._heuristic_bonus()
        if self.commit:
            reward += self._commit_pay(played, was_in_combat)
        if self.practice:
            reward = self._practice_reward(won, lost, cmd)

        obs = self._encode()
        if terminated or truncated:
            self._episode_ended = True
            self._is_over, self._won = terminated, won
            if not self.reuse_engine or self._engine_error:  # an engine that failed starts over
                self._client.close()
        return obs, float(reward), terminated, truncated, self._build_info()

    def _no_progress(self) -> bool:
        """Are stall_turns whole turns over without a new low of the enemies' HP? With gamma 1 a weak enemy killed now or later
        earns the same, so a young policy only defends in front of it (12-23: one Leaf Slime, 200 turns; AlphaDefect met it too,
        the rule is its idea). A summon, a death or a change of phase starts the count anew."""
        s = self._state
        who = sorted((str(e.get("id") or e.get("name")), enemy_hp(e)[1]) for e in s.get("enemies") or [])
        turn, hp = s.get("round") or 0, self._enemy_hp()
        seen, last, low, n = self._stall
        if who != seen or turn < last or hp < low:
            self._stall = who, turn, hp, 0
        elif turn > last:
            self._stall = who, turn, low, n + 1
        return self._stall[3] > self.stall_turns

    def _committed_play(self, cmd: dict) -> str | None:
        """The committed card (bare name) *cmd* plays, if it plays one."""
        if cmd.get("action") != "play_card":
            return None
        k = (cmd.get("args") or {}).get("card_index")
        c = next((c for i, c in enumerate((self._state or {}).get("hand") or []) if c.get("index", i) == k), {})
        name = str(c.get("id") or "").split(".", 1)[-1]
        return name if name in self.commit else None

    def _commit_pay(self, played: str | None, was_in_combat: bool) -> float:
        """SHAPING_COMMIT_BONUS for each fight and committed card: half of it if the deck holds the card, half if the fight
        saw it *played*. It is paid with the first step behind the fight: it teaches what to take, to keep and to build
        around, not to play the card where another move is better (until 12-28 the play itself was paid; _show_promise).
        The fight that ends the run pays nothing, won or lost: its last step belongs to the fight's own credit."""
        due = 0.0 if was_in_combat else self._commit_due
        self._commit_due -= due
        if self._in_combat and not was_in_combat:  # a new fight: each committed card can pay again
            self._commit_paid.clear()
            self._commit_n["fights"] += 1
        if played and self._engine_error is None and played not in self._commit_paid:
            self._commit_paid.add(played)
            self._commit_n["paid"] += 1
        if was_in_combat and not self._in_combat and self._engine_error is None:
            self._commit_due = self.R.SHAPING_COMMIT_BONUS / 2 * (len(self._held) + len(self._commit_paid & {*self._held})) if self.reward_shaping else 0.0
        return due

    def entities(self, packed: bool = False) -> dict:
        """Token view of the current decision, one candidate per legal action (game/entities.py)."""
        if self._state and "tokens" in self._state:  # never from the text: the engine left out what it gave as numbers
            e = from_engine(self._state)
            return e if packed else unpacked(e)
        return encode_entities(self._state or {}, self._legal(), self._selected, self.ascension_level, self._shown, packed, self._partners)

    def action_masks(self) -> np.ndarray:
        mask = np.zeros(R.TOTAL_ACTIONS, dtype=np.int8)
        if self._state is None or self._episode_ended:
            mask[0] = 1
            return mask
        for k in self._legal():
            if k < len(mask):
                mask[k] = 1
        if not mask.any():
            mask[_DEFAULT_SLOT.get(self._state.get("decision"), 0)] = 1
        return mask

    def close(self) -> None:
        self._take_spare("")
        self._client.close()

    @property
    def total_floor(self) -> int:
        """Floors summed over acts (the JSON reports the floor within the act)."""
        return self._floor_offset + self._act_floor

    # ------------------------------------------------------------ engine I/O

    def _legal(self) -> dict[int, dict]:
        if self._state is None or self._episode_ended:
            return {}
        return legal_actions(self._state, self._selected, self._dead)

    def _note_fallback(self, reason: str) -> None:
        self._fallback = reason
        self._stats["fallback"] += 1
        logger.debug("STS2GameEnv fallback: %s", reason)

    def _send(self, cmd: dict) -> None:
        before = self._state
        if (before or {}).get("decision") != "card_select":
            self._purpose = select_purpose(before or {}, cmd)
            # what opens a selection in combat: the card played (Armaments, True Grit ...) or the potion drunk (Gambler's
            # Brew discards the chosen cards and draws anew, Ashwater exhausts them: the choices look the same)
            of = {"play_card": ((before or {}).get("hand"), "card_index"),
                  "use_potion": (((before or {}).get("player") or {}).get("potions"), "potion_index")}
            things, arg = of.get(cmd.get("action"), (None, None))
            i = (cmd.get("args") or {}).get(arg)
            self._opener = next((c.get("id") for j, c in enumerate(things or []) if c.get("index", j) == i), None)
        if cmd.get("action") == "select_map_node":
            self._pos = ((cmd.get("args") or {}).get("col"), (cmd.get("args") or {}).get("row"))
        resp = self._client.request(cmd)
        if resp.get("type") == "error":
            if resp.get("error_code") == "combat_turn_timeout":
                raise GameEngineError(f"combat_turn_timeout: {resp.get('message')}")
            first = resp.get("message")
            self._note_fallback(f"engine rejected {cmd.get('action')}: {first}")
            resp = self._client.request(fallback_command(before))
            if resp.get("type") == "error":
                raise GameEngineError(f"fallback rejected too: {resp.get('message')} (first: {first})")
        elif (
            cmd.get("action", "").startswith("buy_")
            and resp.get("decision") == "shop"
            and (resp.get("player") or {}).get("gold") == (before.get("player") or {}).get("gold")
        ):
            self._dead.add(_cmd_key(cmd))  # purchase was a no-op (e.g. potion slots full)
        elif (
            cmd.get("action") == "choose_option"
            and before.get("decision") == resp.get("decision") == "event_choice"
            and all(resp.get(k) == before.get(k) for k in ("event_name", "options", "player"))
        ):
            # The engine accepted the option but nothing changed (seen: Punch Off "Nab",
            # Crystal Sphere "Uncover Future"); a greedy policy would repeat it until max_steps.
            self._dead.add(_cmd_key(cmd))
        self._set_state(self._auto_resolve(resp))

    def _auto_resolve(self, resp: dict) -> dict:
        """Step through decisions the agent has no say in (e.g. "unknown")."""
        for _ in range(20):
            if resp.get("type") == "error":
                raise GameEngineError(f"{resp.get('error_code') or 'error'}: {resp.get('message')}")
            d = resp.get("decision")
            if d in AGENT_DECISIONS:
                return resp
            self._stats[f"auto_proceed:{d}"] += 1
            resp = self._client.request(_cmd("proceed"))
        raise GameEngineError(f"engine stayed on decision {resp.get('decision')!r}")

    def _set_state(self, s: dict) -> None:
        ctx = s.get("context") or {}
        act = ctx.get("act") or self._act
        if act != self._act:
            self._floor_offset += self._act_floor
            self._act = act
            self._pos = None
        self._act_floor = ctx.get("floor") or 0
        d = s.get("decision")
        if d == "card_select":
            # Keeps the phase it interrupts; a selection at combat start
            # (previous decision was the map) belongs to the combat.
            if ctx.get("room_type") in _COMBAT_ROOMS and self._phase == RunManager.PHASE_MAP_CHOICE:
                self._phase = RunManager.PHASE_COMBAT
        else:
            self._phase = PHASE_OF_DECISION.get(d, self._phase)
        self._in_combat = self._phase == RunManager.PHASE_COMBAT and d in ("combat_play", "card_select")
        self._selected: set[int] = set()
        if d not in ("shop", "event_choice") or (
            d == "event_choice" and s.get("options") != (self._state or {}).get("options")
        ):  # a new event page reuses option indices
            self._dead = set()
        if d in _CAPACITY:
            key, size = _CAPACITY[d]
            if len(s.get(key) or []) > size:
                self._stats[f"over_capacity:{d}"] += 1
        self._attach_v3(s)
        if self.commit:
            self._show_promise(s)
        self._state = s
        self._save_at_boss(s)

    def _show_promise(self, s: dict) -> None:
        """Which committed cards the network is told of (entities.COMMIT): outside fights those the deck holds and those on
        offer, in a fight none. Until 12-28 it was told of all of them all the time. Measured on the 440M network (8 cards x
        300 runs): in 1,002 runs in which the card never came the bare promise cost 3.2 +-1.4 points of wins, and shown in
        fights it had the card played in 28 instead of 20% of them for 1.8 +-0.9 points.
        And what on offer goes with them (12-29, PARTNERS): a promise fetched the card, but its partners came no more often than
        without one. A first copy counts in full, a second one half; as long as the deck does not hold the promised card, times the chance
        that it still comes."""
        self._shown, self._partners = (), {}
        if not self._in_combat:
            bare = lambda cards: Counter(str(c.get("id") or "").split(".", 1)[-1] for c in cards or [])
            deck, offered = bare((s.get("player") or {}).get("deck")), bare([*(s.get("cards") or []), *(c for b in s.get("bundles") or [] for c in b.get("cards") or []),
                                                                                         *({"id": brings(o)} for o in s.get("options") or [] if brings(o))])
            self._held, self._shown = tuple(c for c in self.commit if c in deck), tuple(c for c in self.commit if c in deck or c in offered)
            if s.get("decision") in ("card_reward", "shop", "bundle_select") or s.get("decision") == "card_select" and offered.keys() - deck.keys() and s.get("select_purpose") not in ("upgrade", "remove", "transform", "enchant"):
                for name in [*offered, *(("R:" + r for r in bare(s.get("relics"))) if s.get("decision") == "shop" else ())]:
                    fit = max(PARTNERS.get(c, {}).get(name, 0.0) * (1.0 if c in deck else 0.6 * max(0.0, 1 - self.total_floor / 48)) for c in self.commit) * {0: 1.0, 1: 0.5}.get(deck[name], 0.0)
                    if fit:
                        self._partners[name] = round(fit, 2)

    def _attach_v3(self, s: dict) -> None:
        """Observation v3 extras on the state: card selection purpose, route summaries (entities.py)."""
        d = s.get("decision")
        if self.practice:  # the network knows a practice fight: what it earns and is worth is another thing there
            s["practice"] = 1.0
        if d == "card_select":
            s["select_purpose"] = PROMPTS.get((s["prompt"] or "").split(".")[0]) if "prompt" in s else self._purpose
            s["select_opener"] = self._opener
        # Two relics change the map of the act they are found in: Golden Compass makes another one (until 12-28 the network then
        # saw the old one's routes for all of act 2), Fur Coat marks rooms.
        relics = [r["id"] for r in (s.get("player") or {}).get("relics") or [] if r.get("id") in ("RELIC.GOLDEN_COMPASS", "RELIC.FUR_COAT")]
        if d == "map_select" and (self._route_act, self._route_relics) != (self._act, relics) and self._client is not None and self._client.alive:
            try:
                m = self._client.request({"cmd": "get_map"})
                if m.get("type") == "map":
                    self._route, self._route_act, self._route_relics = route_summary(m), self._act, relics
            except GameEngineError:  # a missing map only leaves the extras at zero
                self._route = None
        if self._route is None or self._route_act != self._act:
            return
        if d == "map_select":
            s["route_choices"] = {(c.get("col"), c.get("row")): self._route.get((c.get("col"), c.get("row")))
                                  for c in s.get("choices") or []}
        here = self._route.get(("here",) + tuple(self._pos)) if self._pos else None
        s["route_here"] = here or _merge_routes([self._route.get((c.get("col"), c.get("row")))
                                                 for c in s.get("choices") or []] if d == "map_select" else [])

    def _encode(self) -> dict[str, np.ndarray] | None:
        if not self.flat_obs:
            return None
        game_map = None
        if self.include_map_lookahead and self._state.get("decision") == "map_select" and self._client.alive:
            try:
                reply = self._client.request({"cmd": "get_map"})
                game_map = reply if reply.get("type") == "map" else None
            except GameEngineError:
                game_map = None  # the next step reports the dead engine
        return encode_state(
            self._state, self.observation_space, phase=self._phase,
            total_floor=self.total_floor, ascension=self.ascension_level, game_map=game_map,
        )

    def _build_info(self) -> dict[str, Any]:
        s = self._state or {}
        p = s.get("player") or {}
        info: dict[str, Any] = {
            **({"action_mask": self.action_masks()} if self.flat_obs else {}),
            "phase": self._phase,
            "act": self._act - 1,
            "floor": self.total_floor,
            "hp": p.get("hp", 0),
            "max_hp": p.get("max_hp", 0),
            "gold": p.get("gold", 0),
            "deck_size": p.get("deck_size", 0),
            "relics": len(p.get("relics") or []),
            "step": self._step_count,
            "is_over": self._is_over,
            "player_won": self._won,
            "truncated_by_max_steps": self._timed_out,
            "stalled": self._stalled,
            "decision": s.get("decision"),
            "fallback": self._fallback,
            "engine_error": self._engine_error,
            "seed": self._run_seed,
        }
        if self.practice:  # a fight won is not a run won
            info.update(practice=self._won, player_won=False)
        if self._episode_ended:
            info["backend_stats"] = dict(self._stats)
            info["unmapped_names"] = {f"{kind}:{name}": n for (kind, name), n in UNMAPPED.items()}
        if self.commit:  # fights, (fight, card) pairs paid, committed cards the deck holds now
            held = {str(c.get("id") or "").split(".", 1)[-1] for c in p.get("deck") or []}
            info.update(commit=len(self.commit), commit_start=self._commit_start, commit_fights=self._commit_n["fights"],
                        commit_paid=self._commit_n["paid"], commit_held=sum(c in held for c in self.commit))
        return info

    # ---------------------------------------------------------------- reward

    def _enemy_hp(self) -> int:
        s = self._state
        if s.get("decision") == "combat_play":
            return sum(enemy_hp(e)[0] for e in s.get("enemies") or [])
        if self._in_combat or (s.get("decision") == "game_over" and not s.get("victory")):
            return self._prev_enemy_hp  # this JSON carries no enemy list
        return 0

    def _enemy_hp_drop(self) -> int:
        """Enemy HP lost since the last step, signed within a fight: a revive, reattach or
        summon gives back what killing it earned, so re-killing one enemy pays nothing net.
        An enemy that leaves while showing an Escape intent (Thieving Hopper, fleeing
        gremlins) took its HP with it: that is not damage. Entering a fight pays nothing."""
        s, cur = self._state, self._enemy_hp()
        d = s.get("decision")
        if d == "combat_play":
            now = s.get("enemies") or []
        elif not self._in_combat and d != "game_over":
            now = []  # the fight is over
        else:
            now = None  # mid-fight screen without an enemy list, or a lost run: nothing left or gone
        drop = 0
        if self._prev_in_combat:
            drop = self._prev_enemy_hp - cur
            if now is not None:
                left = Counter(e.get("name") for e in self._prev_enemies) - Counter(e.get("name") for e in now)
                for e in self._prev_enemies:
                    if left[e.get("name")] > 0 and any(i.get("type") == "Escape" for i in e.get("intents") or []):
                        left[e.get("name")] -= 1
                        drop -= enemy_hp(e)[0]
        if now is not None:
            self._prev_enemies = now
        self._prev_enemy_hp, self._prev_in_combat = cur, self._in_combat
        return drop

    def _curses(self) -> int:
        return sum(1 for c in (self._state.get("player") or {}).get("deck") or [] if c.get("type") == "Curse")

    def _shaping_bonus(self, terminated: bool, combat_won: bool, lost: bool = False) -> float:
        """STS2RunEnv._compute_shaping_bonus, computed from the JSON."""
        bonus, milestone = 0.0, 0.0
        floor, act_index = self.total_floor, self._act - 1
        if floor > self._prev_total_floor:
            milestone += self.R.SHAPING_FLOOR_BONUS * (floor - self._prev_total_floor)
        if not terminated and act_index > self._prev_act_index:
            milestone += self.R.SHAPING_ACT_CLEAR_BONUS * (act_index - self._prev_act_index)
        ctx = self._state.get("context") or {}
        if self._act >= self.max_acts and self._in_combat and ctx.get("room_type") == "Boss":
            self._final_boss_floors.add(floor)
            if len(self._final_boss_floors) == 2 and floor > self._prev_total_floor:  # into the second boss
                milestone += self.R.SHAPING_FINAL_ACT_BOSS_BONUS
        self._milestones += milestone
        bonus += self.R.SHAPING_MILESTONE_SCALE * milestone
        if combat_won:
            bonus += self.R.SHAPING_COMBAT_WIN_BONUS
        if self.R.SHAPING_HP_DELTA_WEIGHT != 0.0 and (lost or not terminated):  # a won run keeps what it has
            worth = 0.0 if lost else self._hp_worth()  # lost: dead, or a fight past its turn limit
            bonus += worth - self._prev_hp
            self._prev_hp = worth
        if self.R.SHAPING_ENEMY_DAMAGE_WEIGHT != 0.0:
            bonus += self.R.SHAPING_ENEMY_DAMAGE_WEIGHT * self._enemy_hp_drop()
        if self.R.SHAPING_UPGRADE_BONUS or self.R.SHAPING_RELIC_BONUS:
            worth = self._build_worth()
            bonus += worth - self._prev_build
            self._prev_build = worth
        self._prev_total_floor, self._prev_act_index = floor, act_index
        return bonus

    def _practice_reward(self, won: bool, lost: bool, cmd: dict) -> float:
        """A practice fight is worth what it leaves: the change of HP as a share of max HP, paid as it happens; +1 won (+1.5
        against a boss); -1 lost, against a boss with up to 0.5 back for the share of its HP that is gone; -0.05 for a potion
        in front of plain monsters. AlphaDefect's idea and numbers (half of its play from the start, 12-23)."""
        s, p = self._state, (self._state or {}).get("player") or {}
        room = (s.get("context") or {}).get("room_type")
        share = 0.0 if lost else (p.get("hp") or 0) / max(p.get("max_hp") or 1, 1) if "hp" in p else self._prev_share
        reward, self._prev_share = share - self._prev_share, share
        if s.get("decision") == "combat_play":
            self._foe = self._enemy_hp()
            self._foe0 = max(self._foe0, self._foe)
        if won:
            reward += 1.5 if self.start_group <= 4 else 1.0
        elif lost:
            reward += -1.0 + (0.5 * (1 - self._foe / self._foe0) if self.start_group <= 4 else 0.0)
        return reward - 0.05 * (cmd.get("action") == "use_potion" and room == "Monster")

    def _hp_worth(self) -> float:
        """SHAPING_HP_DELTA_WEIGHT x max HP / the max HP at the start x V(HP / max HP) (run_env.py)."""
        p = (self._state or {}).get("player") or {}
        if "hp" not in p:  # a state without the player's summary: no change
            return self._prev_hp
        m = p.get("max_hp") or 0
        x = min(1.0, (p.get("hp") or 0) / max(m, 1))
        return self.R.SHAPING_HP_DELTA_WEIGHT * m / self._max_hp0 * (x + self.R.SHAPING_HP_CONCAVITY * x * (1.0 - x))

    def _build_worth(self) -> float:
        """SHAPING_UPGRADE_BONUS per upgraded card of the deck + SHAPING_RELIC_BONUS per relic (run_env.py). The Fake Merchant's
        relics do not count: six toys at 50 gold each would pay more than a real relic at 200."""
        p = (self._state or {}).get("player") or {}
        if "deck" not in p:  # a state without the player's summary (game over): no change
            return getattr(self, "_prev_build", 0.0)
        return (self.R.SHAPING_UPGRADE_BONUS * sum(bool(c.get("upgraded")) for c in p.get("deck") or [])
                + self.R.SHAPING_RELIC_BONUS * sum("FAKE_" not in str(r.get("id")) for r in p.get("relics") or []))

    def _heuristic_bonus(self) -> float:
        """STS2RunEnv._compute_heuristic_bonus, computed from the JSON."""
        s = self._state
        p = s.get("player") or {}
        bonus = 0.0
        if s.get("decision") == "combat_play":
            alive, hp = len(s.get("enemies") or []), p.get("hp") or 0
            kills, hp_loss = self._prev_alive - alive, self._prev_player_hp - hp
            if kills > 0:
                full = hp_loss < (p.get("max_hp") or 1) * R.HEURISTIC_HP_LOSS_FRAC
                bonus += (self.R.SHAPING_HEURISTIC_KILL_BONUS if full else self.R.SHAPING_HEURISTIC_RISKY_KILL_BONUS) * kills
            self._prev_alive, self._prev_player_hp = alive, hp
        elif not self._in_combat:
            self._prev_alive, self._prev_player_hp = 0, p.get("hp") or 0
        is_rest = self._phase == RunManager.PHASE_REST_SITE
        if self._prev_phase_was_rest and not is_rest and self._prev_floor >= 15:
            bonus += self.R.SHAPING_HEURISTIC_PREBOSS_REST
        self._prev_phase_was_rest = is_rest
        curses = self._curses()
        if curses > self._prev_curses:
            bonus -= self.R.SHAPING_HEURISTIC_CURSE_PICK_PENALTY * (curses - self._prev_curses)
        self._prev_curses = curses
        self._prev_floor = self.total_floor
        return bonus
