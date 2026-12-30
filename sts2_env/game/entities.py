"""Entity view of an sts2-cli decision state, for the token policy (entity_model.py).

One token per thing the player can see: the run (global), hand cards, deck cards
(duplicates merged), enemies, enemy intents, powers, relics, potions and the
offers of the current decision (map nodes, reward / shop / selectable cards,
event and rest options, shop relics and potions).  Every legal action of
:func:`sts2_env.game.env.legal_actions` becomes a candidate that points at its
source token (the card, potion, node or option) and target token (the enemy),
so the policy scores candidates instead of fixed action slots.

Ids are hashed into a fixed table (no vocabulary file to keep in sync); numeric
features sit in a slice per token type, so one linear layer reads them all.
"""

from __future__ import annotations

import marshal
import threading
import zlib
from collections import Counter
from functools import lru_cache

import numpy as np

VOCAB = 4096
TYPES = ["pad", "global", "hand", "deck", "offer", "enemy", "intent", "power", "relic", "potion", "map", "option",
         "move"]
T = {name: i for i, name in enumerate(TYPES)}
KINDS = ["end_turn", "play_card", "use_potion", "select_map_node", "select_card_reward", "skip_card_reward",
         "select_bundle", "toggle", "select_cards", "skip_select", "choose_option", "leave_room",
         "buy_card", "buy_relic", "buy_potion", "remove_card", "other"]
K = {name: i for i, name in enumerate(KINDS)}
# Actions that came after the networks were made, under the kind closest to them (a new kind would be a new row of weights)
SAME_KIND = {"take_potion": "buy_potion", "skip_potion": "skip_card_reward", "card_reward_option": "choose_option"}
# Events whose options name something drawn for this run (12-28: the relics to trade, the card the bridge takes ...): the choice points
# at its token. In all others the option's key says it all.
NAMED = tuple(e + "." for e in ("RELIC_TRADER", "SLIPPERY_BRIDGE", "THE_FUTURE_OF_POTIONS", "RANWID_THE_ELDER", "MUSEUM_OF_TORTURE",
                                "STONE_OF_ALL_TIME", "WELCOME_TO_WONGOS", "THERMAE_NONUPEIPE"))
# numeric slice per token type: (offset, width)
WIDTH = {"global": 18, "hand": 21, "deck": 21, "offer": 21, "enemy": 10, "intent": 4, "power": 3,
         "relic": 2, "potion": 4, "map": 3, "option": 4, "move": 8}
_OFF, NUM_DIM = {}, 0
for _name, _w in WIDTH.items():
    _OFF[_name], NUM_DIM = NUM_DIM, NUM_DIM + _w
# Per-candidate values worked out from the engine's own numbers (damage_by_target, intents, block):
# what the action does this turn. 0 for actions outside combat. See _forecast.
CAND_DIM = 10  # _forecast
# Observation v3, its own numbers per token (read by a zero-initialised layer, so older checkpoints act
# unchanged): what a card selection is for and the route to the boss (global), what an upgrade adds
# (cards), rest-site heal (rest options), and room counts on the routes from each map choice (map nodes).
NUM3 = 24  # 0-11 v3; global slot 12 = style weight (train_entity --style); 13 MOVE_DOUBT; global 14 = a practice fight; 16-20 piles (v4); 21 COMMIT, 22 TOP; global 15, 23 GIVES_UP
NUMS = {"tok_num": NUM_DIM, "tok_num3": NUM3}  # the two wide arrays, 97% zeros (12-22): where size matters (trajectories,
NUMS_ROOM = 8  # shared rows, the way to the GPU) they go as (flat index, value) of the rest: 5 a token, 8 is the room for it
MOVE_DOUBT = 13  # move tokens: 1 - chance of a forecast move (0 = sure); a slot no token used before
# Observation v4 (12-18), all read by layers that start at zero, so older checkpoints act as before:
# - piles: in a fight every deck token says how many of its copies sit in the draw / discard / exhaust
#   pile and in hand (/5), then 1 = "the piles are shown"; cards only the piles hold (status cards, cards
#   made in the fight) get a deck token with count 0. The engine sends the draw pile sorted, not in order.
# - a second id row per token (hid2): crc32 into 4,095 rows gave 78 of 624 cards a row shared with another
#   card (DEFEND_IRONCLAD = SHOCKWAVE); with an independent second hash two keys never share both rows.
# - stats: up to STAT_SLOTS (name, value) pairs per card / relic / potion from what the engine already
#   sends and the encoder ignored: every numeric card variable (cards drawn, Vulnerable applied, energy,
#   HP loss ...), keywords, rarity, enchantment, relic and potion variables. Two hashed rows per name.
PILES = ("draw_pile", "discard_pile", "exhaust_pile")
PILE0 = 16
ID2_VOCAB = 1 << 14
STAT_VOCAB = 4096
STAT_SLOTS = 8
PURPOSES = ["upgrade", "remove", "transform", "enchant", "duplicate", "other"]
# Selections in a fight that give cards up (12-28), a slot of the global token beside "other". Most selections there ask for a card
# to get (Headbutt), and the 440M network gave its best card to Toasty Mittens every turn: 97 runs, 0 won, 40% with the junk
# given first. No token used the two slots before: their weights are 0 in every checkpoint.
GIVES_UP = {"exhaust": 23, "discard": 15}
ROUTE_TYPES = ["RestSite", "Elite", "Shop", "Monster", "Unknown", "Treasure"]
MEMORY = 1 << 11  # tokens (and cards, moves ...) a process remembers (8 MB): a fight shows the same ones step after step (12-23)
REST_HEAL = 0.3  # share of max HP a rest heals (assumed, as in the first game)
EXPLORE_DECISIONS = ("rest_site",)  # decisions train_entity --explore-eps keeps from collapsing
# The privileged critic (train_entity --priv-critic): the first PRIV_MAX cards of the draw pile in draw order,
# from the sts2-cli-priv engine with STS2_PRIVILEGED=1 ("draw_order"), become the p_ token arrays. Only the
# value heads read them (EntityPolicy.priv); the policy never does, and play and evaluation never have them.
PRIV_MAX = 10
PRIV_KEYS = ("tok_type", "tok_id", "tok_id2", "tok_num", "tok_num3", "tok_stat", "tok_stat_val")
# A run's commitment (12-22, env reset option "commit": bare card names): every hand, deck and offered card token of
# a committed card has NUM3 slot COMMIT = 1, and a committed card the deck does not hold yet gets a deck token of its
# own (count 0). No token used that slot before: its weights are 0 in every checkpoint, so a model acts as before
# until it learns them. Since 12-30 a card on offer has it only until the deck holds one: told of it, the 1,140M network took 92% of
# the further copies on offer. Without the mark it takes 34% and wins 0.87 +-0.28 points more (3,900 runs with 13 cards).
COMMIT = 21
# What the player knows of the draw order (12-24): a card put on top of the draw pile in plain sight (Headbutt, Thinking Ahead,
# Rebound, Nostalgia) sets this slot of its deck token: 1 for the next card drawn, 1/2 for the one after it ... The engine
# forgets them at a shuffle (sts2-cli KnownTop.cs). Its weights were 0 in every checkpoint, too.
TOP = 22
# Options a policy trained only where they do not pay drops to a probability of ~0 and then never
# tries again (long12, 12-18: an Elite node 0.01%, Smith 0 of 582, card removal 0.07%). Candidates
# flagged here keep a small probability (train_entity --floor): cand_flag = 1 + index, 0 for the rest.
# "commit" = taking or buying a committed card the deck does not hold yet (train_entity --floor-commit; 12-22: after 10M
# steps of commitment runs the cards the policy never takes anyway, CORRUPTION, DARK_EMBRACE, FEED ..., were still
# taken 0 times: with nothing tried there is nothing to learn from).
# "card" = every option of a card reward (train_entity --keep-card; 12-24: the network taught by the old one had an option
# above 99% on 47% of these screens, STOKE below 0.1% on 92% of its offers; the one learning from scratch on 4%).
# "event" = every option of an event page (train_entity --keep-event; 12-28: Reflections' "Shatter", the whole deck twice and a
# curse, was taken in every run that met it from 40M to 415M, and these runs won 33% against 56%). At most 4 options (env.legal_actions).
KEEP_ALIVE = ["elite", "smith", "remove", "commit", "card", "event"]
KEEP_ALIVE_HP = 0.5  # an Elite node or a Smith is only held open with at least this share of HP
CARD_TYPES = ["Attack", "Skill", "Power", "Status", "Curse"]
TARGETS = ["AnyEnemy", "AllEnemies", "Self", "None"]
DECISIONS = ["combat_play", "map_select", "card_reward", "bundle_select", "card_select", "shop",
             "rest_site", "event_choice"]


@lru_cache(maxsize=None)  # a few thousand ids and names, asked for at every token of every observation
def hid(key: str) -> int:
    """Stable hashed id in 1..VOCAB-1 (0 is padding)."""
    return 1 + zlib.crc32(key.encode("utf-8")) % (VOCAB - 1)


# The game parks a beaten WaterfallGiant at this HP for the turn before it explodes
# (WaterfallGiant.cs, sts2_env/monsters/act4.py ABOUT_TO_BLOW_HP): it has no HP left to take.
SENTINEL_HP = 999_999_999


def enemy_hp(e: dict) -> tuple[int, int]:
    """(hp, max_hp) with the about-to-blow sentinel read as 0. Hits lower hp below the
    sentinel (999,999,965 ...); max_hp stays on it."""
    if max(e.get("hp") or 0, e.get("max_hp") or 0) >= SENTINEL_HP:
        return 0, 0
    return e.get("hp") or 0, e.get("max_hp") or 0


def _n(x, scale: float) -> float:
    return float(x or 0) / scale


def _total(intents: list[dict]) -> float:
    return sum((it.get("total_damage") or (it.get("damage") or 0) * (it.get("hits") or 1)) for it in intents)


def _onehot(value, names) -> list[float]:
    return [float(value == n) for n in names]


@lru_cache(maxsize=None)
def hid2(key: str) -> int:
    """A second, independent hashed id in 1..ID2_VOCAB-1: two keys that share hid() differ here."""
    return 1 + zlib.crc32(("2|" + key).encode("utf-8")) % (ID2_VOCAB - 1)


@lru_cache(maxsize=None)
def stat_rows(name: str) -> tuple[int, int]:
    """The two rows of the stat table a (name, value) pair is read from."""
    return (1 + zlib.crc32(("s|" + name).encode("utf-8")) % (STAT_VOCAB - 1),
            1 + zlib.crc32(("t|" + name).encode("utf-8")) % (STAT_VOCAB - 1))


PARTNER = stat_rows("partner")  # how well what is on offer goes with a promised card (_partner)


@lru_cache(maxsize=1 << 16)
def _symlog(v) -> float:
    return float(np.sign(v) * np.log1p(abs(v)) / 3.0)


def _numbers(d: dict | None, prefix: str) -> list[tuple[str, float]]:
    return [(prefix + str(k).lower(), _symlog(v)) for k, v in (d or {}).items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v]


def _card_stats(c: dict) -> list[tuple[str, float]]:
    """What the engine says about a card beyond _card_feats: keywords, rarity, enchantment and
    affliction (these first: they are few), then every numeric variable (damage, cards, vulnerablepower ...)."""
    out = [("kw:" + str(k), 1.0) for k in c.get("keywords") or []]
    if c.get("rarity"):
        out.append(("rarity:" + str(c["rarity"]), 1.0))
    for field in ("enchantment", "affliction"):
        if c.get(field):
            out.append((f"{field}:{c[field]}", _symlog(c.get(field + "_amount") or 1)))
    if c.get("star_cost"):
        out.append(("star_cost", _symlog(c["star_cost"])))
    return out + _numbers(c.get("stats"), "stat:")


@lru_cache(maxsize=MEMORY)
def _token(kind: str, key: str | None, feats: tuple, v3: tuple = (), stats: tuple = ()) -> tuple:
    """What _Tokens.put() takes: (type, id, second id, (places, values) of the features that are not 0, the same of *v3*, (rows, values)
    of the stats, how many pairs did not fit: audit_actions.py counts them)."""
    assert len(feats) <= WIDTH[kind] and len(v3) <= NUM3, (kind, len(feats), len(v3))
    some = lambda xs, first: ([j for j, x in enumerate(xs, first) if x], [x for x in xs if x])
    rows, values = [], []
    for name, value in stats[:STAT_SLOTS]:
        rows += stat_rows(name)
        values += (value, value)
    return (T[kind], hid(key) if key else 0, hid2(key) if key else 0, some(feats, _OFF[kind]), some(v3, 0), (rows, values),
            max(0, len(stats) - STAT_SLOTS))


def _array(values: list, dtype) -> np.ndarray:
    return np.fromiter(values, dtype, len(values))  # a third faster than np.array for a list


class _Tokens:
    """The tokens as flat lists (position, value); arrays() makes the arrays in one go: four small arrays per token
    were half of an observation's time (12-22)."""

    def __init__(self):
        self.type, self.id, self.id2, self.slot, self.cut = [], [], [], [], 0
        self.num, self.num3, self.stat = ([], []), ([], []), ([], [], [])
        self.blocks, self.done = [], None

    def finish(self) -> "_Tokens":
        self.done = self.arrays(packed=True)
        return self

    def block(self, made: "_Tokens", **other) -> None:
        """All tokens of a finish()ed builder at once; *other*: arrays in place of its own."""
        self.blocks.append((len(self.type), {**made.done, **other}))
        self.type += made.type
        self.id += made.id
        self.id2 += made.id2
        self.slot += made.slot
        self.cut += made.cut

    def add(self, kind: str, key: str | None, feats: list[float], slot: int = 0, v3: list[float] = (),
            stats: list[tuple[str, float]] = ()) -> int:
        return self.put(_token(kind, key, tuple(feats), tuple(v3), tuple(stats)), slot)

    def put(self, token: tuple, slot: int = 0) -> int:
        """One more token (_token); its place."""
        i = len(self.type)
        kind, first, second, (at, val), (at3, val3), (rows, values), more = token
        self.type.append(kind)
        self.id.append(first)
        self.id2.append(second)
        self.slot.append(slot)
        o = i * NUM_DIM
        self.num[0].extend([o + j for j in at])
        self.num[1].extend(val)
        if at3:
            o = i * NUM3
            self.num3[0].extend([o + j for j in at3])
            self.num3[1].extend(val3)
        if rows:
            o = i * 2 * STAT_SLOTS
            self.stat[0].extend(range(o, o + len(rows)))
            self.stat[1].extend(rows)
            self.stat[2].extend(values)
        self.cut += more
        return i

    def arrays(self, prefix: str = "", packed: bool = False) -> dict:
        """*packed*: the wide arrays (NUMS) as (flat index, value) of what is not 0."""
        n = len(self.type)
        out = {"tok_type": _array(self.type, np.int64), "tok_id": _array(self.id, np.int64), "tok_id2": _array(self.id2, np.int32)}
        for (k, width), (at, val) in zip(NUMS.items(), (self.num, self.num3)):
            at, val = _array(at, np.int32), _array(val, np.float32)
            if self.blocks:
                at = np.concatenate([at, *(made[k][0] + i * width for i, made in self.blocks)])
                val = np.concatenate([val, *(made[k][1] for _, made in self.blocks)])
            if not packed:
                out[k] = wide = np.zeros(n * width, np.float32)
                wide[at] = val
                out[k] = wide.reshape(n, width)
            else:
                out[k] = at, val
        at = _array(self.stat[0], np.intp)
        for k, values, dtype in (("tok_stat", self.stat[1], np.int16), ("tok_stat_val", self.stat[2], np.float32)):
            wide = np.zeros(n * 2 * STAT_SLOTS, dtype)
            wide[at] = _array(values, dtype)
            out[k] = wide = wide.reshape(n, 2 * STAT_SLOTS)
            for i, made in self.blocks:
                wide[i:i + len(made[k])] = made[k]
        return {prefix + k: v for k, v in out.items()}


def _upgrade_feats(c: dict) -> list[float]:
    """What upgrading this card adds: [can upgrade, +damage, +block, -cost, +other numbers, keywords changed]."""
    up = c.get("after_upgrade")
    if c.get("upgraded") or not up:
        return []
    old, new = c.get("stats") or {}, up.get("stats") or {}
    delta = {k: (new.get(k) or 0) - (old.get(k) or 0) for k in set(old) | set(new)
             if isinstance(new.get(k, 0), (int, float)) and isinstance(old.get(k, 0), (int, float))}
    dmg = max(delta.get("damage", 0), delta.get("calculationbase", 0), delta.get("extradamage", 0))
    other = sum(abs(v) for k, v in delta.items() if k not in ("damage", "block", "calculationbase", "extradamage", "calculateddamage"))
    cost = (c.get("cost", c.get("card_cost")) or 0) - (up.get("cost") or 0)
    kws = len(up.get("added_keywords") or []) + len(up.get("removed_keywords") or [])
    return [1.0, _n(dmg, 10), _n(delta.get("block", 0), 10), _n(cost, 3), _n(other, 5), _n(kws, 2)]


def _route_feats(r: dict | None) -> list[float]:
    """Min / max rooms of each kind on the routes from a node to the boss (route_summary), + floors left."""
    if not r:
        return []
    out = []
    for t in ROUTE_TYPES:
        lo, hi = r.get(t, (0, 0))
        out += [_n(lo, 5), _n(hi, 5)]
    return out[:11] + [_n(r.get("len", 0), 16)]


def _global_route(r: dict | None) -> list[float]:
    """Rests, elites and shops still possible before the boss, and floors left (6 numbers)."""
    if not r:
        return [0.0] * 6
    (rl, rh), (el, eh), (_, sh) = r.get("RestSite", (0, 0)), r.get("Elite", (0, 0)), r.get("Shop", (0, 0))
    return [_n(rl, 5), _n(rh, 5), _n(el, 5), _n(eh, 5), _n(sh, 5), _n(r.get("len", 0), 16)]


def _card_feats(c: dict, *, price: float = 0.0, selected: bool = False, count: int = 1) -> list[float]:
    stats = c.get("stats") or {}
    dmg = stats.get("damage") or stats.get("calculateddamage") or 0
    by_target = max((t.get("damage") or 0 for t in c.get("damage_by_target") or []), default=0)
    cost = c.get("card_cost", c.get("cost"))
    return [_n(cost, 5), float(bool(c.get("upgraded"))), float(bool(c.get("can_play"))),
            *_onehot(c.get("type"), CARD_TYPES), *_onehot(c.get("target_type"), TARGETS),
            _n(dmg, 30), _n(stats.get("block"), 30), _n(by_target, 30), _n(stats.get("repeat"), 5),
            float(bool(c.get("enchantment"))), _n(price, 300), float(selected), _n(count, 5),
            float(bool(c.get("keywords")) and "Exhaust" in (c.get("keywords") or []))]


def _vars0(x: dict) -> float:
    """The first variable. Not the trial's EntrantNumber: up to 999, thrown by unseeded dice for the greeting alone, as 10 - 99.9 it
    drowned everything else in its options' tokens (until 12-24)."""
    return _n(next((v for k, v in (x.get("vars") or {}).items() if isinstance(v, (int, float)) and k != "EntrantNumber"), 0), 10)


# Cards that hurt their holder at the end of the turn while in hand (sts2_env/cards/status.py):
# blockable damage, or HP loss ("regret": one per card in hand). The engine's own stats win when present.
END_TURN_IN_HAND = {"CARD.BURN": ("damage", 2), "CARD.DECAY": ("damage", 2), "CARD.TOXIC": ("damage", 5),
                    "CARD.INFECTION": ("damage", 3), "CARD.WITHER": ("damage", 3),
                    "CARD.BECKON": ("hploss", 6), "CARD.BAD_LUCK": ("hploss", 13), "CARD.REGRET": ("regret", 0)}


END_TURN_BLOCK = {"RELIC.ORICHALCUM", "RELIC.FAKE_ORICHALCUM", "RELIC.RIPPLE_BASIN", "RELIC.CLOAK_CLASP"}  # _forecast
# How often a relic gives its block when a card is played, from the card's type, how often it is carried out, its cost, the relic's
# counter and whether it has done its work in this fight (12-28: these five made 84% of the wrong forecasts of block).
ON_PLAY_BLOCK = {"RELIC.DAUGHTER_OF_THE_WIND": lambda kind, plays, cost, n, used: plays * (kind == "Attack"),
                 "RELIC.ORNAMENTAL_FAN": lambda kind, plays, cost, n, used: (n + plays) // 3 * (kind == "Attack"),
                 "RELIC.TUNING_FORK": lambda kind, plays, cost, n, used: (n + plays) // 10 * (kind == "Skill"),
                 "RELIC.INTIMIDATING_HELMET": lambda kind, plays, cost, n, used: plays * (cost >= 2),
                 "RELIC.PERMAFROST": lambda kind, plays, cost, n, used: kind == "Power" and not used}
WEAKENS = {"CARD.UPPERCUT", "CARD.SHOCKWAVE"}  # they apply Weak under another name than "weakpower"
LASTING = {"Adaptable", "Infested", "Steam Eruption", "Stock", "Surprise"}  # with these on an enemy its death does not end the fight (the game's ShouldStopCombatFromEnding)


def _strikes(c: dict, args: dict) -> dict:
    """{enemy index: damage card *c* does to it}, every strike counted (the engine's rows); aimed at random enemies: its share."""
    rows = c.get("damage_by_target") or []
    share = len(rows) if c.get("target_type") == "RandomEnemy" else 1
    by = {t.get("target_index"): (t.get("total_damage", t.get("damage")) or 0) / share for t in rows}
    return {args["target_index"]: by.get(args["target_index"], 0)} if "target_index" in args else by


def _plays(c: dict) -> int:
    """How often a card of the hand is carried out when it is played: once, and once more for each Replay (Glam, Soldier's Stew,
    Duplicator, One-Two Punch ...). The engine's total_damage has them in it."""
    return 1 + ((c.get("stats") or {}).get("replays") or 0)


def _block_of(c: dict, strikes: dict, hand: dict, has: dict, relics: list) -> float:
    """Block gained by playing *c*: its own, and what powers and relics add."""
    stats, plays, kind = c.get("stats") or {}, _plays(c), c.get("type")
    exhausted = int("Exhaust" in (c.get("keywords") or []) or kind == "Skill" and "Corruption" in has)
    block = (stats.get("block") or stats.get("calculatedblock") or 0) * plays
    if c.get("id") == "CARD.FISTICUFFS":
        block = max(0, sum(strikes.values()) + plays * has.get("Dexterity", 0)) * (0.75 if has.get("Frail", 0) > 0 else 1)
    elif c.get("id") == "CARD.SECOND_WIND":  # for each card it exhausts (12-24: announced as for one); a second time finds none
        others = sum(h is not c and h.get("type") != "Attack" for h in hand.values())
        block, exhausted = (stats.get("block") or 0) * others, exhausted + others
    elif c.get("id") == "CARD.EVIL_EYE" and stats.get("golden"):  # its gold rim: a card was exhausted this turn (12-28)
        block *= 2
    for times, worth, n, used in relics:
        block += worth * times(kind, plays, c.get("cost") or 0, n, used)
    return block + (plays * has.get("Rage", 0) if kind == "Attack" else 0) + exhausted * has.get("Feel No Pain", 0)


def _attack(e: dict, weak: bool, strength: float) -> float:
    """Damage of enemy *e*'s intents once a card has made it Weak (a quarter less) or changed its Strength."""
    if not weak and not strength:
        return _total(e.get("intents") or [])
    weak = weak and not any(w.get("name") == "Weak" for w in e.get("powers") or [])
    return sum(int(max(0, i["damage"] + strength) * (0.75 if weak else 1)) * (i.get("hits") or 1)
               for i in e.get("intents") or [] if i.get("damage"))


def _forecast(state: dict, cards: dict, enemies: dict):
    """f(name, args) -> the CAND_DIM numbers of an action of this fight: [target HP lost /30, kills, share of the targets' HP
    removed, block that stops this turn's incoming damage /30, block beyond it /30, HP lost if the turn ends now /30, that loss
    is lethal, energy left /5; HP lost if the turn ends right after this action /30, that loss is lethal]. Engine numbers: the
    card's damage per target (Strength, Vulnerable, strikes ... applied) and the intents' damage. The forecast after the
    action leaves out the enemies it kills and counts its block, its HP cost, the Weak or Strength it puts on its
    target, cards that hurt in hand at the end of the turn, and what happens between the player's last card and the enemies'
    attacks, from powers and relics: Plating, Orichalcum (only without block), Cloak Clasp, Ripple Basin (active until an attack is
    played); Constrict, Disintegration, Magic Bomb; Demise, Regen; what Crimson Mantle and
    Inferno take at the start of the next turn, Wuppy, who takes every attack before the block does, and Beating Remnant, the most
    that can be lost in a turn (12-28: right for 88% of 3,451 turns before). 12-23: without them the forecast was off by 3 HP or more in
    16% of 2,289 turns, always too high, nearly all of it Plating. A card that wins the fight costs only what it takes itself: no turn
    ends any more. Not counted: thorns, poison."""
    p = state.get("player") or {}
    energy, hp, had = state.get("energy") or 0, p.get("hp") or 0, p.get("block") or 0
    has = {w.get("name"): w.get("amount") or 0 for w in state.get("player_powers") or []}
    plating, drained = has.get("Plating", 0), has.get("Demise", 0) - has.get("Regen", 0)
    costs = sum(w.get("costs") or 0 for w in state.get("player_powers") or [])
    held = {r.get("id"): r for r in p.get("relics") or []}
    pet, cap = (held.get("RELIC.WUPPY", {}).get("vars") or {}).get("CurrentHp") or 0, held.get("RELIC.BEATING_REMNANT", {}).get("counter", float("inf"))
    burning = sum(has.get(k, 0) for k in ("Constrict", "Disintegration", "Magic Bomb"))
    relics = [(r["id"], (r.get("vars") or {}).get("Block") or 0, r.get("status") == "Active") for r in p.get("relics") or [] if r.get("id") in END_TURN_BLOCK]
    on_play = [(ON_PLAY_BLOCK[r["id"]], (r.get("vars") or {}).get("Block") or 0, r.get("counter") or 0, bool(r.get("used"))) for r in p.get("relics") or [] if r.get("id") in ON_PLAY_BLOCK]
    hurts = [h for h in cards.values() if h.get("id") in END_TURN_IN_HAND]
    health = {i: enemy_hp(e)[0] for i, e in enemies.items()}
    planned = {i: _total(e.get("intents") or []) for i, e in enemies.items()}
    powers = {i: {w.get("name") for w in e.get("powers") or []} for i, e in enemies.items()}
    chiefs = {i for i, names in powers.items() if "Minion" not in names}  # the fight is over with the last of them, but for LASTING
    lasts = any(LASTING & names for names in powers.values()) or any(w.get("name") in LASTING for e in state.get("fallen") or [] for w in e.get("powers") or [])

    def ends(played, block: float, more_plating: float, attacked: bool, hits: float) -> tuple[float, float]:
        """(damage left after the block, HP lost on top of it) when the turn ends with the hand but for *played*."""
        in_hand = len(cards) - (played is not None)
        gain, more, drain = plating, burning, drained
        for name, worth, active in relics:
            if name == "RELIC.CLOAK_CLASP":
                gain += worth * in_hand
            elif active and not attacked if name == "RELIC.RIPPLE_BASIN" else block <= 0:
                gain += worth
        for h in hurts:
            kind, base = END_TURN_IN_HAND[h["id"]]
            if h is played:
                continue
            if kind == "damage":
                more += (h.get("stats") or {}).get("damage") or base
            elif kind == "hploss":
                drain += (h.get("stats") or {}).get("hploss") or base
            else:
                drain += in_hand
        return max(0.0, hits - pet) + more - block - gain - more_plating, drain

    def in_all(left: float, drain: float, paid: float) -> float:
        return min(cap, max(0.0, max(0.0, left) + drain) + paid) + costs

    left, drain = ends(None, had, 0, False, sum(planned.values()))
    now, need = in_all(left, drain, 0), max(0.0, left)

    def f(name: str, args: dict) -> list[float]:
        if name == "end_turn":
            return [0, 0, 0, 0, 0, now / 30, float(now >= hp > 0), energy / 5, now / 30, float(now >= hp > 0)]
        if name != "play_card":
            return [0.0] * CAND_DIM
        played = cards.get(args.get("card_index")) or None
        c = played or {}
        stats, by = c.get("stats") or {}, _strikes(c, args)
        loss = hp_sum = 0.0
        killed = set()
        for i, dmg in by.items():
            if i in enemies:
                there = health[i]
                lost = min(there, max(0.0, dmg - (enemies[i].get("block") or 0)))
                loss, hp_sum = loss + lost, hp_sum + there
                if there > 0 and lost >= there:
                    killed.add(i)
        weak = bool(stats.get("weakpower")) or c.get("id") in WEAKENS
        plays = _plays(c)
        strength = plays * ((stats.get("enemystrength") or 0) - (stats.get("strengthloss") or 0))
        aimed = ({args["target_index"]} if "target_index" in args else enemies) if weak or strength else ()
        block = _block_of(c, by, cards, has, on_play)
        hits = sum(_attack(e, weak, strength) if i in aimed else planned[i] for i, e in enemies.items() if i not in killed)
        left, drain = ends(played, had + block, plays * (stats.get("platingpower") or 0), c.get("type") == "Attack", hits)
        paid = plays * (stats.get("hploss") or 0)
        then = min(cap, paid) if chiefs <= killed and not lasts else in_all(left, drain, paid)
        cost = c.get("card_cost", c.get("cost")) or 0
        cost = cost if isinstance(cost, (int, float)) and cost >= 0 else 0
        return [loss / 30, len(killed), loss / max(hp_sum, 1), min(block, need) / 30, max(0.0, block - need) / 30,
                0, 0, max(0, energy - cost) / 5, then / 30, float(then >= hp > 0)]

    return f


def _pin(v3, on: bool) -> list[float]:
    """*v3* with the commitment flag (slot COMMIT) set when *on*."""
    return (list(v3) + [0.0] * COMMIT)[:COMMIT] + [1.0] if on else v3


def _partner(fit: float) -> tuple:
    """How well an offered card or relic goes with the promised cards (env._show_promise): the first pair, so that it is never cut."""
    return (("partner", fit),) if fit else ()  # (its rows: PARTNER)


def _same(c: dict) -> tuple:
    """Copies of one card share this."""
    return c.get("id"), bool(c.get("upgraded")), c.get("enchantment")


# Below, *data* is marshal.dumps(what the engine sent, 2), a key that costs a tenth of the token (later versions also write which strings are shared).
@lru_cache(maxsize=MEMORY)
def _card(kind: str, data: bytes, pinned: bool, price: float = 0.0, selected: bool = False, partner: float = 0.0) -> tuple:
    c = marshal.loads(data)
    return _token(kind, c.get("id"), tuple(_card_feats(c, price=price, selected=selected)), tuple(_pin(_upgrade_feats(c), pinned)),
                  (*_partner(partner), *_card_stats(c)))


@lru_cache(maxsize=MEMORY)
def _deck_card(data: bytes, n: int, pinned: bool) -> tuple:
    """*n* copies of a card of the deck."""
    c = marshal.loads(data)
    enchantment = c.get("enchantment")
    return _token("deck", c.get("id") + (f"|{enchantment}" if enchantment else ""), tuple(_card_feats(c, count=n)),
                  tuple(_pin(_upgrade_feats(c), pinned)), tuple(_card_stats(c)))


@lru_cache(maxsize=MEMORY)
def _relic(data: bytes) -> tuple:
    """What a relic's icon shows (12-23) goes first: its counter (Pen Nib, Kunai ...), active or disabled, used up."""
    r = marshal.loads(data)
    shows = {"counter": r.get("counter"), r.get("status"): 1 if r.get("status") else 0, "used": int(bool(r.get("used")))}
    return _token("relic", r.get("id") or f"relic:{r.get('name')}", (_vars0(r), float(bool(r.get("vars")))),
                  stats=tuple(_numbers(shows, "relic:") + _numbers(r.get("vars"), "var:")))


@lru_cache(maxsize=MEMORY)
def _power(name: str, amount, shown, foe: float, costs: int = 0) -> tuple:
    """*shown*: the number on the icon where it is not the amount (Slow, Hardened Shell ...); + 1, for 0 says something. *costs*: the
    HP it takes at the start of each turn (Crimson Mantle, Inferno)."""
    return _token("power", f"power:{name}", (_n(amount, 10), foe, float((amount or 0) < 0)),
                  stats=(() if shown is None else (("power:shown", _symlog(shown + 1)),)) + ((("power:costs", _symlog(costs)),) if costs else ()))


@lru_cache(maxsize=MEMORY)
def _move(enemy: str, data: bytes) -> tuple:
    mv = marshal.loads(data)
    its = mv.get("intents") or []
    hit = [it for it in its if it.get("damage")]
    return _token("move", f"move:{enemy}:{mv.get('id')}", (
        _n(mv.get("step"), 3), float(bool(mv.get("random"))), float(bool(mv.get("cond"))), _n(_total(its), 50),
        _n(max((it["damage"] for it in hit), default=0), 30), _n(max((it.get("hits") or 1 for it in hit), default=0), 5),
        float(bool(hit)), _n(len(its), 3)), v3=(0.0,) * MOVE_DOUBT + (1.0 - float(mv.get("prob", 1.0)),))


_kept = threading.local()  # one memory a thread: a worker process may play several engines (rollout_worker.workers)


def _keep(name: str, source, make):
    """make(source), remembered until *source* is another: a fight sends the same deck, relics and piles step after
    step (client._fill hands on the very same lists), and their tokens were half of the encoder's time (12-23)."""
    kept = _kept.__dict__
    last = kept.get(name)
    if last is None or last[0] != source:
        last = kept[name] = source, make(source)
    return last[1]


# Two of the 82 cards a run can promise are of the Ancient rarity (game v0.115): no reward, shop or event has them among its cards. Only these relics of the ancients bring them.
BRINGS = {"DUSTY_TOME": "CORRUPTION", "ARCHAIC_TOOTH": "BREAK"}


def brings(o: dict) -> str | None:
    """The card of the Ancient rarity that comes with an event's option *o*."""
    return BRINGS.get(str(o.get("text_key") or "").rsplit(".", 1)[-1])


def _is_pinned(c: dict, commit: tuple[str, ...]) -> bool:
    return bool(commit) and str(c.get("id") or "").split(".", 1)[-1] in commit


def _deck_tokens(source: tuple) -> tuple[Counter, _Tokens, np.ndarray]:
    """(copies of each card by _same(), their finished tokens in the same order, the tokens' tok_num3 at full width) of (commit, deck)."""
    commit, deck = source
    count, first, tk = Counter(map(_same, deck)), {}, _Tokens()
    for c in deck:
        first.setdefault(_same(c), c)
    for key, c in first.items():
        tk.put(_deck_card(marshal.dumps(c, 2), count[key], _is_pinned(c, commit)))
    at, val = tk.finish().done["tok_num3"]
    wide = np.zeros(len(first) * NUM3, np.float32)
    wide[at] = val
    return count, tk, wide.reshape(-1, NUM3)


def _pile_counts(source: tuple) -> tuple[Counter, np.ndarray, dict]:
    """(copies of each card, the same / 5 for each token of the deck, the first of each card the deck does not hold) of (deck's Counter, pile)."""
    deck, cards = source
    keys = [_same(c) for c in cards]
    count, strange = Counter(keys), {}
    for key, c in zip(keys, cards):
        if key not in deck:
            strange.setdefault(key, c)
    return count, np.array([count.get(key, 0) / 5 for key in deck]), strange


def _relic_tokens(relics: list[dict]) -> _Tokens:
    tk = _Tokens()
    for r in relics:
        tk.put(_relic(marshal.dumps(r, 2)))
    return tk.finish()


def from_engine(state: dict) -> dict:
    """encode_entities(packed=True) of a fight, made by the engine (sts2-cli Tokens.cs, turned on by env.reset with STS2_TOKENS=1) from
    the same answer in a fraction of the time: the one numpy view of its numbers, cut into the arrays (small types; they are read only
    by value). Here only what the engine does not know: the route to the boss, the style, the practice flag."""
    n, a, b, m, cut = np.frombuffer(state["tokens"], np.int32, 5).tolist()
    w = 2 * STAT_SLOTS
    whole = np.frombuffer(state["tokens"], np.int32, 5 + 2 * (a + b) + w * n + CAND_DIM * m)
    real, small = whole.view(np.float32), np.frombuffer(state["tokens"], np.int16, offset=whole.nbytes)
    i, j, k, c = 5 + 2 * a, 5 + 2 * (a + b), 5 + 2 * (a + b) + w * n, (4 + w) * n
    known = real[i + b:j]  # its first nine: slots 6-14 of the global token
    known[:6] = _global_route(state.get("route_here"))
    known[6], known[8] = state.get("style") or 0.0, float(bool(state.get("practice")))
    out = {
        "tok_type": small[:n], "tok_id": small[n:2 * n], "tok_id2": small[2 * n:3 * n], "tok_slot": small[3 * n:4 * n],
        "tok_num": (whole[5:5 + a], real[5 + a:i]), "tok_num3": (whole[i:i + b], known),
        "tok_stat": small[4 * n:c].reshape(n, w), "tok_stat_val": real[j:k].reshape(n, w), "stat_cut": cut, "explore": 0.0,
        "cand_kind": small[c:c + m], "cand_src": small[c + m:c + 2 * m], "cand_tgt": small[c + 2 * m:c + 3 * m],
        "cand_action": small[c + 3 * m:], "cand_num": real[k:].reshape(m, CAND_DIM), "cand_flag": np.zeros(m, np.int16),
    }
    return _with_draw_order(state, out)


def unpacked(e: dict) -> dict:
    """A packed observation with the wide arrays (NUMS) written out."""
    out = dict(e)
    for k, width in NUMS.items():
        out[k] = np.zeros(len(e["tok_type"]) * width, np.float32)
        out[k][e[k][0]] = e[k][1]
        out[k] = out[k].reshape(-1, width)
    return out


def _with_draw_order(state: dict, out: dict) -> dict:
    if state.get("draw_order"):  # PRIV_MAX: for the critic only
        pt = _Tokens()
        for c in state["draw_order"][:PRIV_MAX]:
            pt.add("hand", c.get("id"), _card_feats(c), v3=_upgrade_feats(c), stats=_card_stats(c))
        out.update(pt.arrays("p_"))
    return out


def encode_entities(state: dict, legal: dict[int, dict], selected=frozenset(), ascension: int = 0,
                    commit: tuple[str, ...] = (), packed: bool = False, partners: dict[str, float] = {}) -> dict:
    """Token arrays plus candidates (one per *legal* action, in sorted action order).

    *legal* is what :func:`legal_actions` returned for this state and *selected*; *commit* the run's
    committed cards (bare names such as "RUPTURE"). *packed*: the two wide arrays as rollout_worker.pack() leaves them.
    *partners*: how well an offered card ("INFERNO") or relic ("R:VAJRA") goes with the committed cards (env.PARTNERS), up to 1.
    """
    tk = _Tokens()
    pinned = lambda c: _is_pinned(c, commit)
    fits = lambda c, kind="": partners.get(kind + str(c.get("id") or "").split(".", 1)[-1], 0.0) if partners else 0.0
    d = state.get("decision") or ""
    p = state.get("player") or {}
    ctx = state.get("context") or {}
    potions = p.get("potions") or []
    purpose = state.get("select_purpose") or "other" if d == "card_select" else ""
    v3 = _onehot(purpose and (purpose if purpose in PURPOSES else "other"), PURPOSES) + _global_route(state.get("route_here")) \
        + [float(state.get("style") or 0.0)] + ([0.0, 1.0] if state.get("practice") else [])
    if purpose in GIVES_UP:
        v3 += [0.0] * (GIVES_UP[purpose] - len(v3)) + [1.0]
    tk.add("global", f"decision:{d}|char:{p.get('name')}", [
        _n(p.get("hp"), 100), _n(p.get("max_hp"), 100), _n(p.get("hp"), max(p.get("max_hp") or 1, 1)),
        _n(p.get("block"), 50), _n(state.get("energy"), 5), _n(state.get("max_energy"), 5),
        _n(p.get("gold"), 500), _n(ctx.get("floor"), 20), _n(ctx.get("act"), 3), _n(state.get("round"), 20),
        _n(state.get("draw_pile_count"), 40), _n(state.get("discard_pile_count"), 40),
        _n(p.get("deck_size"), 50), _n(len(potions), 5), _n(ascension, 10), _n(state.get("stars"), 10),
        _n(len(selected), 5), float(d == "combat_play")], v3=v3,
        stats=[("shop:removal", state["card_removal_cost"] / 100)] if state.get("card_removal_cost") else ())  # its price rises with each one
    boss = (ctx.get("boss") or {}).get("id")
    if boss:
        tk.add("option", f"boss:{boss}", [0, 0, 0, 1])
    boss2 = (ctx.get("second_boss") or {}).get("id")  # Ascension 10: the last act's second boss
    if boss2:
        tk.add("option", f"boss:{boss2}", [0, 0, 1, 1])
    if d == "card_select" and state.get("select_opener"):  # the played card or potion that asks (its own id)
        tk.add("option", state["select_opener"], [0, 0, 1, 0])

    hand = {}
    for i, c in enumerate(state.get("hand") or []):
        best = max([t.get("damage") or 0 for t in c.get("damage_by_target") or ()], default=0)  # all that _card_feats reads of these
        hand[c.get("index", i)] = tk.put(_card("hand", marshal.dumps({**c, "index": 0, "damage_by_target": [{"damage": best}]}, 2), pinned(c)))
    deck, made, wide = _keep("deck", (commit, p.get("deck") or []), _deck_tokens)
    others = {}  # cards that only the piles hold
    if PILES[0] in state:
        # In a fight: where each card's copies are (v4). A card only the piles hold gets a token with count 0.
        piles = [_keep(k, (deck, state.get(k) or []), _pile_counts) for k in PILES]
        in_hand = Counter(map(_same, state.get("hand") or []))
        top = {}
        for k, c in enumerate(state.get("known_top") or ()):
            top.setdefault(_same(c), 1 / (k + 1))
        wide = wide.copy()
        for j, column in enumerate((*(x for _, x, _ in piles), [in_hand.get(key, 0) / 5 for key in deck], 1.0)):
            wide[:, PILE0 + j] = column
        if top:
            wide[:, TOP] = [top.get(key, 0) for key in deck]
        wide = wide.ravel()
        at = np.flatnonzero(wide)
        tk.block(made, tok_num3=(at.astype(np.int32), wide[at]))
        for _, _, strange in piles:
            for key, c in strange.items():
                if key not in others:
                    others[key] = c
                    o = tk.put(_deck_card(marshal.dumps(c, 2), 0, pinned(c))) * NUM3 + PILE0
                    for j, x in enumerate((*(count.get(key, 0) / 5 for count, _, _ in piles), in_hand.get(key, 0) / 5, 1.0, 0, top.get(key, 0))):
                        if x:
                            tk.num3[0].append(o + j)
                            tk.num3[1].append(x)
    else:
        deck_at = len(tk.type)
        tk.block(made)
    held = {str(k[0] or "").split(".", 1)[-1] for k in (*deck, *others)} if commit else ()
    asked = pinned if d == "card_select" else lambda c: pinned(c) and str(c.get("id") or "").split(".", 1)[-1] not in held  # one copy keeps the promise
    for name in commit:  # a committed card not in the deck yet: what to look for (its id; the rest is unknown here)
        if name not in held:
            tk.add("deck", "CARD." + name, _card_feats({}, count=0), v3=_pin([], True))

    enemy = {}
    for j, e in enumerate(state.get("enemies") or []):
        slot = j + 1
        intents = e.get("intents") or []
        total = _total(intents)
        hp, max_hp = enemy_hp(e)
        enemy[e.get("index", j)] = tk.add("enemy", f"monster:{e.get('name')}", [
            _n(hp, 100), _n(max_hp, 100), _n(hp, max(max_hp, 1)),
            _n(e.get("block"), 50), float(bool(e.get("intends_attack"))), _n(total, 50), _n(len(intents), 3),
            _n(j, 5), float((e.get("hp") or 0) > 0), 0.0], slot)
        for it in intents:
            tk.add("intent", f"intent:{it.get('type')}", [_n(it.get("damage"), 30), _n(it.get("hits"), 5),
                                                         _n(total, 50), 1.0], slot)
        for pw in e.get("powers") or []:
            tk.put(_power(pw.get("name"), pw.get("amount"), pw.get("shown"), 1.0), slot)
        # this turn's move (step 0) and the engine's forecast (next_moves): the fixed follow-ups, then at
        # the first roll every move it can land on with its chance. The roll itself is never shown
        # (sts2-cli PlanMoves); MOVE_DOUBT holds 1 - chance, so a sure move reads as before.
        plan = [{"step": 0, "id": e.get("move_id"), "intents": intents}] if e.get("move_id") else []
        for mv in plan + (e.get("next_moves") or []):
            tk.put(_move(e.get("name"), marshal.dumps(mv, 2)), slot)
    # Dead enemies the engine keeps on the field come back (Decimillipede REATTACH_MOVE, Test
    # Subject RESPAWN_MOVE, illusions REVIVE_MOVE; plain deaths leave the list). Last feature = 1,
    # not targetable, so they get no candidate.
    for j, e in enumerate(state.get("fallen") or [], start=len(state.get("enemies") or [])):
        slot = j + 1
        tk.add("enemy", f"monster:{e.get('name')}", [0.0, _n(e.get("max_hp"), 100), 0.0, 0.0, 0.0, 0.0, 0.0,
                                                      _n(j, 5), 0.0, 1.0], slot)
        for pw in e.get("powers") or []:
            tk.put(_power(pw.get("name"), pw.get("amount"), pw.get("shown"), 1.0), slot)
        if e.get("move_id"):
            tk.add("move", f"move:{e.get('name')}:{e.get('move_id')}", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], slot)
    for pw in state.get("player_powers") or []:
        tk.put(_power(pw.get("name"), pw.get("amount"), pw.get("shown"), 0.0, pw.get("costs") or 0))
    relics_at = len(tk.type)
    tk.block(_keep("relics", p.get("relics") or [], _relic_tokens))
    potion = {}
    for k, pot in enumerate(potions):
        potion[pot.get("index", k)] = tk.add("potion", pot.get("id") or f"potion:{pot.get('name')}",
                                             _onehot(pot.get("target_type"), ["AnyEnemy", "AllEnemies", "AnyPlayer", "None"]),
                                             stats=_numbers(pot.get("vars"), "var:"))

    offer: dict[tuple, int] = {}
    if d == "map_select":
        for k, ch in enumerate(state.get("choices") or []):
            r = (state.get("route_choices") or {}).get((ch.get("col"), ch.get("row"))) or {}
            fewest, most = r.get("Marked", (0, 0))
            offer[("map", ch.get("col"), ch.get("row"))] = tk.add(
                "map", f"node:{ch.get('type')}", [_n(ch.get("col"), 7), _n(ch.get("row"), 16), _n(k, 5)],
                v3=_route_feats(r), stats=_numbers({"here": r.get("here"), "most": most, "fewest": fewest}, "mark:"))
    elif d in ("card_reward", "card_select"):
        for k, c in enumerate(state.get("cards") or []):
            offer[("card", c.get("index", k))] = tk.put(_card("offer", marshal.dumps(c, 2), asked(c), selected=c.get("index", k) in selected, partner=fits(c)))
        for o in state.get("other_options") or []:
            offer[("option", o)] = tk.add("option", f"card_reward:{o}", [0, 0, 0, 0])
    elif d == "potion_reward":
        pot = state.get("potion") or {}
        offer[("potion",)] = tk.add("potion", pot.get("id") or f"potion:{pot.get('name')}", [0, 0, 0, 0], stats=_numbers(pot.get("vars"), "var:"))
    elif d == "bundle_select":
        for k, b in enumerate(state.get("bundles") or []):  # its cards share its slot; the choice points at the last one, the uncommon card
            offer[("bundle", b.get("index", k))] = tk.add("option", "bundle", [0, _n(k, 5), 0, 0], k + 1)
            for c in b.get("cards") or []:
                offer[("bundle's card", b.get("index", k))] = tk.put(_card("offer", marshal.dumps(c, 2), asked(c), partner=fits(c)), k + 1)
    elif d == "shop":
        for c in state.get("cards") or []:
            offer[("buy_card", c.get("index"))] = tk.put(_card("offer", marshal.dumps(c, 2), asked(c), price=c.get("cost") or 0, partner=fits(c)))
        for r in state.get("relics") or []:
            offer[("buy_relic", r.get("index"))] = tk.add("relic", r.get("id") or f"relic:{r.get('name')}",
                                                          [_n(r.get("cost"), 300), 1.0], stats=[*_partner(fits(r, "R:")), *_numbers(r.get("vars"), "var:")])
        for pot in state.get("potions") or []:
            offer[("buy_potion", pot.get("index"))] = tk.add("potion", pot.get("id") or f"potion:{pot.get('name')}",
                                                             [0, 0, 0, _n(pot.get("cost"), 300)], stats=_numbers(pot.get("vars"), "var:"))
    elif d in ("event_choice", "rest_site"):
        for o in state.get("options") or []:
            key = o.get("text_key") or o.get("option_id") or o.get("title")
            heal = []
            if d == "rest_site" and o.get("option_id") == "HEAL":
                mx, hp = p.get("max_hp") or 1, p.get("hp") or 0
                amount = int(mx * REST_HEAL)
                heal = [amount / mx, (mx - hp) / mx, max(0, amount - (mx - hp)) / mx]
            offer[("option", o.get("index"))] = tk.add("option", f"{d}:{key}", [
                float(bool(o.get("is_locked"))), _vars0(o), _n(o.get("index"), 5), float(d == "rest_site")], v3=_pin(heal, brings(o) in commit and brings(o) not in held),
                stats=[("gives:" + o["gives"], 1.0)] if o.get("gives") else ())
            if o.get("names") and str(key).startswith(NAMED):
                place = {same: deck_at + j for j, same in enumerate(deck)}
                own = {**{i: place[_same(c)] for i, c in enumerate(p.get("deck") or [])},  # a card is named by its place in the deck
                       **{r.get("id"): relics_at + j for j, r in enumerate(p.get("relics") or [])},
                       **{pot.get("id"): potion[pot.get("index", k)] for k, pot in enumerate(potions)}}
                names = o["names"][:1]
                if key.startswith("RELIC_TRADER."):  # the relic it takes (its tips follow), then the one it gives
                    names += [n for n in o["names"][1:] if str(n).startswith("RELIC.") and n not in own][:1]
                offer[("names", o.get("index"))] = [own[n] if n in own else tk.add("relic", n, [0.0, 1.0])  # not held: offered, as in a shop
                                                    for n in names if n in own or str(n).startswith("RELIC.")]

    elif d == "crystal_sphere":
        # One token per (hidden cell, tool): the cells it uncovers and what shows next to them,
        # the grid as the player sees it (sts2-cli crystal_sphere decision).
        grid = state.get("grid") or []
        def at(x, y):
            return grid[y][x] if 0 <= y < len(grid) and 0 <= x < len(grid[y]) else ""
        for y, row in enumerate(grid):
            for x, cell in enumerate(row):
                if cell != "#":
                    continue
                for tool in ("big", "small"):
                    area = [(x + i, y + j) for i in (-1, 0, 1) for j in (-1, 0, 1)] if tool == "big" else [(x, y)]
                    near = {(a + i, b + j) for a, b in area for i in (-1, 0, 1) for j in (-1, 0, 1)}
                    seen = [at(a, b) for a, b in near]
                    offer[("crystal", x, y, tool)] = tk.add("option", f"crystal_sphere:{tool}", [
                        float(tool == "small"), sum(at(a, b) == "#" for a, b in area) / 9,
                        min(sum(c != "" and c in "RPCG" for c in seen) / 9, 1.0), min(seen.count("X") / 9, 1.0)])

    kind, src, tgt, action, cnum, flag = [], [], [], [], [], []
    cards = {c.get("index", i): c for i, c in enumerate(state.get("hand") or [])}
    enemies = {e.get("index", j): e for j, e in enumerate(state.get("enemies") or [])}
    healthy = (p.get("hp") or 0) >= KEEP_ALIVE_HP * (p.get("max_hp") or 1)
    node_type = {(c.get("col"), c.get("row")): c.get("type") for c in state.get("choices") or []} if d == "map_select" else {}
    rest_id = {o.get("index"): o.get("option_id") for o in state.get("options") or []} if d == "rest_site" else {}
    rest_offered = {rest_id.get((c.get("args") or {}).get("option_index")) for c in legal.values()}
    wanted = {c.get("index", k) for k, c in enumerate(state.get("cards") or []) if pinned(c)
              and str(c.get("id") or "").split(".", 1)[-1] not in held} if commit and d in ("card_reward", "shop") else ()
    promised = {o.get("index") for o in state.get("options") or [] if brings(o) in commit} if commit and d == "event_choice" else ()
    forecast = _forecast(state, cards, enemies) if d == "combat_play" else None
    for a in sorted(legal):
        cmd = legal[a]
        args = cmd.get("args") or {}
        name = "toggle" if "toggle" in cmd else cmd.get("action", "other")
        s = t = -1
        alive = None  # the KEEP_ALIVE option this candidate is, when another choice stands beside it
        if name == "select_map_node" and healthy and len(legal) > 1 and node_type.get((args.get("col"), args.get("row"))) == "Elite":
            alive = "elite"
        elif name == "choose_option" and healthy and rest_id.get(args.get("option_index")) == "SMITH" and "HEAL" in rest_offered:
            alive = "smith"
        elif name == "remove_card":
            alive = "remove"
        elif name in ("select_card_reward", "buy_card") and args.get("card_index") in wanted and len(legal) > 1:
            alive = "commit"
        elif d == "card_reward" and len(legal) > 1:
            alive = "card"
        elif d == "event_choice" and len(legal) > 1:
            alive = "commit" if args.get("option_index") in promised else "event"
        flag.append(1 + KEEP_ALIVE.index(alive) if alive else 0)
        if name == "play_card":
            s = hand.get(args.get("card_index"), -1)
        elif name == "use_potion":
            s = potion.get(args.get("potion_index"), -1)
        elif name == "select_map_node":
            s = offer.get(("map", args.get("col"), args.get("row")), -1)
        elif name == "select_card_reward":
            s = offer.get(("card", args.get("card_index")), -1)
        elif name == "select_bundle":
            s, t = (offer.get((x, args.get("bundle_index")), -1) for x in ("bundle", "bundle's card"))
        elif name == "toggle":
            s = offer.get(("card", cmd["toggle"]), -1)
        elif name == "select_cards" and "," not in str(args.get("indices", "")) and len(selected) == 0:
            s = offer.get(("card", int(args["indices"])), -1) if str(args.get("indices", "")).isdigit() else -1
        elif name == "crystal_sphere_click":
            s = offer.get(("crystal", args.get("x"), args.get("y"), args.get("tool")), -1)
        elif name == "choose_option":
            s = offer.get(("option", args.get("option_index")), -1)
            *takes, t = offer.get(("names", args.get("option_index"))) or [-1]  # what the option names; of a trade what it takes, too
            s = takes[0] if takes else s
        elif name == "card_reward_option":
            s = offer.get(("option", args.get("option")), -1)
        elif name == "take_potion":  # for the potion held that makes room
            s, t = offer.get(("potion",), -1), potion.get(args.get("potion_index"), -1)
        elif name in ("buy_card", "buy_relic", "buy_potion"):
            s = offer.get((name, next(iter(args.values()), None)), -1)
        if "target_index" in args:
            t = enemy.get(args["target_index"], -1)
        kind.append(K.get(SAME_KIND.get(name, name), K["other"]))
        cnum += forecast(name, args) if forecast else [0.0] * CAND_DIM
        src.append(s)
        tgt.append(t)
        action.append(a)
    return _with_draw_order(state, {
        **tk.arrays(packed=packed), "tok_slot": _array(tk.slot, np.int64),
        "stat_cut": tk.cut,
        "explore": float(d in EXPLORE_DECISIONS),
        "cand_kind": _array(kind, np.int64), "cand_src": _array(src, np.int64),
        "cand_tgt": _array(tgt, np.int64), "cand_action": _array(action, np.int64),
        "cand_num": _array(cnum, np.float32).reshape(-1, CAND_DIM),
        "cand_flag": _array(flag, np.int64),
    })
