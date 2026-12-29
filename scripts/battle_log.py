"""Let the network play and write each run as a page to read.

    python scripts/battle_log.py --card Dominate            # a new run with this key card
    python scripts/battle_log.py --card "Demon Form" --seed 1000022 1000109
    python scripts/battle_log.py --cards                    # the cards that can be the key card
    python scripts/battle_log.py --ckpt X --eval results/eval/X.json --won   # every won seed

The page shows each floor, each combat round with HP, enemy intents and hand, every choice with the model's probability and its
runner-up. Greedy play on a seed gives the same run as eval_rules.py (same seed, same moves), so a seed from its results can be
looked at move by move.
"""
from __future__ import annotations

import argparse
import html
import json
import logging
import random
import re
import os
import sys

from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from train_entity import collate, load, pool_seeds  # noqa: E402

REST_HEAL = 0.3  # share of max HP a rest heals (assumed, as in the first game)


def _table(name: str) -> dict:
    """English texts of the installed game (setup_sts2_cli.sh puts them next to the engine)."""
    path = os.path.join(os.environ.get("STS2_CLI_DIR", ""), "localization_eng", name + ".json")
    return json.load(open(path, encoding="utf-8-sig")) if os.path.exists(path) else {}


def card_ids() -> dict[str, str]:
    """The cards that can be the key card of a run: id -> name."""
    from sts2_env.game.rollout_worker import commit_pool
    names = _table("cards")
    return {c: names.get(c + ".title", c) for c in commit_pool()}


def find_card(text: str) -> str:
    pool = card_ids()
    same = lambda a: re.sub(r"[\s'_]", "", a).lower()  # noqa: E731
    hit = [c for c in pool if same(text) in (same(c), same(pool[c]))]
    if len(hit) != 1:
        raise SystemExit(f"'{text}' cannot be a key card. Choose one of:\n" + ", ".join(sorted(pool.values())))
    return hit[0]


ROOM = {"RestSite": "Rest Site", "Unknown": "?"}  # the others by the engine's word
INTENT = {"StatusCard": "status card", "CardDebuff": "card debuff", "DebuffStrong": "strong debuff", "DeathBlow": "death blow", "Unknown": "?"}


def intents(e: dict) -> str:
    out = []
    for i in e.get("intents") or []:
        t = INTENT.get(i.get("type"), str(i.get("type")).lower())
        if i.get("damage") is not None:
            t += f" {i['damage']}" + (f"x{i['hits']}" if (i.get("hits") or 1) > 1 else "")
        out.append(t)
    return ", ".join(out) or "-"


def powers(x: dict) -> str:
    p = [f"{w.get('name')} {w.get('amount')}" if w.get("amount") is not None else str(w.get("name"))
         for w in x.get("powers") or []]
    return f" [{', '.join(p)}]" if p else ""


def label(s: dict, cmd: dict) -> str:
    """What a command does, in the words of the state it was chosen in."""
    if "toggle" in cmd:
        c = (s.get("cards") or [])[cmd["toggle"]]
        return f"mark {c.get('name')}"
    a, g = cmd.get("action"), cmd.get("args") or {}
    find = lambda items, i: next((x for x in items or [] if x.get("index") == i), {})  # noqa: E731
    enemy = lambda j: (s.get("enemies") or [{}] * (j + 1))[j].get("name", "?")  # noqa: E731
    full = lambda c: c.get("name", "?") + ("+" if c.get("upgraded") else "")  # noqa: E731
    if a == "play_card":
        return full(find(s.get("hand"), g["card_index"])) + (f" on {enemy(g['target_index'])}" if "target_index" in g else "")
    if a == "use_potion":
        p = find((s.get("player") or {}).get("potions"), g["potion_index"])
        return f"use {p.get('name', '?')}" + (f" on {enemy(g['target_index'])}" if "target_index" in g else "")
    if a == "end_turn":
        return "end turn"
    if a == "select_card_reward":
        return f"take {full((s.get('cards') or [])[g['card_index']])}"
    if a in ("skip_card_reward", "skip_select"):
        return "skip"
    if a == "select_bundle":
        return f"take bundle {g['bundle_index'] + 1}"
    if a == "select_map_node":
        c = next((c for c in s.get("choices") or [] if c["col"] == g["col"] and c["row"] == g["row"]), {})
        return f"{ROOM.get(c.get('type'), c.get('type'))} (column {g['col']})"
    if a == "choose_option":
        o = find(s.get("options"), g["option_index"])
        return o.get("title") or _table("rest_site_ui").get(f"OPTION_{o.get('option_id')}.name") or o.get("option_id") or "?"
    if a == "select_cards":
        cards = s.get("cards") or []
        return "choose " + ", ".join(full(cards[int(i)]) for i in str(g["indices"]).split(","))
    if a in ("buy_card", "buy_relic", "buy_potion"):
        kind = {"buy_card": "cards", "buy_relic": "relics", "buy_potion": "potions"}[a]
        it = find(s.get(kind), next(iter(g.values())))
        return f"buy {full(it)} ({it.get('cost')} gold)"
    if a == "remove_card":
        return f"remove a card ({s.get('card_removal_cost')} gold)"
    if a in ("take_potion", "skip_potion"):  # a potion on offer and no slot free: give one up for it, or leave it
        p = find((s.get("player") or {}).get("potions"), g.get("potion_index"))
        return f"drop {p.get('name', '?')} for it" if a == "take_potion" else "leave the potion"
    if a == "leave_room":
        return "leave"
    if a == "card_reward_option":  # the other buttons of a card reward
        return str(g["option"]).lower()
    if a == "crystal_sphere_click":
        return f"look at ({g['x']}, {g['y']}), {g['tool']} tool"
    return f"{a} {g}"


def deck_text(p: dict) -> str:
    names = {}
    for c in p.get("deck") or []:
        n = c.get("name", "?") + ("+" if c.get("upgraded") else "")
        names[n] = names.get(n, 0) + 1
    return ", ".join(f"{n} x{k}" if k > 1 else n for n, k in sorted(names.items()))


def _desc(x: dict) -> str:
    """An item's description as plain text: {Var} filled from its vars, [tags] dropped."""
    d = x.get("description") or ""
    if isinstance(d, dict):
        d = d.get("en") or next(iter(d.values()), "")
    v = x.get("vars") or {}
    d = re.sub(r"\{energyPrefix:energyIcons\((\d+)\)\}", r"\1 Energy", str(d))
    def fill(m):  # {Name}, {Name:diff()}, {Name:plural:card|cards}
        val, fmt = v.get(m.group(1)), m.group(2) or ""
        if fmt.startswith(":plural:"):
            one, _, many = fmt[len(":plural:"):].partition("|")
            return one if val == 1 else (many or one)
        return str(m.group(1) if val is None else val)
    d = re.sub(r"\{(\w+)(:[^{}]*)?\}", fill, str(d))
    return re.sub(r"\[/?[^\]]*\]", "", d)


def items_html(xs) -> str:
    """Relics or potions by name, each with its description on hover."""
    return ", ".join(f"<span title=\"{html.escape(_desc(x))}\">{html.escape(x.get('name') or x.get('id') or '?')}</span>"
                     for x in xs or [] if x) or "none"


def _powers(x: dict) -> dict:
    return {w.get("name"): w.get("amount") for w in x.get("powers") or [] if w.get("name")}


def _power_changes(b: dict, a: dict) -> list[str]:
    pb, pa = _powers(b), _powers(a)
    out = []
    for k in sorted(set(pb) | set(pa), key=str):
        x, y = pb.get(k), pa.get(k)
        if x == y:
            continue
        if k not in pa:
            out.append(f"{k} gone")
        elif isinstance(x, (int, float)) and isinstance(y, (int, float)):
            out.append(f"{k} {y - x:+g}")
        else:
            out.append(f"{k} {'' if y is None else y}".strip() if k not in pb else f"{k} {x}→{y}")
    return out


def effect(b: dict, a: dict) -> str:
    """What one move changed in the fight (and, for end_turn, what the enemies' turn did): the reason a
    card was worth playing, as far as the screen shows it."""
    parts = []
    eb = {e.get("index", j): e for j, e in enumerate(b.get("enemies") or [])}
    ea = {e.get("index", j): e for j, e in enumerate(a.get("enemies") or [])}
    for k, e in eb.items():
        x = ea.get(k)
        name = e.get("name", "?")
        if (e.get("hp") or 0) <= 0:
            continue
        if x is None or (x.get("hp") or 0) <= 0:
            parts.append(f"{name} dies")
            continue
        ch = []
        if (x.get("hp") or 0) != (e.get("hp") or 0):
            ch.append(f"HP {(x.get('hp') or 0) - (e.get('hp') or 0):+d}")
        if (x.get("block") or 0) != (e.get("block") or 0):
            ch.append(f"Block {(x.get('block') or 0) - (e.get('block') or 0):+d}")
        ch += _power_changes(e, x)
        if ch:
            parts.append(f"{name} " + ", ".join(ch))
    for k, x in ea.items():
        if k not in eb and (x.get("hp") or 0) > 0:
            parts.append(f"new enemy: {x.get('name', '?')}")
    pb, pa = b.get("player") or {}, a.get("player") or {}
    me = []
    if (pa.get("hp") or 0) != (pb.get("hp") or 0):
        me.append(f"HP {(pa.get('hp') or 0) - (pb.get('hp') or 0):+d}")
    if (pa.get("block") or 0) != (pb.get("block") or 0) and a.get("round") == b.get("round"):
        me.append(f"Block {(pa.get('block') or 0) - (pb.get('block') or 0):+d}")
    me += _power_changes(pb, pa)
    if me:
        parts.append("player " + ", ".join(me))
    if a.get("round") != b.get("round") and a.get("decision") == "combat_play":
        parts.insert(0, "with the enemy turn")
    return "; ".join(parts)


def waste(s: dict, cmd: dict) -> dict:
    """Diagnostic "a little wasteful" amounts of a move, read off the state it was chosen in."""
    p, a, g = s.get("player") or {}, cmd.get("action"), cmd.get("args") or {}
    hp, mx = p.get("hp") or 0, p.get("max_hp") or 0
    if a == "use_potion":
        pot = next((x for x in p.get("potions") or [] if x.get("index") == g.get("potion_index")), {})
        pct = (pot.get("vars") or {}).get("HealPercent")
        if pct:
            return {"overheal": max(0, round(mx * pct / 100) - (mx - hp))}
    if a == "choose_option" and s.get("decision") == "rest_site":
        o = next((x for x in s.get("options") or [] if x.get("index") == g.get("option_index")), {})
        if o.get("option_id") == "HEAL":
            return {"overheal": max(0, int(mx * REST_HEAL) - (mx - hp))}
    if a == "end_turn" and s.get("decision") == "combat_play":
        energy = s.get("energy") or 0
        playable = any(c.get("can_play") and ((c.get("cost") or 0) <= energy or (c.get("cost") or 0) < 0)
                       for c in s.get("hand") or [])
        incoming = sum((i.get("damage") or 0) * (i.get("hits") or 1) for x in s.get("enemies") or []
                       if (x.get("hp") or 0) > 0 for i in x.get("intents") or [] if i.get("type") == "Attack")
        keeps = any(w.get("name") == "Barricade" for w in p.get("powers") or []) or any(
            r.get("name") in ("Calipers", "Parrying Shield") for r in p.get("relics") or [])
        out = {"energy_left": energy if playable and energy > 0 else 0}
        if not keeps:
            out["excess_block"] = max(0, (p.get("block") or 0) - incoming)
        return out
    return {}


BASICS = ("CARD.STRIKE_IRONCLAD", "CARD.DEFEND_IRONCLAD")


def _alive_hp(s: dict) -> int:
    """Enemy HP left; parts with a placeholder HP (e.g. 999,999,999 on an act-1 boss) do not count."""
    return sum(min(max(0, e.get("hp") or 0), e.get("max_hp") or 0) for e in s.get("enemies") or []
               if (e.get("max_hp") or 0) < 100_000)


class StyleTracker:
    """Candidate "fun" measures of one run (no reward, measurement only): per combat how hard and
    fast it was won and the biggest turn, and the deck at each boss (for synergy analysis later)."""

    def __init__(self):
        self.combats, self.decks, self.cur, self.turn = [], [], None, None
        self.rewards, self.removes, self.shops = [], 0, []  # card rewards (floor, skipped, skip prob); shop removals

    def see(self, s: dict, cmd: dict | None, floor: int) -> None:
        d, p, ctx = s.get("decision"), s.get("player") or {}, s.get("context") or {}
        if d == "combat_play":
            if self.cur is not None and floor != self.cur["floor"]:  # straight into the next fight, no screen between
                self._close(s, won=True)                             # (Ascension 10's second final boss)
            if self.cur is None:
                self.cur = {"room": ctx.get("room_type"), "floor": floor, "hp0": p.get("hp") or 0, "max_hp": p.get("max_hp") or 1,
                            "enemy_max": sum(e.get("max_hp") or 0 for e in s.get("enemies") or [] if (e.get("max_hp") or 0) < 100_000),
                            "max_turn_dmg": 0, "max_cards_turn": 0, "rounds": 0}
                if ctx.get("room_type") == "Boss":
                    self.decks.append({"floor": floor, "boss": (ctx.get("boss") or {}).get("id"),
                                       "deck": [c.get("id", "?") + ("+" if c.get("upgraded") else "") for c in p.get("deck") or []],
                                       "types": [c.get("type") for c in p.get("deck") or []],
                                       "relics": [r.get("id") for r in p.get("relics") or []]})
            r = s.get("round") or 0
            if self.turn is None or self.turn["round"] != r:
                self.turn = {"round": r, "hp": _alive_hp(s), "cards": 0}
                self.cur["rounds"] = max(self.cur["rounds"], r)
            if cmd and cmd.get("action") == "play_card":
                self.turn["cards"] += 1
                self.cur["max_cards_turn"] = max(self.cur["max_cards_turn"], self.turn["cards"])
            if cmd and cmd.get("action") == "end_turn":
                self.cur["max_turn_dmg"] = max(self.cur["max_turn_dmg"], self.turn["hp"] - _alive_hp(s))
        elif self.cur is not None and d not in ("card_select", None) and d != "game_over":
            self._close(s, won=True)

    def _close(self, s: dict, won: bool) -> None:
        c, p = self.cur, s.get("player") or {}
        if self.turn is not None and won:  # the killing turn ended without end_turn
            c["max_turn_dmg"] = max(c["max_turn_dmg"], self.turn["hp"])
        c.update(won=won, hp_lost=c["hp0"] - (p.get("hp") or 0) if won else c["hp0"])
        self.combats.append(c)
        self.cur = self.turn = None

    def result(self, final: dict, won_run: bool) -> dict:
        if self.cur is not None:
            self._close(final, won=won_run)
        return {"combats": self.combats, "decks": self.decks, "rewards": self.rewards, "removes": self.removes, "shops": self.shops}


@torch.no_grad()
def boss_odds(model, s: dict, legal: dict, ascension: int) -> list[tuple[str, float]]:
    """boss_head's "beats this act's boss" estimate if each offered card joined the deck (and if none did):
    the same decision re-encoded with the card added, so only the deck differs."""
    from sts2_env.game.entities import encode_entities
    p = s.get("player") or {}
    names = ["none"] + [c.get("name", "?") + ("+" if c.get("upgraded") else "") for c in s.get("cards") or []]
    decks = [p.get("deck") or []] + [(p.get("deck") or []) + [c] for c in s.get("cards") or []]
    obs = [encode_entities({**s, "player": {**p, "deck": d}}, legal, set(), ascension) for d in decks]
    prob = torch.sigmoid(model(collate(obs), aux=True)[2].float()).tolist()
    return list(zip(names, prob))


@torch.no_grad()
def replay(model, env, seed: str, commit=()) -> tuple[list[str], dict, list[dict]]:
    """HTML lines, final info, and one record per model decision (value, reward-to-go, waste, upgrades). commit: the promised cards."""
    env.reset(options={"run_seed": seed, "commit": list(commit)})
    out, last_floor, last_round, last_dec = [], None, None, None
    recs, rewards, smith, prev = [], [], False, None  # prev = (out index of the last move line, its value)
    style = StyleTracker()
    held = None  # relic and potion ids held after the last decision: what changes is shown where it happens
    moved = None  # (out index, state) of the last combat move: its effect is read from the next state
    got_at = {}  # promised card -> the floor it came on
    bossed = Counter()  # act -> its boss rooms so far

    def offer(c: dict) -> str:
        """A card or relic on offer, and what the promise makes of it."""
        n = str(c.get("id") or "").split(".", 1)[-1]
        return c.get("name", "?") + ("+" if c.get("upgraded") else "") + (
            " [key card]" if n in env.commit else " [synergy]" if n in env._partners or "R:" + n in env._partners else "")
    while True:
        s = env._state or {}
        e = env.entities()
        d, ctx, p = s.get("decision"), s.get("context") or {}, s.get("player") or {}
        now = (Counter(r.get("id") for r in p.get("relics") or []), Counter(x.get("id") for x in p.get("potions") or [] if x))
        if held is not None and out:
            for kind, cur, old_, xs in (("relic", now[0], held[0], p.get("relics")), ("potion", now[1], held[1], p.get("potions"))):
                got = cur - old_
                if got:
                    out.append(f"<li class=ctx>New {kind}: {items_html([x for x in xs or [] if x and x.get('id') in got])}</li>")
                if kind == "relic" and old_ - cur:
                    relics = _table("relics")
                    out.append(f"<li class=ctx>Lost relic: {html.escape(', '.join(relics.get(str(r).split('.')[-1] + '.title', str(r)) for r in old_ - cur))}</li>")
        held = now
        for c in p.get("deck") or []:
            n = str(c.get("id") or "").split(".", 1)[-1]
            if n in env.commit:
                got_at.setdefault(n, env.total_floor)
        if moved is not None:  # what the last combat move changed, on its own line
            i, before = moved
            fx = effect(before, s)
            if fx:
                out[i] = out[i][:-5] + f" <span class=fx>effect: {html.escape(fx)}</span></li>"
            moved = None
        if env.total_floor != last_floor:
            last_floor, last_round = env.total_floor, None
            room = ROOM.get(ctx.get("room_type"), ctx.get("room_type"))
            if out:
                out.append("</ul></details>")
            bossed[ctx.get("act")] += ctx.get("room_type") == "Boss"
            boss = ctx.get("second_boss" if bossed[ctx.get("act")] > 1 else "boss") or {}  # Ascension 10 ends with two
            boss = _table("encounters").get(f"{boss.get('id')}.title") or boss.get("name")
            out.append(f"<details open><summary><b>Floor {env.total_floor}</b>, act {ctx.get('act')}, {room}"
                       + (f" ({html.escape(boss)})" if boss and ctx.get("room_type") == "Boss" else "")
                       + f": HP {p.get('hp')}/{p.get('max_hp')}, {p.get('gold')} gold, {p.get('deck_size')} cards"
                       + "</summary><ul>")
            pots = p.get("potions") or []
            out.append(f"<li class=deck>Relics ({len(p.get('relics') or [])}): {items_html(p.get('relics'))}<br>Potions: {items_html(pots)}"
                       + (f" ({sum(x is None for x in pots)} free)" if any(x is None for x in pots) else "") + "</li>")
            if ctx.get("room_type") == "Boss":
                out.append(f"<li class=deck>Deck: {html.escape(deck_text(p))}</li>")
        if len(e["cand_action"]) == 0:
            action, note = int(np.flatnonzero(env.action_masks())[0]), None
        else:
            logits, value = model(collate([e]))
            v = float(value[0])
            if prev:  # what the last move did to the model's own estimate
                i, v0 = prev
                out[i] = out[i][:-5] + f" <span class=v>value {v0:.2f} to {v:.2f} ({v - v0:+.2f})</span></li>"
            prob = torch.softmax(logits[0].float(), -1)
            best = int(logits[0].argmax())  # as eval's play(): ties (two identical cards) go to the first
            order = [best] + [k for k in prob.argsort(descending=True).tolist() if k != best]
            legal = env._legal()
            action = int(e["cand_action"][order[0]])
            alts = [f"{html.escape(label(s, legal[int(e['cand_action'][k])]))} {prob[k]:.0%}" for k in order[1:3]]
            now = f" (at HP {p.get('hp')}/{p.get('max_hp')})" if legal[action].get("action") == "use_potion" else ""
            note = (f"→ <b>{html.escape(label(s, legal[action]) + now)}</b> <span class=p>{prob[order[0]]:.0%}</span>"
                    + (f" <span class=alt>(next: {', '.join(alts)})</span>" if alts else ""))
            if d == "card_reward" and s.get("cards"):  # why this card: the boss estimate with each choice
                odds = boss_odds(model, s, legal, env.ascension_level)
                note += " <span class=v>chance to beat this act's boss: " + html.escape(
                    ", ".join(f"{n} {q:.0%}" for n, q in odds)) + "</span>"
            w = waste(s, legal[action])
            if w.get("overheal"):
                note += f" <span class=w>overheal {w['overheal']}</span>"
            if w.get("energy_left"):
                note += f" <span class=w>Energy left {w['energy_left']}</span>"
            if w.get("excess_block", 0) >= 10:
                note += f" <span class=w>unused Block {w['excess_block']}</span>"
            rec = {"v": v, "t": len(rewards), "d": d, "floor": env.total_floor, **w}
            if d == "card_reward" and s.get("cards"):
                rec["boss_odds"] = odds
            if smith and d == "card_select":
                rec["upgrade"] = label(s, legal[action]).removeprefix("choose ")
            if d == "rest_site":
                rec["rest"] = label(s, legal[action])
                rec["hp_ratio"] = (p.get("hp") or 0) / max(p.get("max_hp") or 1, 1)
                rec["rest_p"] = {label(s, legal[int(e["cand_action"][k])]): round(float(prob[k]), 4) for k in order}
            smith = d == "rest_site" and label(s, legal[action]) == "Smith"
            if d == "card_reward":
                style.rewards.append((env.total_floor, legal[action].get("action") == "skip_card_reward",
                                      float(sum(prob[k] for k in range(len(order))
                                                if legal[int(e["cand_action"][k])].get("action") == "skip_card_reward"))))
            if legal[action].get("action") == "remove_card":
                style.removes += 1
            if d == "shop":  # (removal affordable, offered as a candidate, its prob)
                rm = [k for k in range(len(order)) if legal[int(e["cand_action"][k])].get("action") == "remove_card"]
                cost = s.get("card_removal_cost")
                style.shops.append((cost is not None and cost <= (p.get("gold") or 0), bool(rm),
                                    float(sum(prob[k] for k in rm))))
            recs.append(rec)
        if d == "combat_play" and s.get("round") != last_round:
            last_round = s.get("round")
            foes = "<br>".join(f"&nbsp;&nbsp;{html.escape(x.get('name', '?'))} HP {x.get('hp')}/{x.get('max_hp')}"
                               + (f", Block {x['block']}" if x.get("block") else "")
                               + f", intent: {intents(x)}{html.escape(powers(x))}"
                               for x in s.get("enemies") or [] if (x.get("hp") or 0) > 0)
            hand = ", ".join(c.get("name", "?") + ("+" if c.get("upgraded") else "") for c in s.get("hand") or [])
            out.append(f"<li class=round><b>Round {last_round}</b>: HP {p.get('hp')}/{p.get('max_hp')},"
                       f" Block {p.get('block') or 0}, Energy {s.get('energy')}{html.escape(powers(p))}<br>{foes}"
                       f"<br>&nbsp;&nbsp;Hand: {html.escape(hand)}</li>")
        elif note and d != last_dec and d != "combat_play":
            opts = {"card_reward": lambda: "Card reward: " + ", ".join(map(offer, s.get("cards") or [])),
                    "shop": lambda: "Shop: " + ", ".join(f"{offer(c)} ({c.get('cost')} gold)" for k in ("cards", "relics", "potions") for c in s.get(k) or [] if c.get("name") != "?.title"),  # that one is sold
                    "event_choice": lambda: f"Event, {s.get('event_name')}: "
                                            + " / ".join(o.get("title") or "?" for o in s.get("options") or []),
                    "map_select": lambda: "Paths: " + ", ".join(ROOM.get(c.get("type"), c.get("type")) for c in s.get("choices") or []),
                    }.get(d)
            if opts:
                out.append(f"<li class=ctx>{html.escape(opts())}</li>")
        if note:
            out.append(f"<li>{note}</li>")
            prev = (len(out) - 1, v)
            if d in ("combat_play", "card_select") and s.get("enemies"):
                moved = (len(out) - 1, s)
        last_dec = d
        style.see(s, env._legal().get(action), env.total_floor)
        _, r, term, trunc, info = env.step(action)
        rewards.append(r)
        if term or trunc:
            togo = np.cumsum(rewards[::-1])[::-1]
            for rec in recs:
                rec["G"], rec["won"] = float(togo[rec.pop("t")]), bool(info.get("player_won"))
            fs = env._state or {}
            fp = fs.get("player") or p
            info["got_at"] = got_at
            end = "won" if info.get("player_won") else ("stopped" if trunc else "lost")
            out.append(f"</ul></details><h2>Result: {end} on floor {info.get('floor')} with {fp.get('hp')} HP</h2>"
                       f"<p class=deck>Final deck: {html.escape(deck_text(fp))}</p>")
            info["style"] = style.result(fs, bool(info.get("player_won")))
            return out, info, recs


PAGE = """<!DOCTYPE html><html lang=en><meta charset=utf-8><title>{title}</title><style>
body{{font:14px/1.5 system-ui,sans-serif;max-width:1000px;margin:20px auto;padding:0 12px}}
summary{{cursor:pointer;padding:4px;background:#eef}} ul{{margin:4px 0 10px}} li{{margin:2px 0}}
.round{{list-style:none;background:#f7f7f7;padding:4px;margin-top:6px}} .p{{color:#06c}} .alt{{color:#888;font-size:12px}}
.ctx{{list-style:none;color:#555}} .deck{{list-style:none;color:#363;font-size:13px}}
.v{{color:#a60;font-size:12px}} .fx{{color:#272;font-size:12px}} .w{{color:#c00;font-size:12px}}</style>
<h1>{title}</h1><p>{about}</p>
<p>Percentages are the model's probabilities for its move and for the next best ones. The value is its estimate of the reward
still to come in this run, before and after the move. Red notes mark small losses such as unspent Energy; training does not use them.</p>{body}</html>"""


def make_env(a):
    from sts2_env.game.env import STS2GameEnv
    rewards = json.load(open(a.rewards, encoding="utf-8")) if a.rewards else None
    return STS2GameEnv(character_id="Ironclad", ascension_level=a.ascension, max_acts=3, flat_obs=False,
                       stall_turns=int(os.environ.get("STS2_STALL", 0)),  # as eval_rules.py
                       reward_shaping=True, rewards=rewards)  # the training rewards: reward-to-go matches the value


def _stats_worker(job) -> list[dict]:
    a, seeds = job
    logging.disable(logging.WARNING)
    torch.set_num_threads(1)
    model, env = load(a.ckpt).eval(), make_env(a)
    recs = []
    for seed in seeds:
        recs += replay(model, env, seed)[2]
    env.close()
    return recs


def _style_worker(job) -> list[dict]:
    a, seeds = job
    logging.disable(logging.WARNING)
    torch.set_num_threads(1)
    model, env = load(a.ckpt).eval(), make_env(a)
    out = []
    for seed in seeds:
        info = replay(model, env, seed)[1]
        out.append({"seed": seed, "floor": int(info["floor"]), "won": bool(info.get("player_won")), **info["style"]})
    env.close()
    return out


def spearman(x, y) -> float:
    """Rank correlation (ties share the mean rank)."""
    def rank(a):
        a = np.asarray(a, float)
        r = np.empty(len(a))
        r[a.argsort(kind="stable")] = np.arange(len(a))
        _, inv = np.unique(a, return_inverse=True)
        return (np.bincount(inv, r) / np.bincount(inv))[inv]
    if len(x) < 3:
        return float("nan")
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def style_summary(runs: list[dict]) -> dict:
    """Distributions of the candidate fun measures and how each goes with winning (Spearman with the
    final floor; for deck measures at a boss, with passing that boss)."""
    q = lambda x: {"p10": round(float(np.percentile(x, 10)), 3), "median": round(float(np.median(x)), 3),  # noqa: E731
                   "p90": round(float(np.percentile(x, 90)), 3), "mean": round(float(np.mean(x)), 3)} if len(x) else None
    won_c = [c for r in runs for c in r["combats"] if c["won"]]
    combat = {
        "hp_lost_share": [c["hp_lost"] / c["max_hp"] for c in won_c],
        "rounds": [c["rounds"] for c in won_c],
        "max_turn_dmg_share": [c["max_turn_dmg"] / max(c["enemy_max"], 1) for c in won_c],
        "max_turn_dmg": [c["max_turn_dmg"] for c in won_c],
        "max_cards_turn": [c["max_cards_turn"] for c in won_c],
    }
    out = {"runs": len(runs), "won_combats": len(won_c),
           "one_turn_kills": round(float(np.mean([c["rounds"] <= 1 for c in won_c])), 4),
           "combat": {k: q(v) for k, v in combat.items()},
           "boss_combat": {k: q([f(c) for c in won_c if c["room"] == "Boss"]) for k, f in (
               ("hp_lost_share", lambda c: c["hp_lost"] / c["max_hp"]), ("rounds", lambda c: c["rounds"]),
               ("max_turn_dmg", lambda c: c["max_turn_dmg"]))}}
    # per run (mean over its won combats) vs final floor
    corr = {}
    for k, f in (("hp_lost_share", lambda c: c["hp_lost"] / c["max_hp"]), ("rounds", lambda c: c["rounds"]),
                 ("max_turn_dmg_share", lambda c: c["max_turn_dmg"] / max(c["enemy_max"], 1)),
                 ("max_cards_turn", lambda c: c["max_cards_turn"])):
        xs, ys = [], []
        for r in runs:
            cs = [f(c) for c in r["combats"] if c["won"] and c["room"] == "Monster"]
            if cs:
                xs.append(np.mean(cs)); ys.append(r["floor"])
        corr[k] = round(float(spearman(xs, ys)), 3)
    out["combat_vs_floor_spearman"] = corr
    decks = [(dk, r) for r in runs for dk in r["decks"]]
    def deck_m(dk):
        n = max(len(dk["deck"]), 1)
        return {"size": len(dk["deck"]), "upgraded_share": sum(c.endswith("+") for c in dk["deck"]) / n,
                "basic_share": sum(c.rstrip("+") in BASICS for c in dk["deck"]) / n,
                "curses": sum(t == "Curse" for t in dk["types"])}
    dm = [(deck_m(dk), r["floor"] > dk["floor"]) for dk, r in decks]
    out["boss_decks"] = {k: q([m[k] for m, _ in dm]) for k in ("size", "upgraded_share", "basic_share", "curses")}
    out["boss_deck_vs_pass_spearman"] = {k: round(float(spearman([m[k] for m, _ in dm], [p for _, p in dm])), 3)
                                         for k in ("size", "upgraded_share", "basic_share", "curses")}
    # route: elites fought per act (act = bosses already met), deck at the i-th boss
    elites = [[0, 0, 0] for _ in runs]
    for e, r in zip(elites, runs):
        for c in r["combats"]:
            if c["room"] == "Elite":
                e[min(sum(dk["floor"] < c["floor"] for dk in r["decks"]), 2)] += 1
    rw = [x for r in runs for x in r["rewards"]]
    out["card_rewards"] = {"per_run": round(len(rw) / max(len(runs), 1), 1),
                           "skip_rate": round(float(np.mean([x[1] for x in rw])), 3) if rw else None,
                           "skip_prob_mean": round(float(np.mean([x[2] for x in rw])), 3) if rw else None,
                           "removes_per_run": round(float(np.mean([r["removes"] for r in runs])), 2)}
    out["elites_per_act"] = [round(float(np.mean([e[i] for e in elites])), 2) for i in range(3)]
    out["deck_at_boss"] = [{"n": len(ds), "size": round(float(np.mean([len(d) for d in ds])), 1),
                            "upgraded": round(float(np.mean([sum(c.endswith("+") for c in d) for d in ds])), 1)}
                           for ds in ([r["decks"][i]["deck"] for r in runs if len(r["decks"]) > i] for i in range(2))]
    return out


def stats(recs: list[dict]) -> dict:
    """Waste per run and value calibration (predicted vs actual reward-to-go, by tenth of predictions)."""
    from collections import Counter
    turns = [r for r in recs if "energy_left" in r]
    v = np.array([r["v"] for r in recs])
    g = np.array([r["G"] for r in recs])
    edges = np.quantile(v, np.linspace(0, 1, 11))
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (v >= lo) & (v <= hi)
        won = np.array([r["won"] for r in recs])[m]
        bins.append({"pred": round(float(v[m].mean()), 3), "actual": round(float(g[m].mean()), 3),
                     "win_rate": round(float(won.mean()), 4), "n": int(m.sum())})
    up = Counter(r["upgrade"] for r in recs if "upgrade" in r)
    return {
        "decisions": len(recs), "end_turns": len(turns),
        "end_turn_with_energy_and_playable_card": round(sum(r["energy_left"] > 0 for r in turns) / max(len(turns), 1), 4),
        "energy_left_per_turn": round(sum(r["energy_left"] for r in turns) / max(len(turns), 1), 3),
        "excess_block_per_turn": round(float(np.mean([r["excess_block"] for r in turns if "excess_block" in r])), 2),
        "turns_with_excess_block_10plus": round(float(np.mean([r["excess_block"] >= 10 for r in turns if "excess_block" in r])), 4),
        "heals": sum("overheal" in r for r in recs), "overheal_total": sum(r.get("overheal", 0) for r in recs),
        "heals_with_overheal": sum(r.get("overheal", 0) > 0 for r in recs),
        "rest_choices": dict(Counter(r["rest"] for r in recs if "rest" in r)),
        "rest_smith_prob_mean": round(float(np.mean([r["rest_p"].get("Smith", 0) for r in recs if "rest" in r] or [0])), 4),
        "rest_hp_ratio_when_heal": round(float(np.mean([r["hp_ratio"] for r in recs if r.get("rest") == "Rest"] or [0])), 3),
        "rest_by_hp": {f"{lo:.0%}-{hi:.0%}": dict(Counter(r["rest"] for r in recs if "rest" in r and lo <= r["hp_ratio"] < hi))
                       for lo, hi in ((0, .5), (.5, .7), (.7, .8), (.8, .9), (.9, 1.01))},
        "upgrades": dict(up.most_common(15)), "upgrades_total": sum(up.values()),
        "value_calibration": bins, "value_corr": round(float(np.corrcoef(v, g)[0, 1]), 3),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="models/ironclad_a10.pt")
    p.add_argument("--card", nargs="*", default=[], help="the key card of the run (or two), by name or id")
    p.add_argument("--cards", action="store_true", help="list the cards that can be the key card")
    p.add_argument("--seed", nargs="*", default=[], help="none: a random one")
    p.add_argument("--eval", help="eval JSON to take seeds from (with --won or --floor)")
    p.add_argument("--won", action="store_true", help="every won seed of --eval")
    p.add_argument("--floor", type=int, help="every seed of --eval that ended on this floor")
    p.add_argument("--ascension", type=int, default=10)
    p.add_argument("--rewards", default="configs/rewards_promise_clear.json", help="as the checkpoint was trained with")
    p.add_argument("--out-dir", default="output/logs")
    p.add_argument("--stats", type=int, help="no logs: play this many dev seeds and write waste + value calibration")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--style", type=int, help="no logs: play this many dev seeds and write the fun measures")
    a = p.parse_args()
    if a.cards:
        print(", ".join(sorted(card_ids().values())))
        return
    if a.style:
        import multiprocessing as mp
        seeds = pool_seeds("dev", a.style)
        with mp.get_context("spawn").Pool(a.workers) as pool:
            runs = [r for rs in pool.map(_style_worker, [(a, seeds[i::a.workers]) for i in range(a.workers)]) for r in rs]
        tag = os.path.splitext(os.path.basename(a.ckpt))[0]
        summary = style_summary(runs)
        json.dump({"ckpt": a.ckpt, "summary": summary, "runs": runs},
                  open(f"results/eval/style_{tag}_dev{a.style}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        return
    if a.stats:
        import multiprocessing as mp
        seeds = pool_seeds("dev", a.stats)
        with mp.get_context("spawn").Pool(a.workers) as pool:
            recs = [r for rs in pool.map(_stats_worker, [(a, seeds[i::a.workers]) for i in range(a.workers)]) for r in rs]
        out = {"ckpt": a.ckpt, "runs": a.stats, **stats(recs)}
        path = f"results/eval/diag_{os.path.splitext(os.path.basename(a.ckpt))[0]}_dev{a.stats}.json"
        json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return
    seeds = list(a.seed)
    if a.eval:
        rs = json.load(open(a.eval, encoding="utf-8"))["results"]
        seeds += [r["seed"] for r in rs if (a.won and r["won"]) or (a.floor is not None and r["floor"] == a.floor)]
    if not seeds and a.eval:
        p.error("no such seeds: --eval goes with --won or --floor")
    for k in ("STS2_TOKENS", "STS2_LEAN"):  # they leave out the names and texts of a fight; the decisions are the same (check_tokens.py)
        os.environ.pop(k, None)
    seeds = seeds or [str(random.randrange(5_000_000, 10_000_000))]  # practice has the seeds from 10,000,000 on
    commit = [find_card(c) for c in a.card]
    logging.disable(logging.WARNING)
    torch.set_num_threads(1)  # as the eval workers: other thread counts round differently and can flip a close choice
    model, env = load(a.ckpt).eval(), make_env(a)
    os.makedirs(a.out_dir, exist_ok=True)
    tag = os.path.splitext(os.path.basename(a.ckpt))[0]
    for seed in seeds:
        body, info, _ = replay(model, env, seed, commit)
        title = f"Seed {seed}: {'won' if info.get('player_won') else 'lost'} on floor {info.get('floor')}"
        names, last = card_ids() if commit else {}, [str(c.get("id")).split(".", 1)[-1] for c in ((env._state or {}).get("player") or {}).get("deck") or []]
        told = " ".join(f"Key card {names[c]}: " + (f"taken on floor {info['got_at'][c]}, {last.count(c)} in the final deck." if c in info["got_at"]
                                                    else "never in the deck.") for c in commit)
        path = os.path.join(a.out_dir, "_".join([tag, *commit, f"seed{seed}"]) + ".html")
        with open(path, "w", encoding="utf-8") as f:
            f.write(PAGE.format(title=title, about=html.escape(f"Ironclad, Ascension {a.ascension}, {a.ckpt}. {told}"), body=chr(10).join(body)).replace(" #C{Count}", ""))  # the Test Subject's number, left open by the engine
        print(f"{title}. {told}\n  {os.path.abspath(path)}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
