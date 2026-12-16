"""Replay evaluation runs with a checkpoint and write each as a readable HTML log (Korean labels).

Greedy play on a seed gives the same run as `train_entity.py eval` (same seed, same moves), so
a seed from an eval JSON can be looked at move by move: each floor, each combat round with HP,
enemy intents and hand, every choice with the model's probability and its runner-up.

    python scripts/battle_log.py --ckpt runs/long4/ppo_416844853.pt --seed 1000022 1000109
    python scripts/battle_log.py --ckpt X --eval results/eval/X.json --won   # every won seed
"""
from __future__ import annotations

import argparse
import html
import json
import logging
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from train_entity import collate, load  # noqa: E402

ROOM = {"Monster": "일반 전투", "Elite": "엘리트", "Boss": "보스", "Event": "이벤트", "RestSite": "휴식처",
        "Shop": "상점", "Treasure": "보물", "Map": "지도", "Unknown": "?"}
INTENT = {"Attack": "공격", "Defend": "방어", "Buff": "강화", "Debuff": "약화", "Sleep": "수면", "Stun": "기절",
          "Escape": "도주", "Unknown": "?"}


def intents(e: dict) -> str:
    out = []
    for i in e.get("intents") or []:
        t = INTENT.get(i.get("type"), i.get("type"))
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
        return f"선택 표시: {c.get('name')}"
    a, g = cmd.get("action"), cmd.get("args") or {}
    find = lambda items, i: next((x for x in items or [] if x.get("index") == i), {})  # noqa: E731
    enemy = lambda j: (s.get("enemies") or [{}] * (j + 1))[j].get("name", "?")  # noqa: E731
    if a == "play_card":
        c = find(s.get("hand"), g["card_index"])
        name = c.get("name", "?") + ("+" if c.get("upgraded") else "")
        return name + (f" → {enemy(g['target_index'])}" if "target_index" in g else "")
    if a == "use_potion":
        p = find((s.get("player") or {}).get("potions"), g["potion_index"])
        return f"포션 {p.get('name', '?')}" + (f" → {enemy(g['target_index'])}" if "target_index" in g else "")
    if a == "end_turn":
        return "턴 종료"
    if a == "select_card_reward":
        return f"카드 {(s.get('cards') or [])[g['card_index']].get('name')}"
    if a in ("skip_card_reward", "skip_select"):
        return "건너뛰기"
    if a == "select_bundle":
        return f"묶음 {g['bundle_index']}"
    if a == "select_map_node":
        c = next((c for c in s.get("choices") or [] if c["col"] == g["col"] and c["row"] == g["row"]), {})
        return f"{ROOM.get(c.get('type'), c.get('type'))} (열 {g['col']})"
    if a == "choose_option":
        o = find(s.get("options"), g["option_index"])
        return o.get("title") or {"HEAL": "휴식(회복)", "SMITH": "강화"}.get(o.get("option_id"), o.get("option_id") or "?")
    if a == "select_cards":
        cards = s.get("cards") or []
        return "고름: " + ", ".join(cards[int(i)].get("name", "?") for i in str(g["indices"]).split(","))
    if a in ("buy_card", "buy_relic", "buy_potion"):
        kind = {"buy_card": "cards", "buy_relic": "relics", "buy_potion": "potions"}[a]
        it = find(s.get(kind), next(iter(g.values())))
        return f"구매 {it.get('name', '?')} ({it.get('cost')}골드)"
    if a == "remove_card":
        return f"카드 제거 ({s.get('card_removal_cost')}골드)"
    if a == "leave_room":
        return "나가기"
    return f"{a} {g}"


def deck_text(p: dict) -> str:
    names = {}
    for c in p.get("deck") or []:
        n = c.get("name", "?") + ("+" if c.get("upgraded") else "")
        names[n] = names.get(n, 0) + 1
    return ", ".join(f"{n} x{k}" if k > 1 else n for n, k in sorted(names.items()))


@torch.no_grad()
def replay(model, env, seed: str) -> tuple[list[str], dict]:
    env.reset(options={"run_seed": seed})
    out, last_floor, last_round, last_dec = [], None, None, None
    while True:
        s = env._state or {}
        e = env.entities()
        d, ctx, p = s.get("decision"), s.get("context") or {}, s.get("player") or {}
        if env.total_floor != last_floor:
            last_floor, last_round = env.total_floor, None
            room = ROOM.get(ctx.get("room_type"), ctx.get("room_type"))
            if out:
                out.append("</ul></details>")
            boss = (ctx.get("boss") or {}).get("name")
            out.append(f"<details open><summary><b>{env.total_floor}층</b> (막 {ctx.get('act')}) {room} — "
                       f"HP {p.get('hp')}/{p.get('max_hp')} · 골드 {p.get('gold')} · 덱 {p.get('deck_size')}장"
                       + (f" · 이번 막 보스: {html.escape(boss)}" if boss and ctx.get("room_type") == "Boss" else "")
                       + "</summary><ul>")
            if ctx.get("room_type") == "Boss":
                out.append(f"<li class=deck>덱: {html.escape(deck_text(p))}<br>유물: "
                           f"{html.escape(', '.join(r.get('name', '?') for r in p.get('relics') or []))}</li>")
        if len(e["cand_action"]) == 0:
            action, note = int(np.flatnonzero(env.action_masks())[0]), None
        else:
            logits, _ = model(collate([e]))
            prob = torch.softmax(logits[0].float(), -1)
            best = int(logits[0].argmax())  # as eval's play(): ties (two identical cards) go to the first
            order = [best] + [k for k in prob.argsort(descending=True).tolist() if k != best]
            legal = env._legal()
            action = int(e["cand_action"][order[0]])
            alts = [f"{html.escape(label(s, legal[int(e['cand_action'][k])]))} {prob[k]:.0%}" for k in order[1:3]]
            now = f" (그때 HP {p.get('hp')}/{p.get('max_hp')})" if legal[action].get("action") == "use_potion" else ""
            note = (f"→ <b>{html.escape(label(s, legal[action]) + now)}</b> <span class=p>{prob[order[0]]:.0%}</span>"
                    + (f" <span class=alt>(다른 후보: {', '.join(alts)})</span>" if alts else ""))
        if d == "combat_play" and s.get("round") != last_round:
            last_round = s.get("round")
            foes = "<br>".join(f"&nbsp;&nbsp;{html.escape(x.get('name', '?'))} HP {x.get('hp')}/{x.get('max_hp')}"
                               + (f" 방어 {x['block']}" if x.get("block") else "")
                               + f" · 의도: {intents(x)}{html.escape(powers(x))}"
                               for x in s.get("enemies") or [] if (x.get("hp") or 0) > 0)
            hand = ", ".join(c.get("name", "?") + ("+" if c.get("upgraded") else "") for c in s.get("hand") or [])
            out.append(f"<li class=round><b>라운드 {last_round}</b> · 내 HP {p.get('hp')}/{p.get('max_hp')}"
                       f" 방어 {p.get('block') or 0} 에너지 {s.get('energy')}{html.escape(powers(p))}<br>{foes}"
                       f"<br>&nbsp;&nbsp;손패: {html.escape(hand)}</li>")
        elif note and d != last_dec and d != "combat_play":
            opts = {"card_reward": lambda: "보상 카드: " + ", ".join(c.get("name", "?") for c in s.get("cards") or []),
                    "event_choice": lambda: f"이벤트 {s.get('event_name')}: "
                                            + " / ".join(o.get("title") or "?" for o in s.get("options") or []),
                    "map_select": lambda: "갈 곳: " + ", ".join(ROOM.get(c.get("type"), c.get("type")) for c in s.get("choices") or []),
                    }.get(d)
            if opts:
                out.append(f"<li class=ctx>{html.escape(opts())}</li>")
        if note:
            out.append(f"<li>{note}</li>")
        last_dec = d
        _, _, term, trunc, info = env.step(action)
        if term or trunc:
            fs = env._state or {}
            fp = fs.get("player") or p
            end = "승리 🏆" if info.get("player_won") else ("시간 초과" if trunc else "사망")
            out.append(f"</ul></details><h2>결과: {end} — {info.get('floor')}층, HP {fp.get('hp')}</h2>"
                       f"<p class=deck>최종 덱: {html.escape(deck_text(fp))}</p>")
            return out, info


PAGE = """<!DOCTYPE html><html lang=ko><meta charset=utf-8><title>{title}</title><style>
body{{font:14px/1.5 system-ui,sans-serif;max-width:1000px;margin:20px auto;padding:0 12px}}
summary{{cursor:pointer;padding:4px;background:#eef}} ul{{margin:4px 0 10px}} li{{margin:2px 0}}
.round{{list-style:none;background:#f7f7f7;padding:4px;margin-top:6px}} .p{{color:#06c}} .alt{{color:#888;font-size:12px}}
.ctx{{list-style:none;color:#555}} .deck{{list-style:none;color:#363;font-size:13px}}</style>
<h1>{title}</h1><p>모델: {ckpt} · 승천 {asc} · 아이언클래드 · %는 모델이 그 행동을 고른 확률</p>{body}</html>"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--seed", nargs="*", default=[])
    p.add_argument("--eval", help="eval JSON to take seeds from (with --won or --floor)")
    p.add_argument("--won", action="store_true", help="every won seed of --eval")
    p.add_argument("--floor", type=int, help="every seed of --eval that ended on this floor")
    p.add_argument("--ascension", type=int, default=10)
    p.add_argument("--out-dir", default="results/logs")
    a = p.parse_args()
    seeds = list(a.seed)
    if a.eval:
        rs = json.load(open(a.eval, encoding="utf-8"))["results"]
        seeds += [r["seed"] for r in rs if (a.won and r["won"]) or (a.floor is not None and r["floor"] == a.floor)]
    if not seeds:
        p.error("no seeds: give --seed or --eval with --won / --floor")
    logging.disable(logging.WARNING)
    from sts2_env.game.env import STS2GameEnv
    torch.set_num_threads(1)  # as the eval workers: other thread counts round differently and can flip a close choice
    model = load(a.ckpt).eval()
    env = STS2GameEnv(character_id="Ironclad", ascension_level=a.ascension, max_acts=3)
    os.makedirs(a.out_dir, exist_ok=True)
    tag = os.path.splitext(os.path.basename(a.ckpt))[0]
    for seed in seeds:
        body, info = replay(model, env, seed)
        title = f"시드 {seed} — {'승리' if info.get('player_won') else '사망'} {info.get('floor')}층"
        path = os.path.join(a.out_dir, f"{tag}_seed{seed}.html")
        with open(path, "w", encoding="utf-8") as f:
            f.write(PAGE.format(title=title, ckpt=html.escape(a.ckpt), asc=a.ascension, body="\n".join(body)))
        print(f"{seed}: {'win' if info.get('player_won') else 'loss'} floor {info.get('floor')} -> {os.path.abspath(path)}")
    env.close()


if __name__ == "__main__":
    main()
