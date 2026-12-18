"""Play habits on the same 300 dev seeds: AlphaDefect's released Ironclad network (game v0.115.0, records in
results/eval/compare_v115/) against one of our style files (battle_log.py --style).

    python scripts/compare_habits.py results/eval/style_ppo_<steps>_dev300.json
"""
import json, sys, statistics as st
from collections import Counter
ad = [json.loads(l) for l in open("results/eval/compare_v115/alphadefect_ironclad_ema_v24782_v115_dev300.jsonl", encoding="utf-8")]
ours = json.load(open(sys.argv[1]))["runs"]
m = lambda xs: sum(xs) / max(len(xs), 1)
def ch(r, key): return sum(v for k, v in r["choices"].items() if k.startswith(key))
print(f"AlphaDefect: n={len(ad)} win {m([r['win'] for r in ad]):.1%} floor {m([r['floor'] for r in ad]):.2f}")
print(f"ours:        n={len(ours)} win {m([r['won'] for r in ours]):.1%} floor {m([r['floor'] for r in ours]):.2f}")
# --- AlphaDefect
A = {}
picks = sum(ch(r, "CARD_REWARD:PICK_CARD_REWARD") for r in ad); skips = sum(ch(r, "CARD_REWARD:CARD_REWARD_ALT:ALT:SKIP") for r in ad)
A["card reward screens / run"] = (picks + skips) / len(ad)
A["skip rate"] = skips / (picks + skips)
A["removals / run"] = m([ch(r, "SHOP:BUY:SHOP:CARD_REMOVAL") for r in ad])
A["shops visited / run"] = m([ch(r, "MAP:MAP_MOVE:MAPNODE:Shop") for r in ad])
A["shop cards bought / run"] = m([ch(r, "SHOP:BUY:CARD") for r in ad])
A["shop relics bought / run"] = m([ch(r, "SHOP:BUY:RELIC") for r in ad])
A["shop potions bought / run"] = m([ch(r, "SHOP:BUY:POTION") for r in ad])
A["rest: smith / run"] = m([ch(r, "REST_SITE:REST_OPTION:REST:SMITH") for r in ad])
A["rest: heal / run"] = m([ch(r, "REST_SITE:REST_OPTION:REST:HEAL") for r in ad])
sm, he = sum(ch(r, "REST_SITE:REST_OPTION:REST:SMITH") for r in ad), sum(ch(r, "REST_SITE:REST_OPTION:REST:HEAL") for r in ad)
A["smith share of rests"] = sm / max(sm + he, 1)
for act in range(3):
    reached = [r for r in ad if any(c["act"] == act for c in r["combats"])]
    A[f"elites in act {act+1} (runs that entered it)"] = m([sum(c["room"] == "Elite" and c["act"] == act for c in r["combats"]) for r in reached])
    bosses = [next(c for c in r["combats"] if c["room"] == "Boss" and c["act"] == act) for r in ad if any(c["room"] == "Boss" and c["act"] == act for c in r["combats"])]
    A[f"act {act+1} boss: n / deck / upgrades / hp% / potions"] = (len(bosses), round(m([c["deck"] for c in bosses]), 1), round(m([c["upgrades"] for c in bosses]), 1),
                                                    round(100 * m([c["hp"] / c["max_hp"] for c in bosses])), round(m([c["potions"] for c in bosses]), 2))
A["potions used / run (USE_POTION, any screen)"] = m([sum(v for k, v in r["choices"].items() if "USE_POTION" in k) for r in ad])
print("\n--- AlphaDefect")
for k, v in A.items(): print(f"{k:48s} {v if isinstance(v, tuple) else round(v, 3)}")
# --- ours
O = {}
rw = [x for r in ours for x in r["rewards"]]
O["card reward screens / run"] = len(rw) / len(ours)
O["skip rate"] = m([x[1] for x in rw])
O["removals / run"] = m([r["removes"] for r in ours])
sh = [x for r in ours for x in r["shops"]]
O["shop decisions with removal affordable (share)"] = m([x[0] for x in sh])
aff = [x[2] for x in sh if x[0] and x[1]]
O["removal prob when offered: mean / median / share>1%"] = (round(m(aff), 4), round(st.median(aff), 6) if aff else None, round(m([p > 0.01 for p in aff]), 3))
def act_of(f): return 0 if f <= 17 else (1 if f <= 33 else 2)
for act in range(3):
    reached = [r for r in ours if any(act_of(c["floor"]) == act for c in r["combats"])]
    O[f"elites in act {act+1} (runs that entered it)"] = m([sum(c["room"] == "Elite" and act_of(c["floor"]) == act for c in r["combats"]) for r in reached])
for i in range(2):
    dk = [r["decks"][i] for r in ours if len(r["decks"]) > i]
    bs = [next((c for c in r["combats"] if c["room"] == "Boss" and act_of(c["floor"]) == i), None) for r in ours if len(r["decks"]) > i]
    bs = [c for c in bs if c]
    O[f"act {i+1} boss: n / deck / upgrades / hp%"] = (len(dk), round(m([len(d["deck"]) for d in dk]), 1), round(m([sum(c.endswith("+") for c in d["deck"]) for d in dk]), 1),
                                                    round(100 * m([c["hp0"] / c["max_hp"] for c in bs])))
    O[f"act {i+1} boss: basic Strike/Defend left"] = round(m([sum(c.rstrip("+") in ("CARD.STRIKE_IRONCLAD", "CARD.DEFEND_IRONCLAD") for c in d["deck"]) for d in dk]), 2)
sp = [x[2] for x in rw]
O["skip prob: mean / median / share<1%"] = (round(m(sp), 3), round(st.median(sp), 4), round(m([p < 0.01 for p in sp]), 3))
print("\n--- ours")
for k, v in O.items(): print(f"{k:48s} {v if isinstance(v, tuple) else round(v, 3)}")
