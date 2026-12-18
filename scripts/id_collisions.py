"""How many ids share a row of the id embedding: entities.hid over the game's own id lists.

    python scripts/id_collisions.py            (from the repository root; reads ../sts2-cli/localization_eng)

2026-12-18: 78 of 624 cards share a row with another card (e.g. DEFEND_IRONCLAD = SHOCKWAVE)."""
import json, re, sys, collections, zlib
sys.path.insert(0, ".")
from sts2_env.game.entities import hid, VOCAB
L = "../sts2-cli/localization_eng/"
def entries(f, suffix=".title"):
    d = json.load(open(L + f, encoding="utf-8"))
    return sorted({k[:-len(suffix)] for k in d if k.endswith(suffix)})
groups = {
    "card": ["CARD." + e for e in entries("cards.json")],
    "relic": ["RELIC." + e for e in entries("relics.json")],
    "potion": ["POTION." + e for e in entries("potions.json")],
}
names = lambda f, suffix=".title": sorted({v for k, v in json.load(open(L + f, encoding="utf-8")).items() if k.endswith(suffix)})
groups["power"] = ["power:" + n for n in names("powers.json")]
groups["monster"] = ["monster:" + n for n in names("monsters.json", ".name")]
allk = [(g, k) for g, ks in groups.items() for k in ks]
print({g: len(ks) for g, ks in groups.items()}, "total", len(allk), "buckets", VOCAB - 1)
by = collections.defaultdict(list)
for g, k in allk: by[hid(k)].append((g, k))
tot_coll = sum(len(v) for v in by.values() if len(v) > 1)
print(f"keys sharing a bucket with any other key: {tot_coll}/{len(allk)} = {tot_coll/len(allk):.1%}")
for g in groups:
    same = collections.defaultdict(list)
    for k in groups[g]: same[hid(k)].append(k)
    c = [v for v in same.values() if len(v) > 1]
    n = sum(len(v) for v in c)
    print(f"  within {g}: {n}/{len(groups[g])} = {n/len(groups[g]):.1%} keys collide ({len(c)} buckets)")
# Ironclad pool
src = open("sts2_env/cards/ironclad.py", encoding="utf-8").read() + open("sts2_env/cards/ironclad_basic.py", encoding="utf-8").read()
iron = set(re.findall(r'CardId\.([A-Z_0-9]+)', src))
card_entries = {k[5:] for k in groups["card"]}
iron &= card_entries
print("ironclad cards found:", len(iron))
same = collections.defaultdict(list)
for k in groups["card"]: same[hid(k)].append(k[5:])
hits = [(v) for v in same.values() if len(v) > 1 and any(x in iron for x in v)]
print("card-card collisions touching an Ironclad card:", len(hits))
for v in hits: print("   ", " = ".join(("*" if x in iron else "") + x for x in v))
