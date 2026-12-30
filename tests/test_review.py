"""The tutor without the engine: a record is read right, and planted mistakes, and only those, are found."""
import json
import os
import random
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts"), ROOT]
from habits import habits, weak_spots, where  # noqa: E402
from review import fights, history, page, playable, recorded, review, rewards, verdict  # noqa: E402

with open(os.path.join(ROOT, "examples", "rupture.run"), encoding="utf-8") as f:
    RUN = json.load(f)


def test_the_last_state_is_the_final_deck():
    player, last = RUN["players"][0], history(RUN)[-1]
    cards = lambda deck: Counter((c["id"], c.get("current_upgrade_level") or 0) for c in deck)
    assert cards(last["deck"]) == cards(player["deck"])
    assert Counter(r["id"] for r in last["relics"]) == Counter(r["id"] for r in player["relics"])
    assert sorted(last["potions"]) == sorted(p["id"] for p in player["potions"])


def test_a_run_that_lies_in_two_places_comes_once(tmp_path):
    for place, names in (("game", "12"), ("cloud", "23")):
        (tmp_path / place).mkdir()
        for n in names:
            (tmp_path / place / f"{n}.run").write_text(json.dumps(RUN), encoding="utf-8")
    found = [os.path.relpath(p, tmp_path) for p, _ in recorded([str(tmp_path / "game"), str(tmp_path / "cloud")])]
    assert found == [os.path.join("cloud", "3.run"), os.path.join("game", "2.run"), os.path.join("game", "1.run")]


def test_weak_spots():
    fs = [f["next"] for f in fights(history(RUN))]
    rows = weak_spots([("", False, history(RUN))] * 2, lambda jobs: ({"id": j["id"], "err": None, "hp": j["at"]["hp"]} for j in jobs), tries=2)  # an agent that loses no HP
    assert sum(o["met"] for o in rows) == 2 * len(fs) and all(o["agent"] == 0 and o["lost"] * o["met"] == o["more"] for o in rows)
    assert sum(o["died"] for o in rows) == 2 * sum(f["hp"] == 0 for f in fs)


def test_where():
    states = history(RUN)
    left = {s["floor"]: 12 - s["floor"] // 5 for s in states}  # an agent that wins 12, 11, 10 ... of 12 runs from there on
    rooms = where([("", False, states)] * 2, lambda jobs: ({"id": j["id"], "err": None, "won": {0: j["k"] < left[j["at"]["floor"]]}} for j in jobs))
    assert rooms[0]["room"] == "start" and rooms[0]["change"] == 100 and abs(sum(o["change"] for o in rooms)) < 1e-9
    last = states[-1]["rooms"][0]
    assert min(rooms, key=lambda o: o["change"])["room"] == last  # the run was lost there


def test_habits():
    luck = random.Random(1)  # Anger costs 20 points whenever it is taken, Bludgeon nothing; the network would have taken Offering each time
    row = lambda i, card, cost: {"run": str(i % 9), "key": None, "has": False, "cards": [card, "OFFERING"], "mine": 0, "goal": 1, "with": {},
                                 "won": {"0": [luck.random() < 0.6 - cost for _ in range(50)], "1": [luck.random() < 0.6 for _ in range(50)]}}
    h = habits([row(i, "ANGER", 0.2) for i in range(20)] + [row(i, "BLUDGEON", 0.0) for i in range(20)])
    assert [x[0] for x in h["taken"]] == ["ANGER"] and abs(h["taken"][0][2] - 20) < 8 and [x[0] for x in h["passed"]] == ["OFFERING"]
    h = habits([row(i, card, 0.0) for i in range(12) for card in ("ANGER", "BLUDGEON", "CLASH", "CLEAVE", "HAVOC")])
    assert not h["taken"] and not h["passed"]  # no weak spots, none listed


def agent(card=None, fight=None, broken=(), held=1.0, dies=0.0):
    """An agent that wins 60%, 15 points less behind the card taken on floor *card*, and that keeps 20 HP more in the fight on floor *fight*.
    The engine fails on the floors *broken*; the key card is in the share *held* of the final decks. It loses the share *dies* of the fights that ended the run."""
    def play(jobs):
        for j in jobs:
            at, luck = j["at"], random.Random(f"{j['at']['floor']}|{j['k']}")
            out = {"id": j.get("id"), "floor": at["floor"], "k": j["k"], "fight": j["ways"] is None, "err": "broken" if at["floor"] in broken else None, "won": {}, "with": {}, "value": {}}
            if out["fight"]:
                out.update(hp=min(at["max_hp"], at["next"]["hp"] + 20 * (at["floor"] == fight)) or 30 * (luck.random() >= dies), potions=[])
            for i, way in (j["ways"] or {}).items():
                bad = at["floor"] == card and i == at["picked"] if "picked" in at else j["k"] >= 200_000 and i == 0
                out["won"][i], out["with"][i], out["value"][i] = way is not None and luck.random() < 0.6 - 0.15 * bool(bad), luck.random() < held, 0.0
            if j.get("ask"):
                out["p"] = [1 / len(j["ways"])] * len(j["ways"])
            yield out
    return play


def test_planted_mistakes_are_found():
    states = history(RUN)
    rs, fs = rewards(states), [f for f in fights(states) if f["next"]["hp"]]
    card, fight = rs[len(rs) // 2]["floor"], fs[len(fs) // 2]["floor"]
    res = review(RUN, "RUPTURE", agent(card, fight), first=60, again=900, say=lambda s: None)
    found = {o["floor"] for o in res["choices"] + res["fights"] if verdict(o) == "costly"}
    assert found == {card, fight} | ({len(states)} if not RUN["win"] else set())
    assert "Key card Rupture, " in page(res) and f"Floor {card}<" in page(res)


def test_floors_the_engine_cannot_play_are_left_out():
    states = history(RUN)
    broken = {rewards(states)[3]["floor"], fights(states)[5]["floor"], len(states) - 1}
    res = review(RUN, "RUPTURE", agent(broken=broken), first=20, again=90, say=lambda s: None)
    assert res["errors"] >= 20 * len(broken) and not broken & {o["floor"] for o in res["choices"] + res["fights"]}
    assert res["fights"][-1]["floor"] == len(states) and res["fights"][-1]["gap"] and "Key card Rupture, " in page(res)


def test_the_last_fight_costs_wins_with_the_key_card():
    lost = lambda card, held: review(RUN, card, agent(held=held), first=60, again=9000, say=lambda s: None)["fights"][-1]
    for card, held, cost in (("BASH", 1.0, 0.6), ("BASH", 0.5, 0.3), ("RUPTURE", 0.5, 0.6)):  # the deck holds Bash and never got its Rupture: there any win counts
        assert abs(lost(card, held)["gap"][0] - cost) < 0.1


def test_a_fight_that_the_agent_often_loses_is_no_mistake():
    for dies, what, said in ((0.0, "costly", "100% of its 60 tries"), (0.5, "luck", "bad luck is a likelier reason")):
        res = review(RUN, "RUPTURE", agent(dies=dies), first=60, again=900, say=lambda s: None)
        assert verdict(res["fights"][-1]) == what and said in page(res) and ("more fights did too" in page(res)) == (what == "luck")


def test_cards_the_game_no_longer_has():
    states = history(RUN)
    playable(states, lambda c: c["id"] != "CARD.BASH")
    assert not any(c["id"] == "CARD.BASH" for s in states for x in (s, s["front"] or {}) for c in x.get("deck", ()))
