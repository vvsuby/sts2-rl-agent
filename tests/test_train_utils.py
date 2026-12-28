import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import train_entity  # noqa: E402
from train_entity import adapt_lr  # noqa: E402


def test_adapt_lr_moves_toward_target_and_is_bounded():
    assert adapt_lr(1e-4, kl=0.04, target=0.01) < 1e-4  # policy moved too far: smaller steps
    assert adapt_lr(1e-4, kl=0.0025, target=0.01) > 1e-4  # too timid: larger steps
    assert adapt_lr(1e-4, kl=0.01, target=0.01) == 1e-4
    assert adapt_lr(1e-4, kl=1e6, target=0.01) == 1e-4 / 1.5  # at most 1.5x per update
    assert adapt_lr(1e-4, kl=0.0, target=0.01, hi=1.2e-4) == 1.2e-4


def test_swap_waits_for_a_reader_and_gives_up_without_raising(tmp_path, monkeypatch):
    tmp, path = tmp_path / "a.json.1.tmp", tmp_path / "a.json"
    tmp.write_text("new")
    path.write_text("old")
    real, calls = os.replace, []

    def busy(a, b):  # Windows: a worker has the file open for the first two tries
        calls.append(a)
        if len(calls) < 3:
            raise PermissionError
        real(a, b)
    monkeypatch.setattr(train_entity.time, "sleep", lambda s: None)
    monkeypatch.setattr(train_entity.os, "replace", busy)
    train_entity.swap(str(tmp), str(path))
    assert path.read_text() == "new" and not tmp.exists() and len(calls) == 3

    def held(a, b):
        raise PermissionError
    tmp.write_text("newer")
    monkeypatch.setattr(train_entity.os, "replace", held)
    train_entity.swap(str(tmp), str(path))  # never free: the old file stays and the trainer goes on
    assert path.read_text() == "new" and not tmp.exists()


def test_old_runs_leave_memory_but_stay_counted(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS

    import torch
    monkeypatch.setattr(train_entity, "KEEP_EPISODES", 500)
    monkeypatch.setattr(train_entity, "resources", lambda: {"free_gb": 9.0})
    model = torch.nn.Linear(1, 1)
    model.config = {}
    a = NS(out=str(tmp_path / "r"), resume=False, seed=0, steps=1e9, save_every=10 ** 6, acts=3, min_free_gb=3.0)
    run, col, counted = train_entity.Run(a, model, torch.optim.Adam(model.parameters()), "ppo"), NS(episodes=[]), 0
    seen, run.t0 = 0, run.t0 - 1
    for upd in range(8):  # as ppo() does: the curriculum reads what came since the last update, then end_update
        col.episodes += [{"player_won": upd == 7, "floor": i} for i in range(130)]
        counted += len(col.episodes[seen:])
        assert run.end_update(10, col)
        seen = len(col.episodes)
    run.close()
    row = __import__("json").loads((tmp_path / "r" / "log.jsonl").read_text().splitlines()[-1])
    assert len(col.episodes) == 500 and row["episodes"] == 8 * 130 == counted  # none lost, none counted twice
    assert row["win"] == 130 / 200  # the averages look at the newest 200


def test_a_resumed_run_takes_the_rate_it_is_given(tmp_path):
    """... and with --kl-target, which steers it, the one it had: also from a checkpoint older than the newest KEEP_ALIVE option."""
    from types import SimpleNamespace as NS

    import torch
    from sts2_env.game.entity_model import EntityPolicy
    model = EntityPolicy(d=32, layers=2, heads=2)
    old = torch.optim.Adam(model.parameters(), lr=3e-4)
    state = {k: v[:-1] if k == "alive_bias" else v for k, v in model.state_dict().items()}
    torch.save({"state": state, "opt": old.state_dict(), "meta": {}}, tmp_path / "last.pt")
    for target, lr in ((0.0, 1e-4), (0.006, 3e-4)):
        a = NS(out=str(tmp_path), resume=True, seed=0, kl_target=target)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        train_entity.Run(a, model, opt, "ppo").close()
        assert opt.param_groups[0]["lr"] == lr


def test_health_sees_silent_units_and_a_moved_policy():
    import copy
    import json
    from pathlib import Path

    import torch
    from sts2_env.game.entities import encode_entities
    from sts2_env.game.entity_model import EntityPolicy
    from sts2_env.game.env import legal_actions
    states = json.loads((Path(__file__).parent / "fixtures" / "game_states.json").read_text(encoding="utf-8")).values()
    data = train_entity.flat([encode_entities(s, legal_actions(s)) for s in states if legal_actions(s)], "cpu")
    torch.manual_seed(0)
    model = EntityPolicy(d=32, layers=2, heads=2)
    start = copy.deepcopy(model).eval()
    h = train_entity.health(model, data, start)
    assert h["dorm_l0"] < 0.5 and h["kl_start"] < 1e-6 and h["same_start"] == 1.0 and 1 <= h["srank"] <= 32
    with torch.no_grad():
        model.enc.layers[1].linear1.bias[:96] = -1e6  # 96 of 128 units of layer 1 never fire again
        model.score[0].weight.mul_(-3)
    h2 = train_entity.health(model, data, start)
    assert h2["dorm_l1"] >= 0.75 > h["dorm_l1"] and h2["dorm_l0"] == h["dorm_l0"] and h2["kl_start"] > 1e-4
    assert all(v == v for v in h2.values())  # no NaN: a place without decisions is left out


def test_teaching_phases_and_the_fading_anchor():
    from types import SimpleNamespace as NS
    a = NS(teach=100, anchor_coef=0.1, anchor_decay=200, lr=5e-5, teach_lr=3e-4)
    phase = train_entity.teach_phase
    assert [phase(a, s) for s in (0, 49, 50, 99, 100, 10 ** 9)] == [1, 1, 2, 2, 0, 0]  # teacher plays, pupil plays, PPO
    assert phase(NS(), 0) == 0  # a run without --teach
    assert [phase(NS(teach=100, init="a.pt"), s) for s in (0, 99, 100)] == [2, 2, 0]  # one that has learned before plays itself
    coef = train_entity.anchor_coef
    assert coef(a, 0) == coef(a, 99) == 1.0  # imitation only
    assert [round(coef(a, s), 6) for s in (100, 200, 300, 10 ** 9)] == [0.1, 0.05, 0.0, 0.0]
    assert coef(NS(anchor_coef=0.03), 10 ** 9) == 0.03  # without --anchor-decay it holds, as before


def test_a_new_network_learns_the_teachers_play():
    import json
    from pathlib import Path
    from types import SimpleNamespace as NS

    import numpy as np
    import torch
    from sts2_env.game.entities import encode_entities
    from sts2_env.game.entity_model import EntityPolicy
    from sts2_env.game.env import legal_actions
    states = json.loads((Path(__file__).parent / "fixtures" / "game_states.json").read_text(encoding="utf-8")).values()
    data = [{"obs": encode_entities(s, legal_actions(s)), "k": 0, "logp": -9.0, "adv": float(i % 3), "ret": 1.5, "boss": 1.0}
            for i, s in enumerate(states) if legal_actions(s)] * 4
    torch.manual_seed(0)
    np.random.seed(0)
    teacher = EntityPolicy(d=32, layers=1, heads=2).eval()
    with torch.no_grad():
        teacher.score[2].weight.mul_(20)  # a teacher with opinions
        teacher.alive_bias[1:] = 5.0      # offsets included: the pupil learns what the teacher plays
        teacher.value[-1].bias.fill_(-2.0)
        teacher.value_ooc[-1].bias.fill_(-2.0)
    pupil = EntityPolicy(d=32, layers=1, heads=2)
    opt = torch.optim.AdamW(pupil.parameters(), lr=3e-3, weight_decay=0.0)
    a = NS(epochs=1, teach_epochs=30, minibatch=64, clip=0.2, vf_coef=0.5, ent_coef=0.01, ent_coef_ooc=0.02, aux_boss=0.1,
           anchor_combat=True, kl_stop=0.02, explore_eps=0.0, teach=100, anchor_coef=0.1, anchor_decay=200)
    b = train_entity.collate([t["obs"] for t in data])
    first = train_entity._ppo_update(pupil, opt, data, a, "cpu", teacher, steps=0)
    with torch.no_grad():  # while the teacher plays: its opinion of a place, not the few outcomes (1.5) seen so far
        assert (pupil.eval()(b)[1] - teacher(b)[1]).abs().mean() < 0.5
    second = train_entity._ppo_update(pupil, opt, data, a, "cpu", teacher, steps=50)
    with torch.no_grad():  # while the pupil plays: what its own runs earned
        assert (pupil.eval()(b)[1] - 1.5).abs().mean() < 0.5
    assert first["steps_taken"] >= 30  # --kl-stop does not end imitation (the acting policy is the teacher)
    assert second["kl_anchor"] < 0.3 * first["kl_anchor"] and second["vf"] < 0.5 * first["vf"]
    assert second["same_anchor"] > 0.8
    ppo = train_entity._ppo_update(pupil, opt, data, a, "cpu", teacher, steps=400)
    assert "kl_anchor" not in ppo  # faded out: the teacher is not even asked


def test_imitation_leaves_an_option_under_the_floor_where_the_teacher_has_it():
    """--teach with --keep: a pupil that is its teacher has nothing to learn, though the floor plays an option the teacher hardly ever takes.
    Held against the raised probabilities, the option's own score was pushed down without end, the others' up (p12_copy, 12-23)."""
    import copy, json
    from pathlib import Path
    from types import SimpleNamespace as NS

    import torch
    from sts2_env.game.entities import encode_entities
    from sts2_env.game.entity_model import EntityPolicy, raised
    from sts2_env.game.env import legal_actions
    shop = json.loads((Path(__file__).parent / "fixtures" / "game_states.json").read_text(encoding="utf-8"))["shop"]
    data = [{"obs": encode_entities(shop, legal_actions(shop)), "k": 0, "logp": -1.0, "adv": 0.0, "ret": 0.0, "ooc": True}] * 8
    torch.manual_seed(0)
    teacher = EntityPolicy(d=32, layers=1, heads=2).eval()
    teacher.alive_bias[1:] = -9.0  # it hardly ever removes a card
    b = train_entity.collate([data[0]["obs"]])
    assert raised(teacher(b)[0], b["cand_flag"], 0.05)[1].any()
    pupil = copy.deepcopy(teacher)
    a = NS(epochs=1, teach_epochs=5, minibatch=8, clip=0.2, vf_coef=0.0, ent_coef=0.0, keep=0.05, teach=100, anchor_coef=0.5, init="a.pt")
    r = train_entity._ppo_update(pupil, torch.optim.SGD(pupil.parameters(), lr=1.0), data, a, "cpu", teacher, steps=0)
    assert abs(r["kl_anchor"]) < 1e-5
    assert all(torch.allclose(x, y, atol=1e-5) for x, y in zip(pupil.parameters(), teacher.parameters()))


def test_prior_holds_the_choices_near_the_teachers_where_nothing_is_learned():
    """--prior: without an advantage to learn from, a copy of the teacher stays as it is (the entropy bonus flattens it), and another network comes
    nearer to it. Card removal, which the teacher hardly ever takes and --keep holds open, is not held against the network."""
    import copy, json
    from pathlib import Path
    from types import SimpleNamespace as NS

    import torch
    from sts2_env.game.entities import encode_entities
    from sts2_env.game.entity_model import EntityPolicy
    from sts2_env.game.env import legal_actions
    shop = json.loads((Path(__file__).parent / "fixtures" / "game_states.json").read_text(encoding="utf-8"))["shop"]
    data = [{"obs": encode_entities(shop, legal_actions(shop)), "k": 0, "logp": -1.0, "adv": 0.0, "ret": 0.0, "ooc": True}] * 8
    torch.manual_seed(0)
    teacher = EntityPolicy(d=32, layers=1, heads=2).eval()
    with torch.no_grad():
        teacher.score[2].weight.mul_(20)
    teacher.alive_bias[1:] = -9.0
    a = NS(epochs=1, minibatch=8, clip=0.2, vf_coef=0.0, ent_coef=1.0, keep=0.05, prior=True, anchor_coef=0.0, init="a.pt")
    copied = copy.deepcopy(teacher)
    copied.alive_bias[1:] = 0.0  # it removes cards
    r = train_entity._ppo_update(copied, torch.optim.SGD(copied.parameters(), lr=0.1), data, a, "cpu", teacher)
    assert abs(r["kl_prior"]) < 1e-5 and r["ent"] > 0.05
    assert all(torch.allclose(x, y, atol=1e-5) for x, y in zip(copied.parameters(), teacher.parameters()))
    other = EntityPolicy(d=32, layers=1, heads=2)
    opt = torch.optim.Adam(other.parameters(), lr=3e-3)
    kl = [train_entity._ppo_update(other, opt, data, a, "cpu", teacher)["kl_prior"] for _ in range(40)]
    assert kl[-1] < 0.2 * kl[0]
    a.prior = False
    r = train_entity._ppo_update(copied, torch.optim.SGD(copied.parameters(), lr=0.1), data, a, "cpu", teacher)
    assert "kl_prior" not in r and not all(torch.allclose(x, y, atol=1e-5) for x, y in zip(copied.parameters(), teacher.parameters()))


def test_the_log_says_how_much_of_the_returns_the_critic_foresaw():
    import json
    from pathlib import Path
    from types import SimpleNamespace as NS

    import torch
    from sts2_env.game.entities import encode_entities
    from sts2_env.game.entity_model import EntityPolicy
    from sts2_env.game.env import legal_actions
    shop = json.loads((Path(__file__).parent / "fixtures" / "game_states.json").read_text(encoding="utf-8"))["shop"]
    e = encode_entities(shop, legal_actions(shop))
    # return = value + advantage; fights: the critic always said 0, the rest: it was right each time but for one half of it
    data = [{"obs": e, "k": 0, "logp": -1.0, "ooc": ooc, "ret": r, "adv": r if not ooc else r / 2}
            for ooc in (False, True) for r in (-2.0, 1.0, 3.0)]
    model = EntityPolicy(d=32, layers=1, heads=2)
    a = NS(epochs=1, minibatch=8, clip=0.2, vf_coef=0.5, ent_coef=0.0)
    r = train_entity._ppo_update(model, torch.optim.AdamW(model.parameters(), lr=0.0), data, a, "cpu", None)
    assert abs(r["ev_combat"]) < 1e-5 and abs(r["ev_ooc"] - 0.75) < 1e-5


def test_half_precision_steps_use_the_weights_they_just_moved():
    """autocast keeps the bf16 copies of the weights until its block ends, and ppo() runs a whole update in one block:
    from 12-11 to 12-22 every step of an update after the first was computed with the weights from before the update."""
    import torch
    seen = []
    for ctx in (__import__("contextlib").nullcontext(), train_entity.half_precision("cpu")):
        torch.manual_seed(0)
        net, x = torch.nn.Linear(4, 1), torch.ones(8, 4)
        opt = torch.optim.SGD(net.parameters(), lr=0.05)
        with ctx:
            for _ in range(5):
                y = net(x)
                opt.zero_grad()
                (y.float() - 5).pow(2).mean().backward()
                opt.step()
        seen.append(y.float().mean().item())
    assert abs(seen[0] - seen[1]) < 0.05 and abs(seen[1] - 5) < 0.6


def test_long_run_adds_what_the_credit_misses_of_the_rest_of_the_run():
    """An Elite costs 0.1 at once and pays 0.2 when the run ends; the critic (0 everywhere) and a short credit see only the cost."""
    from sts2_env.game.rollout_worker import OPTION, OPTIONS
    rng = np.random.default_rng(0)
    elite, other = OPTION["map Elite"], OPTION["map Monster"]

    def play(n_runs):
        steps = []
        for _ in range(n_runs):
            took = rng.random(20) < 0.5
            for t, x in enumerate(took):
                u = np.zeros(len(OPTIONS), np.float32)
                u[elite], u[other] = x - 0.5, 0.5 - x
                steps.append({"u": u, "where": t // 8, "hp": 0.6, "value": 0.0, "combat": False, "act": t // 8, "done": t == 19,
                              "reward": -0.1 * x + (t == 19) * (0.2 * took.sum() + rng.normal())})
        return steps

    def credited(steps, later):
        for t in range(0, len(steps), 130):  # cuts in the middle of runs
            part = {7: steps[t:t + 130]}
            train_entity._gae_two_chains(part, {7: 0.0}, 1.0, 0.5, 0.5)
            if later:
                later.add(part)
        x, a = np.array([t["u"][elite] for t in steps]), np.array([t["adv"] for t in steps])
        return (x * a).sum() / (x * x).sum()  # an Elite against the other path

    state = {}
    later = train_entity.LongRun(state, 1e5)
    assert credited(play(300), None) == pytest.approx(-0.07, abs=0.06)
    credited(play(4000), later)
    assert credited(play(300), later) == pytest.approx(0.1, abs=0.06)
    assert float(state["long_run"]["n"]) == pytest.approx(4300, rel=0.03)
    whole, cut = train_entity.LongRun({}, 1e5), train_entity.LongRun({}, 1e5)
    steps = play(10)
    for t in steps:
        t["adv"] = 0.0
    whole.add({0: [dict(t) for t in steps]})
    for t in range(0, len(steps), 33):
        cut.add({0: [dict(t) for t in steps[t:t + 33]]})
        cut.add({0: []})  # a worker in one long step hands over nothing
    assert np.allclose(whole.s["xy"], cut.s["xy"]) and np.allclose(whole.s["xx"], cut.s["xx"])


def test_every_option_of_a_state_has_a_kind():
    import json
    from pathlib import Path
    from sts2_env.game.env import legal_actions
    from sts2_env.game.rollout_worker import OPTIONS, against, option_kinds
    states = json.loads((Path(__file__).parent / "fixtures" / "game_states.json").read_text(encoding="utf-8"))
    names = {k: {OPTIONS[i] for i in option_kinds(s, list(legal_actions(s).values()), k.startswith("combat"))} for k, s in states.items()}
    assert {"map Monster"} <= names["map_select"] and {"rest HEAL", "rest SMITH"} <= names["rest_site"] and "card skip" in names["card_reward"]
    assert {"shop leave_room", "shop remove_card", "shop buy_card"} <= names["shop"] and {"fight end_turn", "fight Attack"} <= names["combat_multi"]
    u = against(np.array([0, 1, 1]), np.log([0.5, 0.3, 0.2]), 2, np.zeros(3, int), 0.05)
    assert np.allclose(u[:3], [-0.5, 0.5, 0.0])

def test_stacked_muon_takes_the_steps_of_torchs():
    """The matrices of one shape in one stack: the same weights and the same state as torch.optim.Muon one by one."""
    import torch
    shapes, gen = [(16, 8), (8, 16), (16, 8), (12, 12)], torch.Generator().manual_seed(0)
    start = [torch.randn(s, generator=gen) for s in shapes]
    a, b = ([torch.nn.Parameter(x.clone()) for x in start] for _ in range(2))
    old = torch.optim.Muon(a, lr=1e-2, weight_decay=0.0, adjust_lr_fn="match_rms_adamw")
    new = train_entity.StackedMuon(b, lr=1e-2, weight_decay=0.0, adjust_lr_fn="match_rms_adamw")
    for _ in range(3):
        for p, q in zip(a, b):
            p.grad = torch.randn(p.shape, generator=gen)
            q.grad = p.grad.clone()
        old.step()
        new.step()
    for p, q, x in zip(a, b, start):
        assert (p - x).norm() > 0.01 and torch.allclose(p, q, atol=1e-4)
    new.load_state_dict(old.state_dict())


def _shop_and_fight():
    import json
    from pathlib import Path
    from sts2_env.game.entities import encode_entities
    from sts2_env.game.env import legal_actions
    out, states = [], json.loads((Path(__file__).parent / "fixtures" / "game_states.json").read_text(encoding="utf-8"))
    for name, outside in (("shop", True), ("combat_multi", False)):
        s = states[name]
        out.append((encode_entities(s, legal_actions(s)), outside))
    return out


def test_an_update_on_the_surprises_is_on_average_the_one_on_all_decisions(monkeypatch):
    """--learn-share: the largest surprises are always in, every decision has a chance, and each counts 1 / its chance: the mean of many such
    updates is the update on everything."""
    import torch
    import train_entity
    from types import SimpleNamespace
    from sts2_env.game.entity_model import SIZES, EntityPolicy, collate
    rng = np.random.default_rng(0)
    np.random.seed(0)
    adv, logp, miss = rng.standard_t(3, 4000), np.log(rng.uniform(0.05, 1, 4000)), rng.normal(size=4000)
    x, got = adv * (1 - np.exp(logp)), []
    for _ in range(200):
        ids, w = train_entity.draw_surprises(adv, logp, miss, 0.25)
        assert abs(len(ids) - 1000) <= 1 and len(set(ids)) == len(ids) and np.abs(x).argmax() in ids
        got.append((w * x[ids]).mean())
    assert abs(np.mean(got) - x.mean()) < 4 * np.std(got) / 200 ** 0.5 and np.std(got) < 0.5 * x.std() / 1000 ** 0.5  # half the noise of a blind quarter
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *a, **k: None)
    torch.manual_seed(0)
    first, moved = EntityPolicy(**SIZES["student"]), {}
    data = []
    for e, outside in _shop_and_fight():
        lp = torch.log_softmax(first(collate([e]))[0][0], -1).detach()
        for i in range(24):
            k = i % len(lp)
            data.append({"obs": e, "k": k, "logp": float(lp[k]), "ooc": outside, "adv": float(rng.standard_t(3)), "ret": float(rng.normal()), "value": 0.0})
    for share, times in ((1.0, 1), (0.5, 40)):
        steps = []
        for _ in range(times):
            model = EntityPolicy(**SIZES["student"])
            model.load_state_dict(first.state_dict())
            r = train_entity._ppo_update(model, torch.optim.SGD(model.parameters(), lr=1e-3), data, SimpleNamespace(
                epochs=1, minibatch=len(data), clip=0.2, vf_coef=0.5, ent_coef=0.02, learn_share=share), "cpu", None)
            assert r["steps_taken"] == 1
            steps.append(torch.cat([(p.detach() - q.detach()).flatten() for p, q in zip(model.parameters(), first.parameters())]))
        moved[share] = torch.stack(steps)
    whole, mean = moved[1.0][0], moved[0.5].mean(0)
    off = (moved[0.5] - whole).norm(dim=1).mean() / 40 ** 0.5  # what chance leaves of 40 draws
    assert (mean - whole).norm() < 1.5 * off and off < 0.3 * whole.norm()


def test_the_learner_reads_the_temperature_the_fights_were_played_at():
    """--fight-temp, --ooc-temp: the worker draws from softmax(scores / T); with the same T in the lesson nothing has moved before the first step."""
    import torch
    import train_entity
    from types import SimpleNamespace
    from sts2_env.game.entity_model import SIZES, EntityPolicy, collate
    from sts2_env.game.rollout_worker import choose, is_combat
    torch.manual_seed(0)
    model, rng, data = EntityPolicy(**SIZES["student"]), np.random.default_rng(0), []
    with torch.no_grad():
        for p in model.score[-1].parameters():
            p.mul_(30)  # choices worth sharpening
    for e, outside in _shop_and_fight():
        assert is_combat(e) == (not outside)
        logits = model(collate([e]))[0][0].detach().numpy()
        for _ in range(16):
            k, logp = choose(logits / (0.6 if is_combat(e) else 0.8), rng, flag=e["cand_flag"])
            data.append({"obs": e, "k": k, "logp": logp, "ooc": outside, "adv": float(rng.normal()), "ret": 0.0})
    still = torch.optim.AdamW(model.parameters(), lr=0.0)
    a = dict(epochs=1, minibatch=len(data), clip=0.2, vf_coef=0.5, ent_coef=0.0)
    r = [train_entity._ppo_update(model, still, data, SimpleNamespace(**a, fight_temp=t, ooc_temp=u), "cpu", None) for t, u in ((0.6, 0.8), (1.0, 0.8), (0.6, 1.0))]
    assert abs(r[0]["kl_combat"]) < 1e-5 and abs(r[0]["kl_ooc"]) < 1e-5
    assert r[1]["kl_combat"] > 1e-3 and abs(r[1]["kl_ooc"]) < 1e-5 and r[0]["ent_combat"] < r[1]["ent_combat"]
    assert r[2]["kl_ooc"] > 1e-4 and abs(r[2]["kl_combat"]) < 1e-5 and r[0]["ent_ooc"] < r[2]["ent_ooc"]


def test_the_actors_running_mean_moves_its_share_and_keeps_whole_numbers():
    import torch
    import train_entity
    old, new = torch.nn.BatchNorm1d(3), torch.nn.BatchNorm1d(3)
    new.weight.data += 1.0
    new.num_batches_tracked += 5
    train_entity.drift(old, new, 1 - 0.5 ** (1 / 20))
    for _ in range(19):
        train_entity.drift(old, new, 1 - 0.5 ** (1 / 20))
    assert torch.allclose(old.weight, torch.full((3,), 1.5)) and int(old.num_batches_tracked) == 5
