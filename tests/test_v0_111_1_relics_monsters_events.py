"""Behavior tests for v0.111.1 (Major Update #3) relic, card, monster and event changes."""

import sts2_env.powers  # noqa: F401

from sts2_env.cards.factory import create_card
from sts2_env.cards.ironclad import create_ironclad_starter_deck, make_inflame
from sts2_env.cards.ironclad_basic import make_defend_ironclad, make_strike_ironclad
from sts2_env.cards.status import make_clumsy, make_wound
from sts2_env.core.combat import CombatState
from sts2_env.core.enums import CardId, PowerId
from sts2_env.core.rng import Rng
from sts2_env.monsters.act1_weak import create_shrinker_beetle
from sts2_env.run.rest_site import generate_rest_site_options
from sts2_env.run.run_state import RunState


def _combat(relics, *, seed=1111, deck=None, start=True):
    combat = CombatState(
        player_hp=80,
        player_max_hp=80,
        deck=deck if deck is not None else create_ironclad_starter_deck(),
        rng_seed=seed,
        character_id="Ironclad",
        relics=relics,
    )
    creature, ai = create_shrinker_beetle(Rng(seed))
    combat.add_enemy(creature, ai)
    if start:
        combat.start_combat()
    return combat


# ---------------------------------------------------------------- relics


def test_regalite_gains_four_block_only_for_first_generated_card_each_turn():
    combat = _combat(["Regalite"])
    player = combat.player
    player.block = 0

    combat.add_generated_card_to_creature_hand(player, create_card(CardId.VOLLEY))
    combat.add_generated_card_to_creature_hand(player, create_card(CardId.VOLLEY))
    assert player.block == 4

    combat.end_player_turn()
    assert combat.round_number == 2
    player.block = 0
    combat.add_generated_card_to_creature_hand(player, create_card(CardId.VOLLEY))
    assert player.block == 4


def test_diamond_diadem_starts_with_20_block_kept_through_turn_two_start():
    combat = _combat(["DiamondDiadem"])
    player = combat.player
    assert player.block == 20
    assert not player.has_power(PowerId.DIAMOND_DIADEM)

    combat.end_player_turn()
    assert combat.round_number == 2
    assert player.block > 0

    combat.end_player_turn()
    assert combat.round_number == 3
    assert player.block == 0


def test_beautiful_bracelet_enchants_four_random_cards_with_swift_two_without_choice():
    run_state = RunState(seed=61, character_id="Ironclad")
    run_state.initialize_run()
    run_state.enable_deck_choice_requests = True
    player = run_state.player
    player.deck = create_ironclad_starter_deck()

    assert player.obtain_relic("BEAUTIFUL_BRACELET")

    swift = [card for card in player.deck if card.has_enchantment("Swift")]
    assert len(swift) == 4
    assert all(card.enchantments["Swift"] == 2 for card in swift)
    assert run_state.pending_choice is None


def test_sere_talon_loses_nine_max_hp_and_adds_three_wishes_without_curses():
    run_state = RunState(seed=775, character_id="Ironclad")
    player = run_state.player
    max_hp_before = player.max_hp
    deck_before = len(player.deck)

    assert player.obtain_relic("SERE_TALON")

    added = [card.card_id.name for card in player.deck[deck_before:]]
    assert added == ["WISH", "WISH", "WISH"]
    assert player.max_hp == max_hp_before - 9


def test_toasty_mittens_exhausts_chosen_hand_card_after_draw_and_gains_strength():
    combat = _combat(["ToastyMittens"])
    choice = combat.pending_choice
    assert choice is not None
    assert [option.card for option in choice.options] == list(combat.hand)
    assert combat.player.get_power_amount(PowerId.STRENGTH) == 1

    chosen = combat.hand[2]
    hand_size = len(combat.hand)
    assert combat.resolve_pending_choice(2)
    assert chosen in combat.exhaust_pile
    assert len(combat.hand) == hand_size - 1


def test_history_course_does_not_replay_skills():
    combat = _combat(["HistoryCourse"])
    player = combat.player
    defend = make_defend_ironclad()
    defend.owner = player
    combat.hand = [defend]
    combat.draw_pile = []
    combat.energy = 1

    assert combat.play_card(0)
    combat.end_player_turn()

    assert combat.round_number == 2
    assert combat.count_cards_played_this_combat(player) == 1


def test_jeweled_mask_prefers_non_innate_power():
    for seed in range(5):
        innate = make_inflame()
        innate.keywords = set(innate.keywords) | {"innate"}
        normal = make_inflame()
        combat = _combat(["JeweledMask"], seed=seed, deck=[innate, normal])
        assert normal.cost == 0
        assert innate.cost == 1


def test_meat_cleaver_cook_gains_five_max_hp():
    run_state = RunState(seed=906, character_id="Ironclad")
    player = run_state.player
    player.deck = [make_wound(), make_clumsy()]
    assert player.obtain_relic("MEAT_CLEAVER")
    cook = next(option for option in generate_rest_site_options(player) if option.option_id == "COOK")
    max_hp_before = player.max_hp

    cook.execute(player, card_indices=[0, 1])

    assert player.max_hp == max_hp_before + 5
    assert player.deck == []
