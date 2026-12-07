"""v0.111.1 (Major Update #3 patch notes, Codex changelog 1.4.0): Regent,
Necrobinder and Defect card changes plus the end-of-turn Orb/Regen-before-Doom order."""

import sts2_env.powers  # noqa: F401
from sts2_env.cards.defect import create_defect_starter_deck
from sts2_env.cards.factory import create_card, eligible_character_cards
from sts2_env.cards.status import make_burn, make_dazed, make_fuel, make_slimed
from sts2_env.core.combat import CombatState
from sts2_env.core.enums import CardId, CardRarity, PowerId
from sts2_env.core.rng import Rng
from sts2_env.monsters.act1_weak import create_shrinker_beetle


def _make_combat(character_id: str = "Defect") -> CombatState:
    combat = CombatState(
        player_hp=75,
        player_max_hp=75,
        deck=create_defect_starter_deck(),
        rng_seed=42,
        character_id=character_id,
    )
    creature, ai = create_shrinker_beetle(Rng(42))
    combat.add_enemy(creature, ai)
    combat.start_combat()
    return combat


def test_orb_passive_kills_last_enemy_before_self_doom():
    combat = _make_combat()
    enemy = combat.enemies[0]
    enemy.current_hp = 3
    combat.player.current_hp = 10
    combat.apply_power_to(combat.player, PowerId.DOOM, 20)
    combat.channel_orb(combat.player, "LIGHTNING")
    combat.hand = []

    combat.end_player_turn()

    assert combat.is_over
    assert combat.player_won
    assert enemy.is_dead
    assert combat.player.is_alive


def test_self_doom_still_kills_when_orb_does_not_end_combat():
    combat = _make_combat()
    enemy = combat.enemies[0]
    enemy.current_hp = enemy.max_hp = 100
    combat.player.current_hp = 10
    combat.apply_power_to(combat.player, PowerId.DOOM, 20)
    combat.channel_orb(combat.player, "LIGHTNING")
    combat.hand = []

    combat.end_player_turn()

    assert combat.is_over
    assert not combat.player_won
    assert enemy.current_hp < 100


def test_regen_heals_before_doom():
    combat = _make_combat()
    combat.enemies[0].current_hp = combat.enemies[0].max_hp = 100
    combat.player.current_hp = 8
    combat.apply_power_to(combat.player, PowerId.DOOM, 10)
    combat.apply_power_to(combat.player, PowerId.REGEN, 5)
    combat.hand = []

    combat.end_player_turn()

    assert combat.player.is_alive
    assert not combat.is_over


def test_guiding_star_draws_next_turn():
    combat = _make_combat()
    card = create_card(CardId.GUIDING_STAR)
    combat.hand = [card]
    combat.energy = 1
    combat.gain_stars(combat.player, 1)

    assert card.star_cost == 1
    assert combat.play_card(0, 0)
    assert combat.hand == []
    assert combat.player.get_power_amount(PowerId.DRAW_CARDS_NEXT_TURN) == 2


def test_regent_star_costs_and_values():
    assert create_card(CardId.ALIGNMENT).star_cost == 2
    assert create_card(CardId.RESONANCE).star_cost == 2
    assert create_card(CardId.COLLISION_COURSE).base_damage == 10
    assert create_card(CardId.CRUSH_UNDER).base_damage == 8
    assert create_card(CardId.DEVASTATE).base_damage == 35
    assert create_card(CardId.PILLAR_OF_CREATION).effect_vars["block"] == 2
    assert create_card(CardId.REFINE_BLADE, upgraded=True).effect_vars["forge"] == 12
    assert create_card(CardId.SPOILS_OF_BATTLE, upgraded=True).effect_vars["forge"] == 9
    assert create_card(CardId.TERRAFORMING, upgraded=True).effect_vars["vigor"] == 10
    assert create_card(CardId.MINION_SACRIFICE).base_block == 7
    assert create_card(CardId.MINION_SACRIFICE, upgraded=True).base_block == 10


def test_eidolon_and_transfigure_flags():
    eidolon = create_card(CardId.EIDOLON)
    assert eidolon.exhausts
    assert create_card(CardId.EIDOLON, upgraded=True).cost == eidolon.cost - 1
    assert not eidolon.can_be_generated_in_combat
    assert not create_card(CardId.TRANSFIGURE).can_be_generated_in_combat
    pool = eligible_character_cards("Necrobinder")
    assert CardId.EIDOLON not in pool
    assert CardId.TRANSFIGURE not in pool


def test_eidolon_skips_unplayable_ethereal_cards():
    combat = _make_combat()
    dazed = make_dazed()
    eidolon = create_card(CardId.EIDOLON)
    combat.hand = [eidolon]
    combat.exhaust_pile.append(dazed)
    combat.energy = 2

    assert combat.play_card(0)
    assert combat.exhaust_pile == [dazed, eidolon]


def test_necrobinder_values():
    assert create_card(CardId.HAUNT).effect_vars["hp_loss"] == 7
    assert create_card(CardId.REAVE, upgraded=True).base_damage == 13
    assert create_card(CardId.SHROUD).effect_vars["block"] == 3
    assert create_card(CardId.SOUL_STORM, upgraded=True).effect_vars["extra_damage"] == 6
    assert create_card(CardId.THE_SCYTHE).effect_vars["increase"] == 5
    assert not create_card(CardId.TIMES_UP).exhausts
    assert not create_card(CardId.LEGION_OF_BONE).exhausts


def test_sacrifice_gains_triple_osty_max_hp():
    combat = _make_combat("Necrobinder")
    combat.summon_osty(combat.player, 6)
    combat.hand = [create_card(CardId.SACRIFICE)]
    combat.energy = 1

    assert combat.play_card(0)
    assert combat.player.block == 18


def test_hyperbeam_focus_loss_lasts_this_turn():
    combat = _make_combat()
    combat.enemies[0].current_hp = combat.enemies[0].max_hp = 100
    combat.apply_power_to(combat.player, PowerId.FOCUS, 4)
    combat.hand = [create_card(CardId.HYPERBEAM)]
    combat.energy = 2

    assert combat.play_card(0)
    assert combat.enemies[0].current_hp == 76
    assert combat.player.get_power_amount(PowerId.FOCUS) == 1
    assert combat.player.get_power_amount(PowerId.HYPERBEAM_FOCUS_DOWN) == 3

    combat.end_player_turn()

    assert combat.player.get_power_amount(PowerId.FOCUS) == 4
    assert combat.player.get_power_amount(PowerId.HYPERBEAM_FOCUS_DOWN) == 0


def test_rocket_punch_cost_drops_by_one_per_status_until_played():
    combat = _make_combat()
    card = create_card(CardId.ROCKET_PUNCH)
    combat.hand = [card]

    combat.add_generated_card_to_creature_hand(combat.player, make_burn())
    assert card.cost == 1
    combat.add_generated_card_to_creature_hand(combat.player, make_slimed())
    assert card.cost == 0
    combat.add_generated_card_to_creature_hand(combat.player, make_dazed())
    assert card.cost == 0

    combat.energy = 0
    assert combat.play_card(0, 0)
    assert card.cost == 2


def test_synchronize_focus_per_orb_type_and_no_exhaust():
    for upgraded, per_type in ((False, 1), (True, 2)):
        combat = _make_combat()
        combat.channel_orb(combat.player, "LIGHTNING")
        combat.channel_orb(combat.player, "FROST")
        card = create_card(CardId.SYNCHRONIZE, upgraded=upgraded)
        combat.hand = [card]
        combat.energy = 1

        assert not card.exhausts
        assert combat.play_card(0)
        assert combat.player.get_power_amount(PowerId.FOCUS) == 2 * per_type


def test_defect_values():
    assert create_card(CardId.BIASED_COGNITION_CARD).effect_vars["focus_power"] == 5
    assert create_card(CardId.MOMENTUM_STRIKE, upgraded=True).base_damage == 15
    assert create_card(CardId.NULL_CARD).effect_vars["weak"] == 1
    assert create_card(CardId.REFRACT, upgraded=True).base_damage == 13
    assert create_card(CardId.SUNDER).base_damage == 26
    assert create_card(CardId.THUNDER_CARD, upgraded=True).effect_vars["thunder_power"] == 11
    assert create_card(CardId.SHATTER).exhausts
    upgraded_trash = create_card(CardId.TRASH_TO_TREASURE, upgraded=True)
    assert upgraded_trash.cost == 0
    assert not upgraded_trash.is_innate
    assert create_card(CardId.IGNITION).rarity == CardRarity.UNCOMMON


def test_fuel_upgrade_grants_extra_energy_and_no_draw():
    combat = _make_combat()
    draw_before = list(combat.draw_pile)
    combat.hand = [make_fuel(upgraded=True)]
    combat.energy = 0

    assert combat.play_card(0)
    assert combat.energy == 2
    assert combat.draw_pile == draw_before


def test_scrape_keeps_cards_made_free_by_global_cost_effects():
    combat = _make_combat()
    skill = create_card(CardId.DEFEND_DEFECT)
    attack = create_card(CardId.STRIKE_DEFECT)
    combat.apply_power_to(combat.player, PowerId.FREE_SKILL, 1)
    combat.hand = [create_card(CardId.SCRAPE)]
    combat.draw_pile = [skill, attack]
    combat.energy = 1

    assert combat.play_card(0, 0)
    assert skill in combat.hand
    assert attack in combat.discard_pile
