"""v0.111.1 (Major Update #3) behaviour changes: Ironclad, Silent, Colorless cards.

Sources: Major Update #3 - v0.111.1 patch notes and the Spire Codex changelog
1.4.0 (v0.107.1 -> v0.111.1). One test per changed behaviour.
"""

import sts2_env.powers  # noqa: F401

from sts2_env.cards import colorless, defect, ironclad, silent
from sts2_env.cards.factory import (
    card_metadata,
    create_card,
    eligible_character_cards,
    eligible_transform_cards,
    matches_player_count,
)
from sts2_env.cards.ironclad_basic import make_defend_ironclad, make_strike_ironclad
from sts2_env.cards.silent import make_defend_silent, make_strike_silent
from sts2_env.cards.status import make_regret
from sts2_env.core.card_pools import SILENT_CARD_POOL
from sts2_env.core.combat import CombatState
from sts2_env.core.damage import calculate_damage
from sts2_env.core.enums import CardId, CardRarity, CardType, PowerId, TargetType, ValueProp
from sts2_env.core.rng import Rng
from sts2_env.monsters.act1_weak import create_shrinker_beetle


def _make_combat(
    character_id: str = "Silent", *, enemies: int = 1, enemy_hp: int = 100, relics: list[str] | None = None
) -> CombatState:
    deck = [make_strike_silent() for _ in range(10)] if character_id == "Silent" else [make_strike_ironclad() for _ in range(10)]
    combat = CombatState(
        player_hp=70, player_max_hp=70, deck=deck, rng_seed=42, character_id=character_id, relics=relics or []
    )
    for i in range(enemies):
        creature, ai = create_shrinker_beetle(Rng(42 + i))
        combat.add_enemy(creature, ai)
    combat.start_combat()
    for enemy in combat.enemies:
        enemy.max_hp = enemy.current_hp = enemy_hp
    combat.hand = []
    combat.draw_pile = []
    combat.discard_pile = []
    combat.energy = 10
    return combat


# --- Ironclad ---------------------------------------------------------------

def test_expect_a_fight_gains_block_scaled_by_strength():
    combat = _make_combat("Ironclad")
    combat.player.apply_power(PowerId.STRENGTH, 2)
    combat.hand = [ironclad.make_expect_a_fight()]

    assert combat.play_card(0)
    assert combat.player.block == 15 + 5 * 2
    assert combat.energy == 10 - 3
    assert not combat.player.has_power(PowerId.NO_ENERGY_GAIN)

    upgraded = ironclad.make_expect_a_fight(upgraded=True)
    assert upgraded.cost == 3
    combat = _make_combat("Ironclad")
    combat.player.apply_power(PowerId.STRENGTH, 1)
    combat.hand = [upgraded]
    assert combat.play_card(0)
    assert combat.player.block == 16 + 8


def test_forgotten_ritual_gains_energy_without_an_exhaust_this_turn():
    combat = _make_combat("Ironclad")
    combat.hand = [ironclad.make_forgotten_ritual()]
    combat.energy = 1

    assert combat.play_card(0)
    assert combat.energy == 3


# --- Silent -----------------------------------------------------------------

def test_expertise_draws_two_and_they_retain_this_turn_only():
    combat = _make_combat()
    drawn = [make_strike_silent(), make_defend_silent()]
    left_in_hand = make_strike_silent()
    combat.hand = [silent.make_expertise(), left_in_hand]
    combat.draw_pile = list(drawn) + [make_strike_silent() for _ in range(10)]

    assert combat.play_card(0)
    assert combat.hand == [left_in_hand] + drawn
    combat._resolve_end_of_turn_hand()  # noqa: SLF001
    assert combat.hand == drawn
    assert left_in_hand in combat.discard_pile
    combat._cleanup_cards_end_of_turn()  # noqa: SLF001
    assert not any(card.should_retain_this_turn for card in drawn)


def test_haze_applies_poison_and_weak_to_all_enemies():
    combat = _make_combat(enemies=2)
    haze = silent.make_haze(upgraded=True)
    assert haze.cost == 2 and "sly" not in haze.keywords
    combat.hand = [haze]

    assert combat.play_card(0)
    for enemy in combat.enemies:
        assert enemy.get_power_amount(PowerId.POISON) == 6
        assert enemy.get_power_amount(PowerId.WEAK) == 2


def test_mirage_upgrade_removes_exhaust_and_keeps_cost():
    base, upgraded = silent.make_mirage(), silent.make_mirage(upgraded=True)
    assert (base.cost, upgraded.cost) == (1, 1)
    assert "exhaust" in base.keywords and "exhaust" not in upgraded.keywords

    combat = _make_combat()
    combat.enemies[0].apply_power(PowerId.POISON, 4)
    combat.hand = [upgraded]
    assert combat.play_card(0)
    assert combat.player.block == 4
    assert upgraded in combat.discard_pile


def test_outbreak_is_a_skill_whose_poison_triggers_immediately():
    combat = _make_combat(enemies=2)
    outbreak = silent.make_outbreak()
    assert (outbreak.card_type, outbreak.cost, outbreak.rarity) == (CardType.SKILL, 3, CardRarity.RARE)
    combat.enemies[0].apply_power(PowerId.POISON, 2)
    combat.hand = [outbreak]

    assert combat.play_card(0)
    first, second = combat.enemies
    assert (first.current_hp, first.get_power_amount(PowerId.POISON)) == (100 - 11, 10)
    assert (second.current_hp, second.get_power_amount(PowerId.POISON)) == (100 - 9, 8)
    assert not combat.player.has_power(PowerId.OUTBREAK)
    assert outbreak in combat.discard_pile


def test_sidestep_replaces_scare_and_gives_energy_next_turn():
    assert CardId.SIDESTEP in SILENT_CARD_POOL and CardId.SCARE not in SILENT_CARD_POOL
    sidestep = silent.make_sidestep(upgraded=True)
    assert (sidestep.cost, sidestep.card_type, sidestep.rarity) == (0, CardType.SKILL, CardRarity.UNCOMMON)
    assert "exhaust" not in sidestep.keywords

    combat = _make_combat()
    combat.hand = [sidestep]
    assert combat.play_card(0)
    assert combat.player.get_power_amount(PowerId.ENERGY_NEXT_TURN) == 2
    assert sidestep in combat.discard_pile


def test_tracking_makes_weak_enemies_take_fifty_percent_more_attack_damage():
    combat = _make_combat()
    enemy = combat.enemies[0]
    enemy.apply_power(PowerId.WEAK, 2)
    combat.hand = [silent.make_tracking()]
    assert combat.play_card(0)

    assert calculate_damage(10, combat.player, enemy, ValueProp.MOVE, combat) == 15


def test_well_laid_plans_keeps_whole_hand_at_end_of_turn():
    combat = _make_combat()
    kept = [make_strike_silent(), make_defend_silent(), make_strike_silent()]
    combat.hand = [silent.make_well_laid_plans()] + kept
    assert combat.play_card(0)

    combat._resolve_end_of_turn_hand()  # noqa: SLF001
    assert combat.hand == kept
    assert combat.discard_pile == []
    assert matches_player_count(CardId.WELL_LAID_PLANS, is_multiplayer=True)


def test_inky_shiv_applies_weak_without_extra_damage():
    combat = _make_combat()
    enemy = combat.enemies[0]
    combat.hand = [silent.make_blade_of_ink()]
    assert combat.play_card(0)
    shiv_index = next(i for i, card in enumerate(combat.hand) if card.card_id == CardId.SHIV)
    shiv_damage = combat.hand[shiv_index].base_damage

    assert combat.play_card(shiv_index, 0)
    assert enemy.current_hp == 100 - shiv_damage
    assert enemy.get_power_amount(PowerId.WEAK) == 1


def test_nightmare_and_ascenders_bane_cannot_be_generated_in_combat():
    assert not card_metadata(CardId.NIGHTMARE).can_be_generated_in_combat
    assert not card_metadata(CardId.ASCENDERS_BANE).can_be_generated_in_combat
    assert CardId.NIGHTMARE not in eligible_character_cards("Silent", generation_context="combat")
    assert CardId.NIGHTMARE in eligible_character_cards("Silent", generation_context=None)


# --- Multiplayer-only and colorless ------------------------------------------

def test_tank_owner_takes_fifty_percent_more_damage():
    combat = _make_combat("Ironclad")
    combat.hand = [ironclad.make_tank()]
    assert combat.play_card(0)

    assert calculate_damage(10, combat.enemies[0], combat.player, ValueProp.MOVE, combat) == 15


def test_rend_costs_one_and_scales_from_ten():
    combat = _make_combat()
    enemy = combat.enemies[0]
    enemy.apply_power(PowerId.WEAK, 1)
    rend = colorless.make_rend()
    assert rend.cost == 1
    combat.hand = [rend]

    assert combat.play_card(0, 0)
    assert enemy.current_hp == 100 - (10 + 5)


def test_rarity_and_cost_changes():
    expected = {
        CardId.BLOODLETTING: CardRarity.UNCOMMON,
        CardId.CRUELTY_CARD: CardRarity.UNCOMMON,
        CardId.DOMINATE: CardRarity.RARE,
        CardId.TAUNT: CardRarity.COMMON,
        CardId.ACCELERANT: CardRarity.UNCOMMON,
        CardId.ECHOING_SLASH: CardRarity.UNCOMMON,
        CardId.WELL_LAID_PLANS: CardRarity.RARE,
        CardId.FLANKING: CardRarity.RARE,
        CardId.SALVO: CardRarity.UNCOMMON,
        CardId.SPLASH: CardRarity.RARE,
    }
    assert {card_id: create_card(card_id).rarity for card_id in expected} == expected
    assert create_card(CardId.BEACON_OF_HOPE).cost == 2
    assert create_card(CardId.OUTBREAK_CARD).target_type == TargetType.ALL_ENEMIES


# --- Bug fixes (patch notes "Colorless Cards / Ironclad / Silent" fix lists) ---

def test_entropy_cannot_transform_a_curse_into_ascenders_bane():
    candidates = eligible_transform_cards(make_regret(), character_id="Ironclad", generation_context="combat")
    assert candidates
    assert CardId.ASCENDERS_BANE not in candidates


def test_juggling_copies_the_original_third_attack_not_the_one_it_auto_plays():
    combat = _make_combat("Ironclad")
    combat.apply_power_to(combat.player, PowerId.JUGGLING, 1)
    combat.draw_pile = [ironclad.make_bash()]
    combat.hand = [make_strike_ironclad(), make_strike_ironclad(), defect.make_uproar()]
    for _ in range(3):
        assert combat.play_card(0, 0)

    assert [card.card_id for card in combat.hand] == [CardId.UPROAR]


def test_hellraiser_no_longer_loops_a_swift_shining_strike():
    combat = _make_combat("Ironclad", enemy_hp=1000)
    combat.apply_power_to(combat.player, PowerId.HELLRAISER, 1)
    shining_strike = create_card(CardId.SHINING_STRIKE)
    shining_strike.add_enchantment("Swift", 1)
    combat.hand = [shining_strike]

    assert combat.play_card(0, 0)
    # ponytail: original play + one Hellraiser auto-play; exact v0.111.1 count unverified.
    assert combat.enemies[0].current_hp == 1000 - 2 * 8
    assert combat.draw_pile == [shining_strike]


def test_expose_triggers_hand_drill():
    combat = _make_combat(relics=["HandDrill"])
    enemy = combat.enemies[0]
    enemy.block = 5
    combat.hand = [silent.make_expose()]

    assert combat.play_card(0, 0)
    assert enemy.block == 0
    assert enemy.get_power_amount(PowerId.VULNERABLE) == 2 + 2

    combat.hand = [silent.make_expose()]
    assert combat.play_card(0, 0)
    assert enemy.get_power_amount(PowerId.VULNERABLE) == 4 + 2  # no block left: no Hand Drill
