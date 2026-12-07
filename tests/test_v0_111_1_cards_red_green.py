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
