"""Heuristic bot for STS2 (bottled_ai-style priority rules).

Domain-knowledge agent: scores every valid action and picks argmax. Used as:
  - sanity baseline (how strong is a hand-tuned policy?)
  - BC dataset generator (winning trajectories → supervised pretraining)

The bot returns a *single env action int* compatible with ``env.step()``,
so callers can mirror the PPO inference loop verbatim::

    bot = HeuristicBot()
    obs, info = env.reset()
    done = False
    while not done:
        action = bot.select(env)
        obs, r, term, trunc, info = env.step(action)
        done = term or trunc

The scoring functions are intentionally simple (a few dozen priority terms
each) rather than a full game-tree search -- the goal is a *teacher* good
enough to bootstrap RL, not a perfect player.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sts2_env.core.constants import (
    ACTION_END_TURN,
    MAX_ENEMIES,
    MAX_HAND_SIZE,
)
from sts2_env.core.enums import CardId, CardType, IntentType, PowerId
from sts2_env.gym_env.action_space import (
    action_to_card_and_target,
    action_to_potion_and_target,
    is_potion_action,
)
from sts2_env.gym_env.run_env import _LAYOUT
from sts2_env.run.run_manager import RunManager


# Cards we always want to remove (basic strikers/defenders) once deck > 12.
_TRASH_CARDS = {"STRIKE_IRONCLAD", "DEFEND_IRONCLAD"}

# Cards that cost the player HP / max-HP to play. The 0-cost baseline does
# NOT apply to these -- self-damage cards must be evaluated on net value
# (their payoff minus the HP loss minus a death-risk multiplier when low HP).
_SELF_DAMAGE_CARDS = {
    "BLOODLETTING",   # -3 HP, +2 energy (+3 if upg)
    "HEMOKINESIS",    # -2 HP, deal 14 dmg (+5 if upg)
    "BLOOD_FOR_BLOOD", # cost reduced by HP lost; net OK if hurt
    "OFFERING_CARD",  # -6 HP, +2 energy, draw 3
    "REAPER",         # AOE attack that heals owner by unblocked dmg dealt -> OK on full enemies, risky on small
}

# Strong combat picks (high RL value when offered).
_STRONG_CARDS = {
    # Damage
    "BASH", "POMMEL_STRIKE", "PERFECTED_STRIKE", "HEMOKINESIS",
    "ANGER", "BLOOD_FOR_BLOOD", "SWORD_BOOMERANG",
    # Defense
    "SHRUG_IT_OFF_CARD", "GHOSTLY_ARMOR_CARD", "IMPERVIOUS",
    # Powers (multi-turn payoff)
    "INFLAME_CARD", "JUGGERNAUT_CARD", "DEMON_FORM_CARD", "BARRICADE_CARD",
    "METALLICIZE_CARD", "FEEL_NO_PAIN_CARD", "DARK_EMBRACE_CARD",
    # Removal / utility
    "EXHUME", "DUAL_WIELD_CARD", "ARMAMENTS", "BODY_SLAM_CARD",
}


class HeuristicBot:
    """Selects an env action int from the current valid mask.

    ``use_lookahead=True`` adds 1-step combat lookahead: for each candidate
    card play, deepcopy the run_manager, apply the action, and re-score the
    resulting state. The candidate whose simulated *follow-up* score is best
    wins. Adds ~2-3 ms per candidate evaluated; turns it on for BC dataset
    collection where stronger trajectories beat the per-step cost.
    """

    def __init__(self, use_lookahead: bool = False):
        self.use_lookahead = use_lookahead

    def select(self, env) -> int:
        mask = env.action_masks()
        valid_actions = [int(i) for i, m in enumerate(mask) if m == 1]
        if not valid_actions:
            return 0  # fallback (env should never get here)
        phase = env._mgr.phase
        scorer = self._dispatch(phase)
        if self.use_lookahead and phase == RunManager.PHASE_COMBAT and len(valid_actions) > 1:
            return self._combat_lookahead(env, valid_actions, scorer)
        best_a, best_s = valid_actions[0], -1e18
        for a in valid_actions:
            s = scorer(env, a)
            if s > best_s:
                best_a, best_s = a, s
        return best_a

    def _has_idle_alternative(self, valid_actions, scorer, env) -> int | None:
        """If END_TURN was picked but a non-end action has base_score > 0.5
        (better than END_TURN itself), return that better action.

        Guards against the lookahead occasionally collapsing all non-end
        action scores to ~0 due to follow_best == 0 edge cases.
        """
        layout = _LAYOUT
        non_end = [a for a in valid_actions if a != layout.combat_start]
        if not non_end:
            return None
        # END_TURN base score is 0.5; any non-end action beating that is
        # objectively better than wasting the turn.
        best_a, best_s = None, 0.5
        for a in non_end:
            s = scorer(env, a)
            if s > best_s:
                best_a, best_s = a, s
        return best_a

    # Candidate pruning for lookahead: simulating every valid action with
    # deepcopy(mgr) is ~1.9 ms per simulation, which dominates BC dataset
    # collection time. We score every action cheaply (base_s, ~0.05 ms each)
    # and only deepcopy/sim the top-K by base_score plus END_TURN.
    # K = 4 keeps the strongest candidates (90%+ of cases the chosen action
    # is in the top-4 by base score) while halving deepcopy cost.
    LOOKAHEAD_TOP_K = 4

    def _combat_lookahead(self, env, valid_actions, scorer) -> int:
        """For each top-K candidate combat action, sim it forward 1 step and
        add the *best* follow-up score to break ties between similar cards.

        We deepcopy ``mgr`` (the canonical state holder), apply our env's
        per-phase step dispatch on the copy, then evaluate every valid
        follow-up action and keep the max.

        Candidates are pruned to LOOKAHEAD_TOP_K (default 4) by base score
        to limit deepcopy cost. END_TURN is always included as a candidate.
        """
        import copy as _copy
        original_mgr = env._mgr
        layout = _LAYOUT

        # Score every action cheaply once so we can both rank candidates for
        # the simulation budget *and* reuse the score as base_s below.
        base_by_action: dict[int, float] = {a: scorer(env, a) for a in valid_actions}

        # Pick simulation candidates: END_TURN + top-K non-end by base score.
        non_end_sorted = sorted(
            [a for a in valid_actions if a != layout.combat_start],
            key=lambda a: base_by_action[a],
            reverse=True,
        )
        sim_candidates = set(non_end_sorted[: self.LOOKAHEAD_TOP_K])
        sim_candidates.add(layout.combat_start)

        best_a, best_total = valid_actions[0], -1e18
        for a in valid_actions:
            base_s = base_by_action[a]
            if a not in sim_candidates:
                # Skipped sim: use base_s directly. Cannot beat a true sim'd
                # candidate with the same base_s (sim only adds non-negative
                # follow-up bonus), so safe to underrate the unsimulated ones.
                total = base_s
            elif a == layout.combat_start:
                total = base_s
            else:
                sim_mgr = _copy.deepcopy(original_mgr)
                env._mgr = sim_mgr
                try:
                    env._step_combat(a)
                    if sim_mgr.phase == RunManager.PHASE_COMBAT and not sim_mgr.is_over:
                        sim_mask = env.action_masks()
                        sim_valid = [int(i) for i, m in enumerate(sim_mask) if m == 1]
                        follow_best = 0.0
                        for fa in sim_valid:
                            if fa == layout.combat_start:
                                continue
                            fs = scorer(env, fa)
                            if fs > follow_best:
                                follow_best = fs
                        total = base_s + 0.4 * follow_best
                    else:
                        total = base_s + 30.0
                finally:
                    env._mgr = original_mgr
            if total > best_total:
                best_a, best_total = a, total
        # Safety net: if the lookahead picked END_TURN but a productive
        # base-scored action exists, prefer that action. Prevents pathological
        # idle end-turn cases where follow_best collapsed to 0 for every
        # candidate (e.g. weird sim_mgr state after deepcopy).
        if best_a == _LAYOUT.combat_start:
            alt = self._has_idle_alternative(valid_actions, scorer, env)
            if alt is not None:
                return alt
        return best_a

    # ------------------------------------------------------------------
    # Phase dispatch
    # ------------------------------------------------------------------

    def _dispatch(self, phase: str):
        if phase == RunManager.PHASE_COMBAT:
            return self._score_combat
        if phase == RunManager.PHASE_CARD_REWARD:
            return self._score_card_reward
        if phase == RunManager.PHASE_MAP_CHOICE:
            return self._score_map
        if phase == RunManager.PHASE_REST_SITE:
            return self._score_rest
        if phase == RunManager.PHASE_SHOP:
            return self._score_shop
        if phase == RunManager.PHASE_EVENT:
            return self._score_event
        if phase == RunManager.PHASE_BOSS_RELIC:
            return self._score_boss_relic
        if phase == RunManager.PHASE_TREASURE:
            return self._score_zero  # only one valid action anyway
        return self._score_zero

    @staticmethod
    def _score_zero(env, action: int) -> float:
        return 0.0

    # ------------------------------------------------------------------
    # Combat
    # ------------------------------------------------------------------

    def _score_combat(self, env, action: int) -> float:
        # Action layout inside combat:
        #   combat_start + 0 = END_TURN
        #   combat_start + 1..MAX_HAND_SIZE: hand-card play (self/none target)
        #   combat_start + 1 + MAX_HAND_SIZE + i*MAX_ENEMIES + j: card i targeting enemy j
        layout = _LAYOUT
        local = action - layout.combat_start
        if local < 0 or local >= layout.combat_size:
            return -1e9
        combat = env._mgr.get_combat_state()
        if combat is None:
            return 0.0

        # END_TURN: low baseline; only chosen if no productive play
        if local == ACTION_END_TURN:
            return 0.5

        # Potion actions reuse the upper portion of the combat slot range.
        if is_potion_action(local):
            return self._potion_score(env, local, combat)

        hand_idx, target_idx = action_to_card_and_target(local)
        if hand_idx is None or hand_idx >= len(combat.hand):
            return -1e9
        card = combat.hand[hand_idx]

        # Pick the targeted enemy (or scoring against the most threatening one
        # when the card has no per-enemy target).
        enemies = combat.alive_enemies
        if not enemies:
            return -1e9
        if target_idx is not None and target_idx < len(combat.enemies):
            target = combat.enemies[target_idx]
            if not target.is_alive:
                return -1e9
        else:
            target = self._most_threatening(enemies, combat)

        return self._card_play_score(card, target, combat, env._mgr.run_state)

    def _most_threatening(self, enemies, combat):
        """Pick the enemy whose next intent does the most damage."""
        best = enemies[0]
        best_dmg = -1
        for e in enemies:
            ai = combat.enemy_ais.get(e.combat_id)
            if ai is None or not ai.current_move.intents:
                continue
            for intent in ai.current_move.intents:
                if intent.intent_type in (IntentType.ATTACK, IntentType.MULTI_ATTACK):
                    dmg = intent.damage * max(1, intent.hits)
                    if dmg > best_dmg:
                        best_dmg = dmg
                        best = e
        return best

    def _incoming_damage(self, combat) -> int:
        """Sum of all enemy attack damage this turn (incl. multi-hit)."""
        total = 0
        for e in combat.alive_enemies:
            ai = combat.enemy_ais.get(e.combat_id)
            if ai is None:
                continue
            for intent in ai.current_move.intents:
                if intent.intent_type in (IntentType.ATTACK, IntentType.MULTI_ATTACK):
                    str_amt = e.get_power_amount(PowerId.STRENGTH)
                    per_hit = max(0, intent.damage + str_amt)
                    total += per_hit * max(1, intent.hits)
        return total

    def _card_play_score(self, card, target, combat, run_state) -> float:
        """Per-card priority score in **HP-equivalent units**.

        - 1 point ~ 1 HP saved or 1 HP of damage dealt
        - Comparable across attack / block / power / utility
        - Cost is a small opportunity cost (other cards we can't play this turn)

        Assumptions used for multi-turn estimates:
        - average remaining-turns-in-combat = max(2, 8 - current_turn)
        - average player attacks per turn = 2
        - average per-attack damage = 8
        """
        score = 0.0
        ctype = card.card_type
        cost = card.cost if card.cost >= 0 else 0
        nm = card.card_id.name

        # Combat horizon -- how many turns are left to extract value from
        # multi-turn effects? 8-turn combat avg is a rough STS1 stat.
        remaining_turns = max(2, 8 - combat.turn_count)
        avg_attacks_per_turn = 2
        avg_per_attack_dmg = 8

        # Player state
        player_str = combat.player.get_power_amount(PowerId.STRENGTH)
        player_vuln = combat.player.get_power_amount(PowerId.VULNERABLE)
        hp_ratio = combat.player.current_hp / max(1, combat.player.max_hp)
        incoming_multiplier = 1.5 if player_vuln > 0 else 1.0

        # Target state
        target_vuln = target.get_power_amount(PowerId.VULNERABLE) if target else 0
        target_hp = target.current_hp if target else 0
        target_block = target.block if target else 0
        attack_multiplier = 1.5 if target_vuln > 0 else 1.0

        # ---- ATTACKS: total HP damage delivered ----
        if ctype == CardType.ATTACK and card.base_damage is not None:
            # Multi-hit cards store ``repeat`` in effect_vars (e.g.
            # SwordBoomerang d3 x3, TwinStrike d5 x2). Fall back to 1 hit.
            hits = int(card.effect_vars.get("repeat", 1) or 1)
            per_hit_raw = max(0, card.base_damage + player_str)
            per_hit_post_block = max(0, per_hit_raw * attack_multiplier - target_block)
            total_damage = per_hit_post_block * hits
            score += total_damage  # 1 HP dealt = 1 point

            # Kill bonus: clearing an enemy now prevents its remaining damage.
            # We approximate ~3 more turns of its intent saved.
            if total_damage >= target_hp:
                target_avg_dmg = max(0, self._enemy_incoming(target, combat))
                score += 20.0 + target_avg_dmg * 3  # 3 turns saved + finisher bonus

            # Apply VULN debuff -- worth +50% damage on subsequent attacks.
            # Estimated extra damage = (vuln_turns_active) * avg_attacks_per_turn
            # * avg_per_attack_dmg * 0.5
            vuln_apply_turns = 0
            if nm == "BASH":
                vuln_apply_turns = 3 if card.upgraded else 2
            elif nm in ("UPPERCUT", "THUNDERCLAP_CARD"):
                vuln_apply_turns = 1
            if vuln_apply_turns > 0:
                # Cap by remaining_turns so we don't over-credit late VULN.
                effective_turns = min(vuln_apply_turns, remaining_turns - 1)
                score += effective_turns * avg_attacks_per_turn * avg_per_attack_dmg * 0.5

        # ---- BLOCK: HP saved this turn ----
        if card.base_block is not None and card.base_block > 0:
            player_dex = combat.player.get_power_amount(PowerId.DEXTERITY)
            block_amt = card.base_block + player_dex
            incoming_raw = self._incoming_damage(combat)
            incoming = int(incoming_raw * incoming_multiplier)
            already_blocked = combat.player.block
            unblocked = max(0, incoming - already_blocked)
            useful_block = min(block_amt, unblocked)
            # HP is precious: weight saved-HP slightly higher than dmg dealt
            # (kept dead enemies don't attack again, but kept-alive player can
            # still attack next turn).
            score += useful_block * 1.5

            # Emergency: low HP and unblocked dmg would kill us -> any block
            # is precious.
            if hp_ratio < 0.4 and unblocked >= combat.player.current_hp:
                score += 30.0  # survival bonus

        # ---- POWERS: per-turn value × remaining turns ----
        if ctype == CardType.POWER:
            per_turn_value = 0.0
            # Strength: +N damage per attack
            if nm in ("INFLAME_CARD", "DEMON_FORM_CARD", "LIMIT_BREAK_CARD"):
                str_gain = 2  # Inflame baseline; DemonForm is +1/turn so undervalued here
                per_turn_value += str_gain * avg_attacks_per_turn
            # Per-turn block
            if nm in ("METALLICIZE_CARD", "PLATING_POWER"):
                per_turn_value += 3
            if nm == "JUGGERNAUT_CARD":
                # Auto-damage on block gain -- avg 1-2 block events per turn -> ~5 dmg
                per_turn_value += 5
            if nm == "BARRICADE_CARD":
                # Persistent block; very strong but costly. Approximate.
                per_turn_value += 4
            if nm in ("FEEL_NO_PAIN_CARD", "DARK_EMBRACE_CARD", "RUPTURE_CARD"):
                per_turn_value += 3  # consistent value engines
            # Fallback for any other Power card we haven't tagged
            if per_turn_value == 0.0:
                per_turn_value = 2.0
            score += per_turn_value * remaining_turns

        # ---- SPECIAL CASES ----
        if nm == "ANGER":
            # Adds a copy to discard pile -> effectively a free future Strike.
            # On average we'll redraw and play one of the copies later.
            score += 4.0  # future Anger play value
        if nm == "BLOODLETTING":
            # -3 HP, +2 energy (+3 if upg). Net value: 1 energy ~ 5-7 points
            # worth of future card. Each HP loss ~ 1 point. So net positive in
            # general, but heavily penalize when low HP (can kill us).
            energy_gain = card.effect_vars.get("energy", 2)
            hp_loss = card.effect_vars.get("hp_loss", 3)
            score += energy_gain * 6.0 - hp_loss
            if hp_ratio < 0.5:
                score -= 12.0
            if hp_ratio < 0.25:
                return -1e9  # suicidal -- never play
        if nm == "HEMOKINESIS":
            # -2 HP, deal d14. Net = damage - 2 HP loss.
            score -= 2.0
            if hp_ratio < 0.4:
                score -= 12.0
            if hp_ratio < 0.2:
                return -1e9
        if nm == "OFFERING_CARD":
            # -6 HP, +2 energy, draw 3. Very strong on full HP, deadly on low.
            score += 12 + 6  # energy + draw value approx
            score -= 6.0
            if hp_ratio < 0.5:
                score -= 20.0
            if hp_ratio < 0.3:
                return -1e9
        if nm == "BLOOD_FOR_BLOOD":
            # Cost reduces with HP lost. Approximate by (max_hp - hp)/5.
            score += (combat.player.max_hp - combat.player.current_hp) / 5.0
        if nm == "REAPER":
            # AOE attack, heals on unblocked dmg dealt. Good on small enemies.
            score += 5.0  # generic boost
        if nm == "NOT_YET":
            # Cost 2 Skill Rare: Heal 10 (13 upg), Exhaust. HP is precious.
            heal_amt = card.effect_vars.get("heal", 10)
            hp_missing = combat.player.max_hp - combat.player.current_hp
            actual = min(heal_amt, hp_missing)
            score += actual * 1.5  # 1 HP back ~ 1.5 points
            # Less attractive at full HP
            if hp_missing == 0:
                score -= 10.0
        if nm in ("SLIMED", "BURN", "DAZED", "WOUND", "VOID", "SHAME", "REGRET"):
            # Status/curse -- unplayable; mask should block but defense in depth
            return -1e9

        # ---- COST: opportunity cost ----
        # 1 energy ~ value of another playable card we couldn't play. We use
        # a moderate penalty so high-payoff high-cost cards (Bash, powers)
        # aren't undervalued.
        score -= cost * 2.5
        # 0-cost cards: explicit bonus (no opportunity cost + always available).
        # Self-damage cards (Bloodletting etc.) handle their own scoring above
        # so we don't double-credit a "free" card that actually costs HP.
        if cost == 0 and nm not in _SELF_DAMAGE_CARDS:
            score += 3.0

        return score

    def _potion_score(self, env, local: int, combat) -> float:
        """Score a potion usage. Save potions for hard fights (boss/elite),
        match the potion effect to current threat."""
        slot_idx, target_idx = action_to_potion_and_target(local)
        if slot_idx is None or slot_idx >= len(combat.potions):
            return -1e9
        potion = combat.potions[slot_idx]
        if potion is None:
            return -1e9
        pid = getattr(potion, "potion_id", "")

        # "Hard fight" gate: high-HP enemy(s) imply boss / elite room.
        max_hp = max((e.current_hp for e in combat.alive_enemies), default=0)
        is_hard = max_hp >= 60 or len(combat.alive_enemies) >= 3
        if not is_hard:
            return -5.0  # save potions for later

        incoming = self._incoming_damage(combat)
        hp_ratio = combat.player.current_hp / max(1, combat.player.max_hp)

        target = None
        if target_idx is not None and target_idx < len(combat.enemies):
            target = combat.enemies[target_idx]
            if not target.is_alive:
                return -1e9

        if pid == "VulnerablePotion":
            return 30.0 if target else 10.0
        if pid == "ExplosiveAmpoule":
            return 25.0 if len(combat.alive_enemies) > 1 else 12.0
        if pid == "BloodPotion":
            return 30.0 if hp_ratio < 0.5 else 8.0
        if pid == "LiquidBronze":
            return 15.0
        if pid in ("StrengthPotion", "DexterityPotion"):
            return 14.0
        if pid == "BlockPotion":
            return 20.0 if incoming > 8 else 5.0
        if pid == "FairyInABottle":
            # Passive -- mask should hide its "use" action; defense in depth
            return -1e9
        return 8.0  # generic potion baseline

    @staticmethod
    def _enemy_incoming(enemy, combat) -> int:
        """How much damage will *this enemy* deal this turn (excluding STR)?"""
        ai = combat.enemy_ais.get(enemy.combat_id)
        if ai is None:
            return 0
        total = 0
        for intent in ai.current_move.intents:
            if intent.intent_type in (IntentType.ATTACK, IntentType.MULTI_ATTACK):
                total += max(0, intent.damage) * max(1, intent.hits)
        return total

    # ------------------------------------------------------------------
    # Card reward
    # ------------------------------------------------------------------

    def _score_card_reward(self, env, action: int) -> float:
        layout = _LAYOUT
        actions = env._mgr.get_available_actions()
        rs = env._mgr.run_state
        deck_size = len(rs.player.deck)

        # Pick or skip slots
        local = action - layout.card_reward_start
        if local == 3:  # SKIP
            # Skip when deck is big OR no offered card is decent.
            if deck_size > 16:
                return 6.0
            # Otherwise we still slightly prefer picking *something*
            return -1.0

        pick_acts = [a for a in actions if a.get("action") == "pick_card"]
        relic_acts = [a for a in actions if a.get("action") == "pick_relic_reward"]
        potion_acts = [a for a in actions if a.get("action") == "pick_potion"]

        # Relic forced-collect
        if relic_acts and local == 0:
            return 100.0  # always take Neow/event relic

        # Potion offered -> usually take it (slot allowing)
        if potion_acts:
            held = sum(1 for p in rs.player.potions if p is not None)
            max_potions = len(rs.player.potions)
            if local == 0:
                return 5.0 if held < max_potions else -1.0
            if local == 3:
                return 1.0 if held >= max_potions else -1.0

        # Main pick paths
        if 0 <= local <= 2 and local < len(pick_acts):
            card_id_str = pick_acts[local].get("card_id", "")
            return self._card_pick_value(card_id_str, deck_size)

        # Extra reward slots
        if layout.card_reward_extra_start <= action < (
            layout.card_reward_extra_start + layout.card_reward_extra_size
        ):
            return 8.0
        return 0.0

    def _card_pick_value(self, card_id_str: str, deck_size: int) -> float:
        """Score an *offered* card for the deck-add reward."""
        upper = card_id_str.upper()
        # Basic strikers/defenders are deck-padding. STS2 starter Ironclad
        # already has 5 Strikes + 4 Defends -- never pick more.
        if upper in ("STRIKE_IRONCLAD", "DEFEND_IRONCLAD"):
            return -50.0
        # Curses are negative-value.
        if "CURSE" in upper or upper in ("REGRET", "DECAY", "PAIN", "PARASITE"):
            return -30.0
        # Tier-1 strong picks (Bash, Pommel, Anger, key powers, etc.)
        if card_id_str in _STRONG_CARDS:
            base = 35.0
        else:
            base = 12.0
        # Powers are usually long-game positive.
        if "POWER" in upper or upper.endswith("_CARD"):
            base += 4.0
        # Deck-size penalty: each card past 12 is slightly diluting.
        base -= max(0, deck_size - 12) * 0.6
        return base

    # ------------------------------------------------------------------
    # Map / rest / shop / event / boss-relic
    # ------------------------------------------------------------------

    def _score_map(self, env, action: int) -> float:
        layout = _LAYOUT
        rs = env._mgr.run_state
        actions = env._mgr.get_available_actions()
        local = action - layout.map_start
        if local < 0 or local >= len(actions):
            return -1e9
        node_type = actions[local].get("point_type", "?")
        hp_ratio = rs.player.current_hp / max(1, rs.player.max_hp)
        floor = rs.total_floor
        # Floor 14+ = pre-boss. Floor 15 specifically should be REST if any
        # rest available on path -- heavily weight to ensure full HP into boss.
        pre_boss = floor >= 14

        if node_type == "MONSTER":
            # Avoid easy combats when very hurt (we can't tank one more)
            if hp_ratio < 0.35 and not pre_boss:
                return 1.0
            return 3.0
        if node_type == "ELITE":
            # Elites give relic but big damage. Need HP and at least floor 4
            # (deck too thin earlier).
            if hp_ratio > 0.7 and floor >= 4:
                return 4.5
            if hp_ratio > 0.55:
                return 3.0
            return 0.5  # avoid
        if node_type == "REST":
            # Pre-boss rest is critical -- weight extremely high
            if pre_boss:
                return 12.0
            if hp_ratio < 0.5:
                return 8.0
            if hp_ratio < 0.7:
                return 4.0
            return 2.0  # full HP -- skip rest if better option exists
        if node_type == "SHOP":
            # Need >=100 gold to buy meaningful items; otherwise weak choice
            if rs.player.gold >= 200:
                return 4.5
            if rs.player.gold >= 100:
                return 3.0
            return 1.5
        if node_type == "TREASURE":
            return 5.5  # free relic, always good
        if node_type == "UNKNOWN":
            # Events: usually positive but variance. Avoid when very hurt.
            return 4.0 if hp_ratio >= 0.5 else 2.5
        return 1.0

    def _score_rest(self, env, action: int) -> float:
        layout = _LAYOUT
        actions = env._mgr.get_available_actions()
        rs = env._mgr.run_state
        local = action - layout.rest_start
        if local < 0 or local >= len(actions):
            return -1e9
        opt_id = actions[local].get("option_id", "")
        hp_ratio = rs.player.current_hp / max(1, rs.player.max_hp)
        # If we're badly hurt, REST. Otherwise SMITH to upgrade something.
        if opt_id == "MEND" or opt_id == "REST":
            return 10.0 if hp_ratio < 0.6 else 5.0
        if opt_id == "SMITH":
            return 8.0 if hp_ratio >= 0.6 else 3.0
        return 4.0

    def _score_shop(self, env, action: int) -> float:
        layout = _LAYOUT
        actions = env._mgr.get_available_actions()
        rs = env._mgr.run_state
        local = action - layout.shop_start
        if local == 0:
            return 0.5  # leave -- baseline so we don't get stuck if nothing affordable
        buyable = [a for a in actions if a.get("action") != "leave_shop"]
        idx = local - 1
        if not (0 <= idx < len(buyable)):
            return -1e9
        a = buyable[idx]
        price = a.get("price", 9999)
        if rs.player.gold < price:
            return -10.0
        if a.get("action") == "buy_relic":
            return 25.0
        if a.get("action") == "buy_card":
            cid = a.get("card_id", "")
            if cid in _STRONG_CARDS:
                return 15.0
            return 5.0
        if a.get("action") == "buy_potion":
            return 3.0
        if a.get("action") == "remove_card":
            return 18.0 if len(rs.player.deck) > 12 else 5.0
        return 0.0

    def _score_event(self, env, action: int) -> float:
        # Default heuristic: prefer first option (typically the "best"
        # advertised). Curated bot would inspect event_id specifically; this
        # is intentionally simple and BC will memorise per-event patterns.
        layout = _LAYOUT
        actions = env._mgr.get_available_actions()
        event_id = getattr(env._mgr._event_model, "event_id", "")
        local = action - layout.event_start
        if local < 0 or local >= len(actions):
            return -1e9
        # SapphireSeed: option 0 (Eat) heals -- prefer it when hurt
        if event_id == "SapphireSeed":
            rs = env._mgr.run_state
            hp_ratio = rs.player.current_hp / max(1, rs.player.max_hp)
            return 10.0 if local == 0 and hp_ratio < 0.85 else 4.0
        # Default: prefer earlier options slightly
        return max(0.0, 5.0 - local)

    def _score_boss_relic(self, env, action: int) -> float:
        layout = _LAYOUT
        actions = env._mgr.get_available_actions()
        pick_acts = [a for a in actions if a.get("action") == "pick_relic"]
        local = action - layout.boss_relic_start
        if 0 <= local < len(pick_acts):
            return 10.0 + (3 - local)  # prefer the first listed
        return -1e9
