# Deck guide

Six common Ironclad decks, their key cards, and the cards and relics that have synergy with them. The selection of decks follows the [archetypes on Spire Codex](https://spire-codex.com/archetypes) and the [Ironclad guide on finalboss.io](https://finalboss.io/slay-the-spire-2-how-to-build-ironclad). All win rates and scores come from runs of the agent in this repository. The example decks are won runs of the published model with that key card. `scripts/battle_log.py --card NAME --seed SEED` plays them again.

| Key card | Game plan | Win rate | Card with the highest synergy | Share of decks |
|---|---|---|---|---|
| [Dominate](#dominate) | Stack Vulnerable, then turn it into Strength | 50% | Offering +2.8 | 18% |
| [Barricade](#barricade) | Keep adding Block that no longer expires | 59% | Cascade +3.8 | 9% |
| [Feel No Pain](#feel-no-pain) | Gain Block by exhausting cards | 51% | Stoke +7.9 | 9% |
| [Demon Form](#demon-form) | Survive while Strength grows every turn | 57% | Unmovable +3.6 | 26% |
| [Rupture](#rupture) | Gain Strength from losing HP | 54% | Crimson Mantle +10.4 | 10% |
| [Perfected Strike](#perfected-strike) | High damage early, a moderate number of Strikes | 48% | Hellraiser +7.5 | 48% |

The table covers training runs that reached the bosses of Act 3. Their average win rate is 50.6%.

## Synergy score

The synergy score is the win rate a card adds to a deck with the key card minus what it adds to other decks, in percentage points. Crimson Mantle, for example, raises the win rate of most decks by about 5 points and that of Rupture decks by 16. The difference, reduced a little for sampling noise, is its synergy score with Rupture (+10.4). A card that is simply good everywhere gets a score near zero.

The scores are computed from 434,000 training runs that reached the bosses of Act 3. Runs are compared with runs from the same phase of training and with a similar number of cards and relics. Scores of rare combinations are shrunk towards zero, and combinations with fewer than 400 runs are left out. The code is in [scripts/synergy.py](../scripts/synergy.py).

As a check, the runs were split into two parts of 309,000 and 125,000 runs. For the 30 card pairs with the highest scores in one part, the difference before the reduction for noise was 4.7 points there and 4.1 points in the other part. The other way round it was 5.4 and 3.7. The results also agree with human runs on Spire Codex. Over 23 pairs of a key card and a second card, the win rates of human runs, compared within each key card, correlate with the win rates of the agent (0.82) and with its synergy scores (0.66).

Two limitations apply to all numbers on this page except the [last section](#results-by-key-card):

- The win rates come from training runs with random moves and from earlier versions of the network, and count only runs that reached the bosses of Act 3. They are meant for comparing cards with each other, not as the strength of the agent.
- The data is observational. A card can look good because it was picked in runs that were already going well.

Red bars in the figures are cards and relics with a synergy score of at least 1 that raise the win rate of the deck by at least 1 point. Blue bars have a score of −1 or less and raise it by less than 1 point. At most six cards and four relics are shown in red, and four in blue.

## Dominate

<picture><source media="(prefers-color-scheme: dark)" srcset="art/card_dominate_dark.svg"><img src="art/card_dominate_light.svg" alt="Dominate card" align="right" width="180"></picture>

Dominate applies 1 Vulnerable and then gives Strength equal to the Vulnerable on the target. Against an enemy with 3 Vulnerable it gives 4 Strength for the rest of the fight. It exhausts when played, so it is best saved until Bash, Uppercut or similar cards have stacked as much Vulnerable as possible.

The deck needs enough sources of Vulnerable. Without any besides Bash, decks with Dominate win 40%, less than decks with neither (45%). With three or four they reach 52%, and more than that adds little. Decks with Uppercut win more often (46% → 54%) and decks with Tremble less often (51% → 47%), but these cards make the same difference in other decks, so they show no synergy.

Offering, Mangle and Impervious are among the cards with the highest synergy although they have nothing to do with Vulnerable. Offering provides 2 Energy and 3 cards, which allows applying Vulnerable and playing Dominate in the same turn. Mangle lowers the enemy's Strength by 10 for a turn and Impervious gives 30 Block. Both probably make up for the lack of defense, which [guides](https://finalboss.io/slay-the-spire-2-how-to-build-ironclad) also name as the weakness of this deck. Decks with Shockwave, which makes all enemies Vulnerable, win 56%.

Unsettling Lamp doubles the effect of the first debuff card in each fight. If that card is Bash, it applies 4 Vulnerable instead of 2, and Dominate gives more Strength.

<picture><source media="(prefers-color-scheme: dark)" srcset="art/deck_dominate_dark.svg"><img src="art/deck_dominate_light.svg" alt="Synergy scores for Dominate and win rate by the number of Vulnerable cards" width="860"></picture>

<details>
<summary>Table</summary>

<!-- DOMINATE -->

| Card or relic | Synergy | Win rate without → with | Change in other decks | Runs with both |
|---|---|---|---|---|
| Offering | +2.8 | 49% → 54% | +2.0 | 15,614 |
| Mangle | +2.7 | 49% → 53% | +1.1 | 9,962 |
| Pact's End | +2.5 | 50% → 51% | −3.2 | 1,448 |
| Conflagration | +2.3 | 50% → 51% | −1.7 | 7,864 |
| Impervious | +2.2 | 49% → 53% | +1.1 | 9,591 |
| Shockwave | +2.2 | 49% → 56% | +4.3 | 8,925 |
| Unsettling Lamp (relic) | +3.3 | 50% → 51% | −2.1 | 4,463 |
| Toxic Egg (relic) | +3.0 | 49% → 58% | +5.4 | 4,257 |
| Glitter (relic) | +1.7 | 49% → 55% | +2.7 | 6,012 |
| Crossbow (relic) | +1.5 | 48% → 69% | +18.4 | 6,714 |
| Touch of Orobas (relic) | −1.3 | 50% → 39% | −6.9 | 1,500 |
| Delicate Frond (relic) | −1.2 | 50% → 39% | −6.1 | 1,275 |

<!-- end -->

</details>

<details>
<summary>Example of a winning deck</summary>

31 cards, 20 relics. Dominate was taken on floor 33. Final bosses: Aeonglass, then Test Subject. Seed 1002236.

- Attacks (10): 2 Strike, 3 Strike+, Anger+, Break+, Go for the Eyes, Mangle+, Pommel Strike+
- Skills (15): Defend, Compact+, Dominate+, Expect a Fight, Finesse+, Flame Barrier+, Offering+, 2 Shrug It Off, 3 Shrug It Off+, Supercritical+, 2 Taunt+
- Powers (5): Cruelty, Cruelty+, 2 Inflame+, Unmovable
- Other (1): Ascender's Bane
- Relics: Burning Blood, Lost Coffer, Parrying Shield, Anchor, Toxic Egg, Centennial Puzzle, Archaic Tooth, Bag of Marbles, Shuriken, Gremlin Horn, Oddly Smooth Stone, Whetstone, Delicate Frond, Meal Ticket, The Courier, Lasting Candy, Lantern, Bronze Scales, Pantograph, Red Mask

</details>

## Barricade

<picture><source media="(prefers-color-scheme: dark)" srcset="art/card_barricade_dark.svg"><img src="art/card_barricade_light.svg" alt="Barricade card" align="right" width="180"></picture>

With Barricade, Block no longer expires between turns. It costs 3 Energy, so the turn it is played is risky, but from then on unused Block accumulates. The deck is best known for finishing fights with Body Slam.

The win rate rises steadily with the number of Block cards besides Defend: 54% with two, 61% with six and 63% with nine or more. Decks without Barricade also gain from Block cards, but less.

Crimson Mantle raises the win rate from 56% to 66%. It costs 1 HP per turn and gives 7 Block, which adds up with Barricade in play. Unmovable, which doubles the first Block card of each turn, raises it from 57% to 65%. Body Slam makes a smaller difference than its reputation suggests (59% → 60%), and only 20% of the agent's Barricade decks contain it.

Cascade has the highest synergy score (58% → 64%). It plays cards from the top of the draw pile, one for each Energy spent. Several Block cards at once are no waste when the Block stays. The same is true for Panic Button, which gives 30 Block but blocks further Block from cards for two turns.

Sturdy Clamp is not worth taking here. It keeps up to 10 Block between turns and raises the win rate of other decks by 11 points, but Barricade already keeps all of it.

<picture><source media="(prefers-color-scheme: dark)" srcset="art/deck_barricade_dark.svg"><img src="art/deck_barricade_light.svg" alt="Synergy scores for Barricade and win rate by the number of Block cards" width="860"></picture>

<details>
<summary>Table</summary>

<!-- BARRICADE -->

| Card or relic | Synergy | Win rate without → with | Change in other decks | Runs with both |
|---|---|---|---|---|
| Cascade | +3.8 | 58% → 64% | +2.2 | 5,661 |
| Crimson Mantle | +3.3 | 56% → 66% | +6.5 | 11,016 |
| Offering | +2.9 | 58% → 63% | +2.4 | 7,940 |
| Panic Button | +2.7 | 58% → 64% | +2.1 | 3,645 |
| Impervious | +2.6 | 58% → 63% | +1.3 | 5,142 |
| Unmovable | +2.3 | 57% → 65% | +4.8 | 7,889 |
| Sai (relic) | +1.6 | 57% → 76% | +15.5 | 2,897 |
| White Star (relic) | +1.5 | 58% → 69% | +8.6 | 4,100 |
| Sturdy Clamp (relic) | −9.5 | 59% → 60% | +11.0 | 2,601 |
| Brimstone (relic) | −3.5 | 59% → 58% | +3.5 | 1,852 |
| The Chosen Cheese (relic) | −1.9 | 59% → 58% | +2.3 | 3,906 |
| Charon's Ashes (relic) | −1.8 | 59% → 54% | −1.2 | 1,677 |

<!-- end -->

</details>

<details>
<summary>Example of a winning deck</summary>

38 cards, 21 relics. Barricade was taken on floor 13. Final bosses: Queen, then Aeonglass. Seed 1002775.

- Attacks (13): Bash, 4 Strike, 2 Strike+, Bully, Iron Wave, Omnislice, Perfected Strike+, Tear Asunder, Uppercut
- Skills (17): 5 Defend, Cascade+, Dominate, Havoc+, Offering, Rage, Shockwave+, 5 Shrug It Off, Stoke+
- Powers (7): Aggression, Barricade+, Crimson Mantle+, Demon Form+, Inflame, Stone Armor, Unmovable+
- Other (1): Ascender's Bane
- Relics: Burning Blood, Large Capsule, White Star, Gorget, Kusarigama, Planisphere, Whetstone, Pantograph, Nutritious Soup, Ghost Seed, Ripple Basin, Captain's Wheel, Amethyst Aubergine, Book of Five Rings, Diamond Diadem, Ornamental Fan, Tungsten Rod, Venerable Tea Set, Akabeko, Lantern, Happy Flower

</details>

## Feel No Pain

<picture><source media="(prefers-color-scheme: dark)" srcset="art/card_feel_no_pain_dark.svg"><img src="art/card_feel_no_pain_light.svg" alt="Feel No Pain card" align="right" width="180"></picture>

Feel No Pain gives 3 Block whenever a card is exhausted. It needs other cards that do the exhausting.

Stoke fits it best. It exhausts the whole hand and replaces it with the same number of random cards. With four cards in hand, that is 12 Block and four new cards at once. Decks with Stoke win 61% instead of 49%. Havoc, which plays the top card of the draw pile and exhausts it, also helps.

The relics with the highest synergy are Game Piece, which draws a card whenever a Power is played, and Mummified Hand, which makes a card in hand free whenever a Power is played. Decks with Mummified Hand win 63%.

Without any card that exhausts others, Feel No Pain brings nothing (49%, compared with 51% for decks with neither). With three such cards the win rate is 56%. As [guides](https://finalboss.io/slay-the-spire-2-how-to-build-ironclad) point out, the cards needed to win the fight must not be exhausted along the way.

Dark Embrace, which guides usually list with this card, is in only about 660 of these decks (2%), because the agent rarely takes it. That is too few to judge it.

<picture><source media="(prefers-color-scheme: dark)" srcset="art/deck_feel_no_pain_dark.svg"><img src="art/deck_feel_no_pain_light.svg" alt="Synergy scores for Feel No Pain and win rate by the number of cards that exhaust other cards" width="860"></picture>

<details>
<summary>Table</summary>

<!-- FEEL_NO_PAIN -->

| Card or relic | Synergy | Win rate without → with | Change in other decks | Runs with both |
|---|---|---|---|---|
| Stoke | +7.9 | 49% → 61% | +3.5 | 7,173 |
| Havoc | +1.8 | 51% → 53% | +0.4 | 11,083 |
| Game Piece (relic) | +4.4 | 51% → 59% | +3.3 | 2,535 |
| Mummified Hand (relic) | +4.0 | 51% → 63% | +7.5 | 2,803 |
| Music Box (relic) | +1.2 | 51% → 57% | +2.4 | 2,148 |
| Regal Pillow (relic) | −1.2 | 53% → 48% | −2.5 | 9,565 |
| Nutritious Soup (relic) | −1.1 | 51% → 52% | +3.5 | 3,485 |

<!-- end -->

</details>

<details>
<summary>Example of a winning deck</summary>

29 cards, 23 relics. Feel No Pain was taken on floor 30. Final bosses: Test Subject, then Queen. Seed 1003682.

- Attacks (8): Bash, 4 Strike, Strike+, Anger+, Pommel Strike+
- Skills (13): 3 Defend, Battle Trance, 2 Colossus, Offering+, 2 Rage+, 2 Shrug It Off, Stoke+, Tremble+
- Powers (6): Demon Form+, 2 Feel No Pain, Inflame+, Stone Armor, Vicious+
- Other (2): Ascender's Bane, Clumsy
- Relics: Burning Blood, Lost Coffer, Gremlin Horn, Mummified Hand, Pen Nib, Strawberry, Bowler Hat, Nutritious Soup, Strike Dummy, Regal Pillow, Bronze Scales, Game Piece, Candelabra, Chandelier, Sturdy Clamp, Signet Ring, Reptile Trinket, Gorget, Whetstone, Self-Forming Clay, Vajra, Burning Sticks, War Paint

</details>

## Demon Form

<picture><source media="(prefers-color-scheme: dark)" srcset="art/card_demon_form_dark.svg"><img src="art/card_demon_form_light.svg" alt="Demon Form card" align="right" width="180"></picture>

Demon Form gives 3 Strength at the start of every turn. It costs 3 Energy, so the turn it is played leaves little room for anything else. After that, the deck wins by lasting long enough. The cards with synergy are therefore mostly ones that keep you alive: Unmovable (56% → 64%), Impervious and Not Yet. Fisticuffs (56% → 64%) gives Block equal to the damage dealt, so it improves with Strength. Conflagration hits four times and applies Strength to each hit.

More Block cards help, but no more than in other decks. From one to nine or more besides Defend, the win rate goes from 51% to 60% with Demon Form and from 43% to 52% without it.

Jeweled Mask puts a random Power from the deck into the hand on the first turn and makes it free. If it finds Demon Form, it saves 3 Energy and Strength grows from the first turn. The relic lowers the win rate of other decks by 4 points but raises it from 57% to 62% here.

Other sources of Strength overlap with Demon Form. Brimstone, which gives Strength to the player and the enemies, adds 6 points to other decks and costs 5 points here. Rupture has a synergy score of −3.6.

<picture><source media="(prefers-color-scheme: dark)" srcset="art/deck_demon_form_dark.svg"><img src="art/deck_demon_form_light.svg" alt="Synergy scores for Demon Form and win rate by the number of Block cards" width="860"></picture>

<details>
<summary>Table</summary>

<!-- DEMON_FORM -->

| Card or relic | Synergy | Win rate without → with | Change in other decks | Runs with both |
|---|---|---|---|---|
| Unmovable | +3.6 | 56% → 64% | +4.6 | 18,573 |
| Conflagration | +2.9 | 57% → 59% | −2.0 | 11,673 |
| Mangle | +2.7 | 57% → 61% | +1.3 | 14,367 |
| Fisticuffs | +2.5 | 56% → 64% | +5.2 | 13,322 |
| Impervious | +2.2 | 57% → 61% | +1.1 | 14,386 |
| Not Yet | +2.2 | 57% → 59% | −0.9 | 5,837 |
| Jeweled Mask (relic) | +8.3 | 57% → 62% | −3.7 | 5,879 |
| Velvet Choker (relic) | +3.5 | 57% → 59% | −3.8 | 2,047 |
| Sai (relic) | +3.2 | 56% → 75% | +14.9 | 7,838 |
| Tungsten Rod (relic) | +2.5 | 57% → 63% | +2.8 | 7,167 |
| Brimstone (relic) | −10.0 | 58% → 53% | +5.6 | 4,352 |
| Shuriken (relic) | −5.3 | 57% → 57% | +5.0 | 6,878 |
| Maul | −4.2 | 58% → 52% | −1.0 | 3,999 |
| Lord's Parasol (relic) | −3.8 | 58% → 44% | −10.0 | 5,361 |

<!-- end -->

</details>

<details>
<summary>Example of a winning deck</summary>

32 cards, 21 relics. Demon Form was taken on floor 15. Final bosses: Test Subject, then Aeonglass. Seed 1001763.

- Attacks (13): Bash, 3 Strike, Anger, Body Slam+, Cinder+, Fisticuffs, Mangle, Molten Fist+, Seeker Strike+, Spite, Uppercut+
- Skills (8): Battle Trance, 2 Impervious, Infernal Blade, Rage, Shrug It Off, Shrug It Off+, Taunt+
- Powers (10): Aggression, 3 Demon Form, Feel No Pain+, Inflame+, Juggernaut, Stone Armor, Stone Armor+, Unmovable
- Other (1): Ascender's Bane
- Relics: Burning Blood, Golden Pearl, Bronze Scales, Shovel, White Star, War Paint, Petrified Toad, Lasting Candy, Bag of Preparation, Astrolabe, Pollinous Core, Mummified Hand, Pocketwatch, Amethyst Aubergine, Throwing Axe, Bag of Marbles, Gorget, Strawberry, Gremlin Horn, Red Skull, Chandelier

</details>

## Rupture

<picture><source media="(prefers-color-scheme: dark)" srcset="art/card_rupture_dark.svg"><img src="art/card_rupture_light.svg" alt="Rupture card" align="right" width="180"></picture>

Rupture gives 1 Strength whenever you lose HP on your turn. It does nothing alone: decks with Rupture and no card that costs HP win 43%, less than decks with neither (49%). With one such card the win rate is 54%, with two 58%.

Crimson Mantle is the most important partner. It costs 1 HP and gives 7 Block every turn, and with Rupture it also gives 1 Strength every turn. It raises the win rate from 45% to 61%, the highest synergy score on this page.

Inferno lowers the win rate of other decks by 7 points and that of Rupture decks by only 1. Its synergy score is +5.2, but it is not in the table because it does not raise the win rate.

Tungsten Rod does not work with this deck. It reduces every loss of HP by 1, so Crimson Mantle no longer costs HP and Rupture does not trigger. The relic adds 4 points to other decks and costs 4 points here.

<picture><source media="(prefers-color-scheme: dark)" srcset="art/deck_rupture_dark.svg"><img src="art/deck_rupture_light.svg" alt="Synergy scores for Rupture and win rate by the number of cards that cost HP" width="860"></picture>

<details>
<summary>Table</summary>

<!-- RUPTURE -->

| Card or relic | Synergy | Win rate without → with | Change in other decks | Runs with both |
|---|---|---|---|---|
| Crimson Mantle | +10.4 | 45% → 61% | +5.3 | 23,130 |
| Demon Tongue (relic) | +1.0 | 54% → 58% | +0.4 | 1,864 |
| Tungsten Rod (relic) | −7.7 | 54% → 50% | +4.3 | 2,968 |
| Brimstone (relic) | −2.9 | 54% → 53% | +3.4 | 1,576 |
| Panic Button | −1.6 | 54% → 54% | +2.7 | 4,285 |
| Expect a Fight | −1.4 | 54% → 54% | +2.1 | 13,495 |

<!-- end -->

</details>

<details>
<summary>Example of a winning deck</summary>

33 cards, 21 relics. Rupture was taken on floor 7. Final bosses: Test Subject, then Aeonglass. Seed 1002160.

- Attacks (17): Bash, 6 Strike, Anger, Bully+, Dismantle, Feed, Fight Me!, Pommel Strike+, Stomp, 2 Twin Strike, Uppercut+
- Skills (9): Defend, Brand, Expect a Fight, Infernal Blade+, Offering+, 2 Shrug It Off, Shrug It Off+, Taunt
- Powers (6): Crimson Mantle+, Feel No Pain+, Inferno+, Rupture+, Stone Armor+, Unmovable
- Other (1): Ascender's Bane
- Relics: Burning Blood, Large Capsule, Bowler Hat, Bag of Preparation, Regal Pillow, Bag of Marbles, Stone Calendar, Amethyst Aubergine, Astrolabe, Lizard Tail, Pollinous Core, Blood Vial, Bellows, Razor Tooth, Lucky Fysh, Iron Club, Venerable Tea Set, Big Mushroom, Gremlin Horn, Pocketwatch, Pendulum

</details>

## Perfected Strike

<picture><source media="(prefers-color-scheme: dark)" srcset="art/card_perfected_strike_dark.svg"><img src="art/card_perfected_strike_light.svg" alt="Perfected Strike card" align="right" width="180"></picture>

Perfected Strike deals more damage for every card in the deck with "Strike" in its name. It is easy to find and strong from Act 1 on. The agent takes it more often than any other key card in this guide, but these decks have the lowest win rate.

Hellraiser has the highest synergy. It is a Power that plays every Strike for free as soon as it is drawn. It lowers the win rate of other decks by 3 points but raises it from 48% to 52% here. The relics with the highest synergy are Snecko Eye, Mighty Wings and Strike Dummy.

Collecting more Strikes does not raise the win rate. Not counting the starting Strikes, decks with Perfected Strike as the only Strike win 52%, with three Strikes 49% and with six 46%. Only at nine or more does it recover to 50%. Without Perfected Strike the win rate falls faster (54% with one Strike, 42% with six). Removing one to four of the starting Strikes makes little difference (48% to 50%, compared with 48%). The few decks without any of them win 56%.

<picture><source media="(prefers-color-scheme: dark)" srcset="art/deck_perfected_strike_dark.svg"><img src="art/deck_perfected_strike_light.svg" alt="Synergy scores for Perfected Strike and win rate by the number of Strikes" width="860"></picture>

<details>
<summary>Table</summary>

<!-- PERFECTED_STRIKE -->

| Card or relic | Synergy | Win rate without → with | Change in other decks | Runs with both |
|---|---|---|---|---|
| Hellraiser | +7.5 | 48% → 52% | −3.3 | 24,711 |
| Snecko Eye (relic) | +5.1 | 47% → 71% | +17.9 | 10,723 |
| Mighty Wings (relic) | +4.1 | 48% → 51% | −1.3 | 17,906 |
| Strike Dummy (relic) | +1.5 | 48% → 49% | −0.1 | 63,408 |
| Glitter (relic) | +1.2 | 48% → 52% | +2.3 | 17,296 |
| Uproar | −2.0 | 48% → 46% | +3.2 | 1,373 |
| Maul | −1.6 | 49% → 45% | −1.5 | 6,780 |
| Pomander (relic) | −1.1 | 49% → 43% | −2.6 | 3,197 |
| Conflagration | −1.0 | 49% → 47% | −0.6 | 21,654 |

<!-- end -->

</details>

<details>
<summary>Example of a winning deck</summary>

34 cards, 17 relics. Perfected Strike was taken on floor 7. Final bosses: Queen, then Aeonglass. Seed 1000260.

- Attacks (14): Bash, 5 Strike, Beam Cell+, FTL, Fight Me!+, Fisticuffs, Perfected Strike, 2 Pommel Strike, Twin Strike
- Skills (12): 3 Defend, 2 Colossus, Evil Eye+, Expect a Fight, 2 Shrug It Off, 3 Taunt
- Powers (5): Aggression+, Echo Form, Hellraiser+, 2 Stone Armor+
- Other (3): Ascender's Bane, 2 Clumsy
- Relics: Burning Blood, Stone Humidifier, Ripple Basin, Meal Ticket, Potion Belt, Bag of Marbles, Pael's Legion, Strike Dummy, Strawberry, The Courier, Music Box, Meat on the Bone, Centennial Puzzle, Tiny Mailbox, Mighty Wings, Chandelier, Anchor

</details>

## Other combinations

Of 7,963 pairs of cards, 3% have a score above 1 and only 34 have a score above 3. Rupture with Crimson Mantle is the highest. The table lists some other pairs, relics included, for which the reason is clear. The calculation does not know the effects of the cards. It only sees which decks won.

| Pair | Synergy | Win rate without → with | Reason |
|---|---|---|---|
| Hellraiser + Iron Club (relic) | +9.5 | 51% → 60% | Draws a card for every four played, and drawn Strikes are played at once |
| Juggernaut + Daughter of the Wind (relic) | +9.0 | 51% → 67% | Every attack gives 1 Block, and each time Juggernaut deals damage |
| Stoke + Runic Pyramid (relic) | +9.0 | 54% → 72% | The hand is kept between turns, so more cards are exhausted and replaced |
| Hellraiser + Pommel Strike | +6.7 | 47% → 52% | Played for free, and draws another card |
| Juggernaut + Crimson Mantle | +5.5 | 48% → 61% | Block every turn means damage every turn |
| Battle Trance + Fiddle (relic) | −13.2 | 53% → 49% | Fiddle prevents drawing cards during the turn |
| Offering + Fiddle (relic) | −10.2 | 53% → 47% | The 3 cards of Offering are not drawn |
| Offering + Velvet Choker (relic) | −9.0 | 53% → 42% | Only six cards can be played per turn |

## Results by key card

The published model was run with 13 different key cards, on 300 seeds each. The win rate without a key card is from the same seeds.

| Key card | Win rate | Without a key card | Key card in the final deck | Of these, with a synergy card |
|---|---|---|---|---|
| Barricade | 67% | 68% | 22% | 82% |
| Body Slam | 67% | 72% | 83% | 95% |
| Burning Pact | 67% | 69% | 22% | – |
| Corruption | 69% | 70% | 1% | – |
| Demon Form | 69% | 68% | 28% | 88% |
| Dominate | 68% | 68% | 30% | 70% |
| Feel No Pain | 67% | 70% | 56% | 78% |
| Juggling | 66% | 68% | 51% | – |
| Offering | 72% | 71% | 24% | 54% |
| Perfected Strike | 67% | 69% | 85% | 87% |
| Rupture | 66% | 70% | 50% | 50% |
| Second Wind | 69% | 70% | 31% | – |
| Vicious | 69% | 72% | 49% | 98% |
| All 13 | 67.9% | 69.6% | 41% | 81% |

Playing with a key card costs 1.7 points on average (±0.5). For a single card the standard error is up to 2.7 points, so most of the differences between cards are within the noise.

- Rare cards such as Barricade and Demon Form are not offered in most runs.
- Corruption is an Ancient card. It does not appear in rewards or shops and only comes from the relic Dusty Tome, which Darv offers. Break is similar and comes from Archaic Tooth, which Orobas offers.
- The last column is the share of the decks with the key card that also have one of its synergy cards. These are the cards that [partners.json](../sts2_env/game/partners.json) lists for the key card. It lists none for Burning Pact, Corruption and Second Wind, and only relics for Juggling. The last row covers the nine other key cards. In decks that contain the same cards without a key card, the share is 76%.

The per-run results are in [results/eval](../results/eval/key_cards_13x300_v115.jsonl.gz). To repeat the measurement (about 5 minutes on an RTX 4080 SUPER):

```bash
.venv/Scripts/python scripts/eval_promise.py models/ironclad_a10.pt output/key_cards.jsonl.gz --conds own --seeds 0:4800 --per-card 300 \
  --cards RUPTURE,BODY_SLAM,FEEL_NO_PAIN,DEMON_FORM,PERFECTED_STRIKE,JUGGLING,VICIOUS,BARRICADE,CORRUPTION,SECOND_WIND,BURNING_PACT,OFFERING,DOMINATE
```
