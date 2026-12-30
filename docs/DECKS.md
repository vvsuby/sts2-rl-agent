# Deck guide

Six common Ironclad decks, their key cards, and the cards and relics that have synergy with them. The selection of decks follows the [archetypes on Spire Codex](https://spire-codex.com/archetypes) and the [Ironclad guide on finalboss.io](https://finalboss.io/slay-the-spire-2-how-to-build-ironclad). All win rates and scores come from runs of the agent in this repository. The example decks are won runs of the published model with that key card. `scripts/battle_log.py --card NAME --seed SEED` plays them again. To see how well one of your own runs built such a deck, name the same card in a [review](TUTOR.md).

| Key card | Game plan | Win rate | Card with the highest synergy | Share of all decks with this card |
|---|---|---|---|---|
| [Dominate](#dominate) | Stack Vulnerable, then turn it into Strength | 60% | Conflagration +3.0 | 17% |
| [Barricade](#barricade) | Keep adding Block that no longer expires | 67% | Cascade +2.6 | 10% |
| [Feel No Pain](#feel-no-pain) | Gain Block by exhausting cards | 64% | Stoke +6.9 | 12% |
| [Demon Form](#demon-form) | Survive while Strength grows every turn | 66% | Unmovable +2.4 | 25% |
| [Rupture](#rupture) | Gain Strength from losing HP | 64% | Crimson Mantle +8.4 | 10% |
| [Perfected Strike](#perfected-strike) | High damage early, a moderate number of Strikes | 58% | Hellraiser +5.7 | 42% |

The table covers training runs that reached the bosses of Act 3. Their average win rate is 60.6%.

## Synergy score

The synergy score is the win rate a card adds to a deck with the key card minus what it adds to other decks, in percentage points. Crimson Mantle, for example, raises the win rate of most decks by about 5 points and that of Rupture decks by 13. The difference, reduced a little for sampling noise, is its synergy score with Rupture (+8.4). A card that is simply good everywhere gets a score near zero.

The scores are computed from 1,177,918 training runs that reached the bosses of Act 3. Runs are compared with runs from the same phase of training and with a similar number of cards and relics. Scores of rare combinations are shrunk towards zero, and combinations with fewer than 400 runs are left out. The code is in [scripts/synergy.py](../scripts/synergy.py).

As a check, the scores were first computed from 431,000 runs up to 640 million training steps and then compared with 328,000 runs from 790 to 1,090 million steps, in which the agent won clearly more often (64.7% instead of 50.6%). The 33 card pairs with a score of 3 or more had an average of 4.3 in the earlier runs and 3.5 in the later ones, and the sign was the same for all of them. For 65 pairs of a card and a relic with a score of −3 or less, the averages were −4.7 and −4.5.

The earlier scores also agree with human runs on Spire Codex. Over 23 pairs of a key card and a second card, the win rates of human runs, compared within each key card, correlate with the win rates of the agent (0.82) and with its synergy scores (0.66).

Two limitations apply to all numbers on this page except the [last section](#results-by-key-card):

- The win rates come from training runs, in which the agent deliberately varied its moves, and from earlier, weaker versions of the network, and count only runs that reached the bosses of Act 3. They are meant for comparing cards with each other, not as the strength of the agent.
- The data is observational. A card can look good because it was picked in runs that were already going well.

Red bars in the figures are cards and relics with a synergy score of at least 1 that raise the win rate of the deck by at least 1 point. Blue bars have a score of −1 or less and raise it by less than 1 point. At most six cards and four relics are shown in red, and four in blue.

## Dominate

<picture><source media="(prefers-color-scheme: dark)" srcset="art/card_dominate_dark.svg"><img src="art/card_dominate_light.svg" alt="Dominate card" align="right" width="180"></picture>

Dominate applies 1 Vulnerable and then gives Strength equal to the Vulnerable on the target. Against an enemy with 3 Vulnerable it gives 4 Strength for the rest of the fight. It exhausts when played, so it is best saved until Bash, Uppercut or similar cards have stacked as much Vulnerable as possible.

The deck needs enough sources of Vulnerable. Without any besides Bash, decks with Dominate win 51%, less than decks with neither (56%). With three they reach 61%, and more than that adds little. Decks with Uppercut win more often (56% → 63%) and decks with Tremble less often (61% → 57%), but these cards make almost the same difference in other decks, so they show no synergy.

Offering and Impervious are among the cards with the highest synergy although they have nothing to do with Vulnerable. Offering provides 2 Energy and 3 cards, which allows applying Vulnerable and playing Dominate in the same turn. Impervious gives 30 Block and probably makes up for the lack of defense, which [guides](https://finalboss.io/slay-the-spire-2-how-to-build-ironclad) also name as the weakness of this deck. Conflagration hits four times, and the Strength from Dominate counts for every hit. Decks with Shockwave, which makes all enemies Vulnerable, win 65%.

Unsettling Lamp doubles the effect of the first debuff card in each fight. If that card is Bash, it applies 4 Vulnerable instead of 2, and Dominate gives more Strength.

<picture><source media="(prefers-color-scheme: dark)" srcset="art/deck_dominate_dark.svg"><img src="art/deck_dominate_light.svg" alt="Synergy scores for Dominate and win rate by the number of Vulnerable cards" width="860"></picture>

<details>
<summary>Table</summary>

<!-- DOMINATE -->

| Card or relic | Synergy | Win rate without → with | Change in other decks | Runs with both |
|---|---|---|---|---|
| Conflagration | +3.0 | 60% → 61% | −1.9 | 20,231 |
| Pact's End | +3.0 | 60% → 61% | −2.4 | 3,794 |
| Offering | +2.8 | 59% → 64% | +2.0 | 42,501 |
| Shockwave | +2.7 | 59% → 65% | +3.5 | 23,634 |
| Impervious | +2.5 | 59% → 62% | +0.4 | 26,131 |
| Cruelty | +2.0 | 59% → 62% | +1.5 | 45,405 |
| Toxic Egg (relic) | +3.3 | 59% → 68% | +4.8 | 10,894 |
| Unsettling Lamp (relic) | +3.3 | 60% → 61% | −2.2 | 12,042 |
| Glitter (relic) | +3.1 | 59% → 64% | +1.4 | 15,884 |
| Bing Bong (relic) | +1.8 | 59% → 67% | +5.0 | 3,580 |
| Delicate Frond (relic) | −2.1 | 60% → 51% | −5.4 | 3,109 |
| Black Star (relic) | −1.0 | 60% → 50% | −5.7 | 993 |
| Demon Tongue (relic) | −1.0 | 60% → 59% | +1.0 | 9,165 |

<!-- end -->

</details>

<details>
<summary>Example of a winning deck</summary>

29 cards, 22 relics. Dominate was taken on floor 9. Final bosses: Queen, then Test Subject. Seed 1003036.

- Attacks (16): Bash, 5 Strike, Anger, Bludgeon, Dramatic Entrance, Fight Me!, Flash of Steel, 2 Iron Wave, Mangle, Molten Fist+, Thrash
- Skills (10): 2 Defend, Dominate, Havoc+, Not Yet, Primal Force, Shrug It Off, Stoke+, 2 Taunt
- Powers (1): Prowess+
- Other (2): Ascender's Bane, Clumsy
- Relics: Burning Blood, Stone Humidifier, Regal Pillow, Mango, Beating Remnant, Potion Belt, Book of Five Rings, Pumpkin Candle, Bag of Marbles, Anchor, Stone Cracker, Red Mask, Music Box, Mighty Wings, Orichalcum???, Strike Dummy???, Mango???, Venerable Tea Set???, Meal Ticket, Pen Nib, Lantern, Vajra

</details>

## Barricade

<picture><source media="(prefers-color-scheme: dark)" srcset="art/card_barricade_dark.svg"><img src="art/card_barricade_light.svg" alt="Barricade card" align="right" width="180"></picture>

With Barricade, Block no longer expires between turns. It costs 3 Energy, so the turn it is played is risky, but from then on unused Block accumulates. The deck is best known for finishing fights with Body Slam.

The win rate rises steadily with the number of Block cards besides Defend: 63% with two, 69% with six and 71% with nine or more. Decks without Barricade gain almost as much from Block cards.

Crimson Mantle raises the win rate from 65% to 73%. It costs 1 HP per turn and gives 7 Block, which adds up with Barricade in play. Unmovable, which doubles the first Block card of each turn, raises it from 66% to 72%. Body Slam makes a smaller difference than its reputation suggests (67% → 68%), and only 21% of the agent's Barricade decks contain it.

Cascade (67% → 71%) plays cards from the top of the draw pile, one for each Energy spent. Several Block cards at once are no waste when the Block stays. The same is true for Panic Button (67% → 71%), which gives 30 Block but prevents further Block from cards for two turns.

Sturdy Clamp is not worth taking here. It keeps up to 10 Block between turns and raises the win rate of other decks by 9 points, but Barricade already keeps all of it.

<picture><source media="(prefers-color-scheme: dark)" srcset="art/deck_barricade_dark.svg"><img src="art/deck_barricade_light.svg" alt="Synergy scores for Barricade and win rate by the number of Block cards" width="860"></picture>

<details>
<summary>Table</summary>

<!-- BARRICADE -->

| Card or relic | Synergy | Win rate without → with | Change in other decks | Runs with both |
|---|---|---|---|---|
| Cascade | +2.6 | 67% → 71% | +1.4 | 16,433 |
| Panic Button | +2.4 | 67% → 71% | +1.4 | 10,805 |
| Crimson Mantle | +2.2 | 65% → 73% | +6.0 | 32,158 |
| Impervious | +2.2 | 67% → 70% | +0.7 | 15,943 |
| Offering | +1.7 | 66% → 71% | +2.5 | 24,328 |
| Mangle | +1.4 | 67% → 70% | +1.0 | 15,514 |
| Pael's Legion (relic) | +2.6 | 67% → 72% | +1.8 | 7,931 |
| Sai (relic) | +1.6 | 66% → 82% | +14.2 | 8,501 |
| Sturdy Clamp (relic) | −8.8 | 67% → 68% | +9.3 | 7,461 |
| Brimstone (relic) | −3.8 | 67% → 66% | +3.0 | 4,893 |
| Looming Fruit (relic) | −2.5 | 68% → 62% | −2.2 | 4,754 |
| Mighty Wings (relic) | −2.3 | 67% → 66% | +1.2 | 9,783 |

<!-- end -->

</details>

<details>
<summary>Example of a winning deck</summary>

40 cards, 28 relics. Barricade was taken on floor 22. Final bosses: Aeonglass, then Queen. Seed 1001015.

- Attacks (14): Bash, 4 Strike, 2 Strike+, Body Slam, Bully, Iron Wave+, 2 Perfected Strike, Twin Strike, Uppercut+
- Skills (15): 4 Defend, 2 Colossus, Expect a Fight, 2 Offering, Primal Force+, Shrug It Off, 3 Taunt, Taunt+
- Powers (10): Barricade+, Crimson Mantle+, 2 Cruelty+, 2 Inflame+, Juggling+, Stampede, Stone Armor+, Unmovable
- Other (1): Ascender's Bane
- Relics: Burning Blood, Large Capsule, Whetstone, Bag of Preparation, Unsettling Lamp, Sturdy Clamp, Lantern, Kusarigama, Prayer Wheel, Gorget, Nutritious Soup, Chandelier, Strike Dummy, Akabeko, Nunchaku, Diamond Diadem, History Course, Membership Card, Red Mask, Happy Flower???, Anchor???, Strike Dummy???, Lee's Waffle???, Blood Vial???, Book of Five Rings, Sparkling Rouge, Stone Cracker, The Courier

</details>

## Feel No Pain

<picture><source media="(prefers-color-scheme: dark)" srcset="art/card_feel_no_pain_dark.svg"><img src="art/card_feel_no_pain_light.svg" alt="Feel No Pain card" align="right" width="180"></picture>

Feel No Pain gives 3 Block whenever a card is exhausted. It needs other cards that do the exhausting.

Stoke fits it best. It exhausts the whole hand and replaces it with the same number of random cards. With four cards in hand, that is 12 Block and four new cards at once. Decks with Stoke win 70% instead of 59%.

Among the relics, Music Box has the highest synergy. It makes a copy of the first Attack of each turn, and a copy that is not played is exhausted at the end of the turn. Game Piece, which draws a card whenever a Power is played, and Mummified Hand, which makes a card in hand free whenever a Power is played, follow. Decks with Mummified Hand win 72%.

Without any card that exhausts others, Feel No Pain does not help (59%, compared with 60% for decks with neither). With three such cards the win rate is 68%. As [guides](https://finalboss.io/slay-the-spire-2-how-to-build-ironclad) point out, the cards needed to win the fight must not be exhausted along the way.

Dark Embrace, which guides usually list with this card, is in only 2,622 of these decks (2%), because the agent rarely takes it. That is too few to judge it.

<picture><source media="(prefers-color-scheme: dark)" srcset="art/deck_feel_no_pain_dark.svg"><img src="art/deck_feel_no_pain_light.svg" alt="Synergy scores for Feel No Pain and win rate by the number of cards that exhaust other cards" width="860"></picture>

<details>
<summary>Table</summary>

<!-- FEEL_NO_PAIN -->

| Card or relic | Synergy | Win rate without → with | Change in other decks | Runs with both |
|---|---|---|---|---|
| Stoke | +6.9 | 59% → 70% | +3.6 | 60,602 |
| Metamorphosis | +4.8 | 64% → 65% | −6.5 | 796 |
| Blade of Ink | +1.2 | 64% → 72% | +2.5 | 575 |
| Havoc | +1.1 | 63% → 65% | +0.8 | 41,383 |
| Master of Strategy | +1.1 | 64% → 65% | −1.2 | 3,126 |
| Production | +1.0 | 64% → 65% | −0.8 | 5,805 |
| Music Box (relic) | +3.1 | 63% → 69% | +2.5 | 8,433 |
| Game Piece (relic) | +1.6 | 63% → 68% | +2.8 | 10,052 |
| Mummified Hand (relic) | +1.4 | 63% → 72% | +6.8 | 11,286 |
| Fiddle (relic) | +1.3 | 64% → 68% | +3.0 | 8,275 |
| Brimstone (relic) | −4.1 | 64% → 63% | +3.1 | 7,831 |
| Nutritious Soup (relic) | −2.7 | 64% → 64% | +3.3 | 12,437 |
| Hellraiser | −2.4 | 64% → 62% | +0.6 | 9,263 |
| Fight Me! | −1.9 | 64% → 64% | +2.5 | 59,534 |

<!-- end -->

</details>

<details>
<summary>Example of a winning deck</summary>

30 cards, 22 relics. Feel No Pain was taken on floor 15. Final bosses: Queen, then Aeonglass. Seed 1000002.

- Attacks (16): 3 Strike, 2 Strike+, Anger, Break+, Cinder+, Conflagration, Pillage+, Setup Strike+, 2 Tear Asunder, Thunderclap, Twin Strike, Uppercut+
- Skills (10): Defend, 2 Colossus, Colossus+, Expect a Fight+, Havoc+, Panic Button, 3 Shrug It Off
- Powers (3): Feel No Pain, Prowess+, Vicious+
- Other (1): Ascender's Bane
- Relics: Burning Blood, Neow's Sacrifice, Pendulum, Sword of Jade, Vajra, Pocketwatch, Anchor, Archaic Tooth, Blood Vial, Bag of Marbles, Venerable Tea Set, Centennial Puzzle, Whispering Earring, Planisphere, Whetstone, Strawberry, Happy Flower???, Mango???, Strike Dummy???, Lee's Waffle???, Orichalcum???, Blood Vial???

</details>

## Demon Form

<picture><source media="(prefers-color-scheme: dark)" srcset="art/card_demon_form_dark.svg"><img src="art/card_demon_form_light.svg" alt="Demon Form card" align="right" width="180"></picture>

Demon Form gives 3 Strength at the start of every turn. It costs 3 Energy, so the turn it is played leaves little room for anything else. After that, the deck wins by lasting long enough. The cards with synergy are therefore mostly ones that keep you alive: Unmovable (65% → 72%), Mangle, Impervious and Not Yet. Fisticuffs (66% → 72%) gives Block equal to the damage dealt, so it improves with Strength. Conflagration hits four times and applies Strength to each hit.

More Block cards help, but no more than in other decks. From one to nine or more besides Defend, the win rate goes from 61% to 69% with Demon Form and from 53% to 62% without it.

Jeweled Mask puts a random Power from the deck into the hand on the first turn and makes it free. If it finds Demon Form, it saves 3 Energy and Strength grows from the first turn. The relic lowers the win rate of other decks by 3 points but raises it from 66% to 70% here.

Other sources of Strength overlap with Demon Form. Brimstone, which gives Strength to the player and the enemies, adds 5 points to other decks and costs 5 points here. Rupture has a synergy score of −3.5.

<picture><source media="(prefers-color-scheme: dark)" srcset="art/deck_demon_form_dark.svg"><img src="art/deck_demon_form_light.svg" alt="Synergy scores for Demon Form and win rate by the number of Block cards" width="860"></picture>

<details>
<summary>Table</summary>

<!-- DEMON_FORM -->

| Card or relic | Synergy | Win rate without → with | Change in other decks | Runs with both |
|---|---|---|---|---|
| Unmovable | +2.4 | 65% → 72% | +4.2 | 53,567 |
| Impervious | +2.2 | 66% → 69% | +0.4 | 41,152 |
| Fisticuffs | +2.1 | 66% → 72% | +4.6 | 35,931 |
| Not Yet | +2.1 | 66% → 68% | −0.7 | 17,732 |
| Mangle | +1.9 | 66% → 69% | +0.8 | 40,130 |
| Cascade | +1.8 | 66% → 69% | +1.3 | 43,360 |
| Jeweled Mask (relic) | +7.0 | 66% → 70% | −3.4 | 17,032 |
| Velvet Choker (relic) | +6.8 | 66% → 68% | −5.3 | 4,479 |
| Diamond Diadem (relic) | +2.6 | 66% → 67% | −1.8 | 16,592 |
| Stone Humidifier (relic) | +2.5 | 66% → 72% | +3.7 | 15,320 |
| Brimstone (relic) | −9.9 | 67% → 62% | +5.0 | 11,128 |
| Toasty Mittens (relic) | −8.0 | 67% → 52% | −5.0 | 1,444 |
| Shuriken (relic) | −5.0 | 66% → 66% | +4.8 | 18,737 |
| Jewelry Box (relic) | −4.0 | 67% → 57% | −4.7 | 3,381 |

<!-- end -->

</details>

<details>
<summary>Example of a winning deck</summary>

34 cards, 22 relics. Demon Form was taken on floor 17. Final bosses: Test Subject, then Aeonglass. Seed 1001795.

- Attacks (17): Bash, 4 Strike, Strike+, Anger+, Assassinate, Fisticuffs+, Iron Wave, Iron Wave+, Mangle+, Molten Fist, Pommel Strike, Rampage, Sword Boomerang, Unrelenting
- Skills (10): Defend, Defend+, Discovery, Expect a Fight, Impervious, Second Wind+, Shockwave+, Shrug It Off, 2 Taunt+
- Powers (6): Demon Form+, Inflame+, Mayhem+, Stone Armor+, Unmovable+, Vicious
- Other (1): Ascender's Bane
- Relics: Burning Blood, Lava Rock, Orichalcum, Pantograph, Girya, Tiny Mailbox, Toy Box, The Courier, Prayer Wheel, Potion Belt, Lizard Tail, Meal Ticket, Gremlin Horn, Frozen Egg, Ornamental Fan, Venerable Tea Set, Art of War, Glitter, Permafrost, Lantern, Pear, Vexing Puzzlebox

</details>

## Rupture

<picture><source media="(prefers-color-scheme: dark)" srcset="art/card_rupture_dark.svg"><img src="art/card_rupture_light.svg" alt="Rupture card" align="right" width="180"></picture>

Rupture gives 1 Strength whenever you lose HP on your turn. It does nothing alone: decks with Rupture and no card that costs HP win 53%, less than decks with neither (58%). With one such card the win rate is 64%, with two 67%.

Crimson Mantle is the most important partner. It costs 1 HP and gives 7 Block every turn, and with Rupture it also gives 1 Strength every turn. It raises the win rate from 56% to 69%, the highest synergy score of all pairs of cards.

Inferno lowers the win rate of other decks by 7 points and that of Rupture decks by only 1. Its synergy score is +5.5, but it is not in the table because it does not raise the win rate.

Tungsten Rod does not work with this deck. It reduces every loss of HP by 1, so Crimson Mantle no longer costs HP and Rupture does not trigger. The relic adds 4 points to other decks and costs 3 points here.

<picture><source media="(prefers-color-scheme: dark)" srcset="art/deck_rupture_dark.svg"><img src="art/deck_rupture_light.svg" alt="Synergy scores for Rupture and win rate by the number of cards that cost HP" width="860"></picture>

<details>
<summary>Table</summary>

<!-- RUPTURE -->

| Card or relic | Synergy | Win rate without → with | Change in other decks | Runs with both |
|---|---|---|---|---|
| Crimson Mantle | +8.4 | 56% → 69% | +5.0 | 75,147 |
| Demon Tongue (relic) | +2.2 | 64% → 67% | +0.4 | 5,363 |
| Diamond Diadem (relic) | +2.0 | 64% → 65% | −1.2 | 6,332 |
| Gambling Chip (relic) | +1.1 | 64% → 66% | +0.7 | 7,321 |
| Tungsten Rod (relic) | −6.1 | 64% → 61% | +3.5 | 7,783 |
| Brimstone (relic) | −4.9 | 64% → 62% | +3.0 | 4,200 |
| Wing Charm (relic) | −3.9 | 64% → 51% | −6.2 | 910 |
| Storybook (relic) | −3.2 | 64% → 44% | −12.4 | 531 |

<!-- end -->

</details>

<details>
<summary>Example of a winning deck</summary>

29 cards, 15 relics. Rupture was taken on floor 14. Final bosses: Aeonglass, then Queen. Seed 1001984.

- Attacks (9): Bash+, 3 Strike, Strike+, Dismantle, Sword Boomerang, Unrelenting+, Uppercut
- Skills (15): 2 Defend, Battle Trance, Brand+, Colossus, Colossus+, Dark Shackles, Expect a Fight+, Rage+, 3 Shrug It Off, 2 Taunt, Tremble
- Powers (4): Crimson Mantle+, Demon Form+, Rupture, Stone Armor+
- Other (1): Ascender's Bane
- Relics: Burning Blood, Neow's Sacrifice, Red Skull, Whetstone, Oddly Smooth Stone, Red Mask, Radiant Pearl, Centennial Puzzle, Lasting Candy, Sturdy Clamp, Horn Cleat, Pantograph, Fiddle, Vajra, Mercury Hourglass

</details>

## Perfected Strike

<picture><source media="(prefers-color-scheme: dark)" srcset="art/card_perfected_strike_dark.svg"><img src="art/card_perfected_strike_light.svg" alt="Perfected Strike card" align="right" width="180"></picture>

Perfected Strike deals more damage for every card in the deck with "Strike" in its name. It is easy to find and strong from Act 1 on. The agent takes it more often than any other key card in this guide, but these decks have the lowest win rate.

Hellraiser has the highest synergy. It is a Power that plays every Strike for free as soon as it is drawn. It lowers the win rate of other decks by 3 points but raises it from 58% to 61% here. The relics with the highest synergy are Snecko Eye and Mighty Wings.

Collecting more Strikes does not raise the win rate. Not counting the starting Strikes, decks with Perfected Strike as the only Strike win 62%, with three Strikes 59% and with six 56%. Only at nine or more does it recover to 58%. Without Perfected Strike the win rate falls faster (64% with one Strike, 52% with six). Removing one to four of the starting Strikes makes little difference (58% to 60%, compared with 58%). The few decks without any of them win 64%.

<picture><source media="(prefers-color-scheme: dark)" srcset="art/deck_perfected_strike_dark.svg"><img src="art/deck_perfected_strike_light.svg" alt="Synergy scores for Perfected Strike and win rate by the number of Strikes" width="860"></picture>

<details>
<summary>Table</summary>

<!-- PERFECTED_STRIKE -->

| Card or relic | Synergy | Win rate without → with | Change in other decks | Runs with both |
|---|---|---|---|---|
| Hellraiser | +5.7 | 58% → 61% | −2.6 | 57,394 |
| Stoke | +1.0 | 57% → 63% | +4.8 | 95,768 |
| Calamity | +1.0 | 58% → 64% | +4.5 | 16,824 |
| Snecko Eye (relic) | +4.1 | 57% → 77% | +15.4 | 28,519 |
| Mighty Wings (relic) | +3.4 | 58% → 61% | −0.6 | 43,921 |
| Intimidating Helmet (relic) | +2.1 | 58% → 67% | +7.2 | 38,818 |
| History Course (relic) | +1.8 | 57% → 72% | +13.0 | 36,339 |
| Maul | −3.2 | 59% → 56% | +1.1 | 18,198 |
| Pomander (relic) | −2.3 | 58% → 54% | −1.7 | 6,381 |
| Piercing Wail | −1.9 | 58% → 54% | +1.1 | 1,176 |
| Pact's End | −1.5 | 58% → 56% | −0.8 | 9,292 |

<!-- end -->

</details>

<details>
<summary>Example of a winning deck</summary>

31 cards, 22 relics. Perfected Strike was taken on floor 7. Final bosses: Queen, then Aeonglass. Seed 1003092.

- Attacks (11): Bash, 5 Strike, Exterminate, Perfected Strike, Pommel Strike+, Twin Strike+, Uppercut+
- Skills (14): 2 Defend, 4 Battle Trance, Cascade+, 2 Colossus, Primal Force+, Shrug It Off, Stoke+, Taunt, Taunt+
- Powers (3): Crimson Mantle+, Rupture, Stone Armor
- Other (3): Ascender's Bane, 2 Greed
- Relics: Burning Blood, Cursed Pearl, Vajra, Toolbox, Bag of Preparation, Intimidating Helmet, Happy Flower, Glass Eye, Ember Tea, Bag of Marbles, Anchor, Book of Five Rings, Pen Nib, Permafrost, Looming Fruit, History Course, Dragon Fruit, Venerable Tea Set, Strike Dummy, Regal Pillow, Bellows, Red Mask

</details>

## Other combinations

Of 12,852 pairs of cards, 3% have a score above 1 and only 29 have a score above 3. Rupture with Crimson Mantle is the highest. The table lists some other pairs, relics included, for which the reason is clear. The calculation does not know the effects of the cards. It only sees which decks won.

| Pair | Synergy | Win rate without → with | Reason |
|---|---|---|---|
| Hellraiser + Iron Club (relic) | +8.8 | 60% → 68% | Draws a card for every four played, and drawn Strikes are played at once |
| Juggernaut + Daughter of the Wind (relic) | +7.0 | 60% → 73% | Every attack gives 1 Block, and each time Juggernaut deals damage |
| Stoke + Runic Pyramid (relic) | +6.5 | 64% → 79% | The hand is kept between turns, so more cards are exhausted and replaced |
| Hellraiser + Pommel Strike | +6.6 | 57% → 62% | Played for free, and draws another card |
| Juggernaut + Crimson Mantle | +4.0 | 59% → 69% | Block every turn means damage every turn |
| Battle Trance + Fiddle (relic) | −11.0 | 63% → 60% | Fiddle prevents drawing cards during the turn |
| Offering + Fiddle (relic) | −8.8 | 63% → 58% | The 3 cards of Offering are not drawn |
| Offering + Velvet Choker (relic) | −10.4 | 63% → 51% | Only six cards can be played per turn |

## Results by key card

The published model was run with 13 different key cards on 2,400 seeds each. The win rate without a key card is from the same seeds.

| Key card | Win rate | Without a key card | Key card in the final deck | Of these, with a synergy card |
|---|---|---|---|---|
| Barricade | 82.1% | 82.8% | 27% | 77% |
| Body Slam | 78.8% | 82.8% | 87% | 93% |
| Burning Pact | 78.7% | 79.8% | 51% | – |
| Corruption | 79.8% | 79.8% | 0% | – |
| Demon Form | 82.4% | 82.8% | 30% | 86% |
| Dominate | 79.0% | 79.8% | 28% | 72% |
| Feel No Pain | 78.5% | 79.8% | 61% | 66% |
| Juggling | 79.1% | 82.8% | 60% | – |
| Offering | 81.8% | 82.8% | 30% | 62% |
| Perfected Strike | 79.0% | 79.8% | 85% | 82% |
| Rupture | 77.0% | 79.8% | 61% | 34% |
| Second Wind | 82.3% | 82.8% | 49% | – |
| Vicious | 78.3% | 79.8% | 61% | 97% |
| All 13 | 79.8% | 81.2% | 48% | 76% |

Playing with one of these key cards costs 1.4 points on average (±0.2). For a single card the standard error of the difference is about 0.6 points.

- Rare cards such as Barricade and Demon Form are not offered in most runs.
- Corruption is an Ancient card. It does not appear in rewards or shops and only comes from the relic Dusty Tome, which Darv offers. Break is similar and comes from Archaic Tooth, which Orobas offers.
- The last column is the share of the decks with the key card that also have one of its synergy cards. These are the cards that [partners.json](../sts2_env/game/partners.json) lists for the key card. Where it lists no card, the column is empty. In decks that contain the same cards without a key card being named, the average share is 80%.

All 82 cards that can be named as key card were run on 600 seeds each. Naming a key card costs 1.2 points on average (±0.2). For a single card the standard error is about 1.2 points, so most differences between cards in this table are within the noise.

<details>
<summary>All 82 key cards</summary>

| Key card | Win rate | Without a key card | Key card in the final deck | Of these, with a synergy card |
|---|---|---|---|---|
| Aggression | 78.7% | 78.8% | 30% | 74% |
| Anger | 81.2% | 81.7% | 86% | 47% |
| Armaments | 78.7% | 81.2% | 89% | 32% |
| Ashen Strike | 83.5% | 84.7% | 52% | 35% |
| Barricade | 79.0% | 80.7% | 25% | 72% |
| Battle Trance | 85.7% | 84.8% | 57% | 52% |
| Blood Wall | 73.0% | 78.3% | 88% | 26% |
| Bloodletting | 79.5% | 80.2% | 52% | 39% |
| Bludgeon | 79.2% | 78.8% | 52% | 47% |
| Body Slam | 78.7% | 81.7% | 84% | 93% |
| Brand | 80.3% | 81.2% | 25% | 41% |
| Break | 83.3% | 84.7% | 12% | 39% |
| Breakthrough | 77.2% | 80.7% | 74% | 30% |
| Bully | 84.2% | 84.8% | 56% | – |
| Burning Pact | 75.8% | 78.3% | 50% | – |
| Cascade | 78.8% | 80.2% | 29% | 69% |
| Cinder | 78.3% | 78.8% | 84% | 28% |
| Colossus | 81.8% | 81.7% | 53% | 90% |
| Conflagration | 79.7% | 81.2% | 28% | 22% |
| Corruption | 84.7% | 84.7% | 0% | – |
| Crimson Mantle | 81.3% | 80.7% | 28% | 67% |
| Cruelty | 84.3% | 84.8% | 60% | 87% |
| Dark Embrace | 77.5% | 78.3% | 16% | 28% |
| Demon Form | 79.2% | 80.2% | 30% | 84% |
| Dismantle | 79.0% | 78.8% | 55% | 91% |
| Dominate | 80.8% | 81.7% | 27% | 70% |
| Drum of Battle | 77.3% | 81.2% | 50% | 40% |
| Evil Eye | 82.5% | 84.7% | 54% | 23% |
| Expect a Fight | 79.5% | 80.7% | 57% | 34% |
| Feed | 84.5% | 84.8% | 23% | 83% |
| Feel No Pain | 77.0% | 78.3% | 59% | 65% |
| Fiend Fire | 80.3% | 80.2% | 27% | – |
| Fight Me! | 78.3% | 78.8% | 53% | 41% |
| Flame Barrier | 82.8% | 81.7% | 50% | 42% |
| Forgotten Ritual | 79.0% | 81.2% | 46% | – |
| Havoc | 77.3% | 84.7% | 91% | 26% |
| Headbutt | 80.0% | 80.7% | 86% | 31% |
| Hellraiser | 82.8% | 84.8% | 20% | 95% |
| Hemokinesis | 76.3% | 78.3% | 42% | 25% |
| Howl from Beyond | 79.0% | 80.2% | 46% | 21% |
| Impervious | 79.7% | 78.8% | 27% | 79% |
| Infernal Blade | 82.0% | 81.7% | 58% | – |
| Inferno | 81.8% | 81.2% | 56% | 66% |
| Inflame | 83.3% | 84.7% | 60% | 32% |
| Iron Wave | 82.3% | 80.7% | 86% | 20% |
| Juggernaut | 83.7% | 84.8% | 25% | 89% |
| Juggling | 73.8% | 78.3% | 61% | – |
| Mangle | 80.5% | 80.2% | 29% | 80% |
| Molten Fist | 77.3% | 78.8% | 86% | 43% |
| Not Yet | 81.2% | 81.7% | 29% | 79% |
| Offering | 81.3% | 81.2% | 25% | 61% |
| One-Two Punch | 81.2% | 84.7% | 21% | 43% |
| Pact's End | 78.5% | 80.7% | 22% | – |
| Perfected Strike | 81.0% | 84.8% | 86% | 83% |
| Pillage | 75.8% | 78.3% | 53% | – |
| Pommel Strike | 79.7% | 80.2% | 86% | 13% |
| Primal Force | 77.8% | 78.8% | 27% | 70% |
| Pyre | 81.5% | 81.7% | 31% | 79% |
| Rage | 81.2% | 81.2% | 58% | 40% |
| Rampage | 81.2% | 84.7% | 49% | 47% |
| Rupture | 78.8% | 80.7% | 59% | 34% |
| Second Wind | 84.2% | 84.8% | 48% | – |
| Setup Strike | 76.0% | 78.3% | 84% | 10% |
| Shrug It Off | 81.0% | 80.2% | 89% | 24% |
| Spite | 80.5% | 78.8% | 47% | 31% |
| Stampede | 81.2% | 81.7% | 64% | 58% |
| Stoke | 81.8% | 81.2% | 28% | 95% |
| Stomp | 82.0% | 84.7% | 49% | – |
| Stone Armor | 80.2% | 80.7% | 60% | 41% |
| Sword Boomerang | 81.7% | 84.8% | 87% | – |
| Taunt | 73.8% | 78.3% | 88% | 70% |
| Tear Asunder | 78.7% | 80.2% | 28% | 72% |
| Thrash | 78.7% | 78.8% | 24% | 78% |
| Thunderclap | 82.2% | 81.7% | 84% | 88% |
| Tremble | 79.7% | 81.2% | 87% | 51% |
| True Grit | 79.8% | 84.7% | 85% | 15% |
| Twin Strike | 79.8% | 80.7% | 87% | 5% |
| Unmovable | 85.8% | 84.8% | 28% | 99% |
| Unrelenting | 78.0% | 78.3% | 51% | 62% |
| Uppercut | 78.7% | 80.2% | 56% | 16% |
| Vicious | 79.5% | 78.8% | 63% | 98% |
| Whirlwind | 81.2% | 81.7% | 50% | 27% |
| All 82 | 80.1% | 81.3% | 52% | 48% |

</details>

These runs use seeds that were not used for training or for selecting the model. A smaller measurement on the development seeds takes about 5 minutes on an RTX 4080 SUPER. Its recorded results are in [results/eval](../results/eval/key_cards_13x300_v115.jsonl.gz).

```bash
.venv/Scripts/python scripts/eval_promise.py models/ironclad_a10.pt output/key_cards.jsonl.gz --conds own --seeds 0:4800 --per-card 300 \
  --cards RUPTURE,BODY_SLAM,FEEL_NO_PAIN,DEMON_FORM,PERFECTED_STRIKE,JUGGLING,VICIOUS,BARRICADE,CORRUPTION,SECOND_WIND,BURNING_PACT,OFFERING,DOMINATE
```
