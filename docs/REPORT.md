# Training notes

How the published model was trained, which changes helped, which did not, and how the numbers were measured. All win rates are for the Ironclad at Ascension 10 over all three acts. The full log of experiments is in [EXPERIMENTS.md](EXPERIMENTS.md).

## Training history

<picture><source media="(prefers-color-scheme: dark)" srcset="art/curve_dark.svg"><img src="art/curve_light.svg" alt="Win rate by training steps: 34.7% at 365 million, 69.4% at 640 million" width="860"></picture>

| Date (2026) | Stage | Result |
|---|---|---|
| Dec 8 | Imitation of winning human runs | 0 of 20 runs, mean floor 7.9 |
| Dec 18 | PPO, 580M steps | 1 of 300 runs, mean floor 36.5 |
| Dec 22 | Changes to rewards and observations | 10.7% (2,400 runs) |
| Dec 23 | Bug in the training code fixed | 14.7% (4,800 runs) |
| Dec 23 | New network, first trained to copy the previous one. The step count starts again. | 13.6% |
| Dec 24 | 365M steps | 41.0% (after the engine fixes below) |
| Dec 24 | Game update to v0.115.0 | 34.7% (same network) |
| Dec 28 | 440M steps | 49.3% |
| Dec 29 | 551M steps: average of four training runs, extra training on events | 64.5% |
| Dec 29 | 640M steps, published model | 69.4% |

One step is one decision of the agent. The results up to December 23 were measured before several engine errors were fixed and are slightly too high.

## What helped

A bug with stale weights came first. From December 11 to 22, mixed precision kept a cached copy of the network's weights, so updates were computed with the weights from before the update. The logged change per update was about 30 times smaller than the real one, which hid the problem. Fixing it raised the win rate from 10.7% to 14.7%.

Smaller updates were the largest improvement. Earlier training runs were compared by how much the weights changed per update, relative to their size. Three runs below 0.5% improved, runs around 1.25% stagnated or declined slowly, and runs above about 2% declined clearly. The new network started near 0.6%, and the learning rates were halved later. It went from 13.6% to 41.0% this way.

An option with a bad first outcome quickly falls to a probability near zero and is never tried again. This happened to card removal and to elites. During training such options now keep a small minimum probability.

Two changes to the training loop were tested side by side on December 29. Letting a running average of the recent networks play the training runs added 1.4 points (±0.35). Training only on the half of the decisions whose outcome differed most from the prediction added 0.9 points (±0.35), since it leaves time for 1.2 times as many runs.

The network has no memory, so it only knows what is in its input. More than ten facts that a player sees or remembers were missing from it, such as whether a relic has already triggered this turn, or what a relic trader offers and takes. After adding them, separate training on eight events that depend on them raised the wins from 3,012 to 3,096 of 4,800.

Early versions gave a bonus for upgraded cards and relics, which has little to do with winning. It was reduced to zero in three steps without a loss of win rate.

## What did not help

- Fewer random moves during training: −0.8 points (±0.35).
- Teaching the network the moves found by search. Wins rose from 300 to 334 on the first 2,400 seeds but fell from 339 to 315 on another 2,400. Improvements have been confirmed on new seeds since then.
- Training again from positions where the agent made a large mistake. A preliminary measurement showed that what is learned at one position hardly carries over to other runs.
- Teaching the option with the best average result for each event. 265 options were measured over 22,000 runs, but the wins only changed from 2,349 to 2,363.
- Doubling the learning rates. Starting from the same network, the win rate was lower after 39M steps (64.1% instead of 67.3%) and after 64M steps (66.1% instead of 67.6%).

## Search

Search at decision time plays the most promising moves ahead in several copies of the game and picks the best one. Information hidden from the player, such as the order of the draw pile, is shuffled again in every copy.

With the model at 440M steps, search raised the win rate from 48.2% to 63.7% on the same 600 seeds (+15.5 points, ±2.3). It has not been measured with the published model.

## Engine accuracy

The engine runs the game's own code, but removing the graphics left some errors.

Four of them helped the agent: one payment in the shop could remove several cards, the curses of the Knowledge Demon could be skipped, the Ancient at the start of an act could be passed by, and an event gave a reward that does not exist. After fixing them, the same network dropped from 45.5% to 41.0%. Until December 18 the agent also saw the next move of each enemy as calculated in advance, which a player cannot see. Older results are therefore not comparable.

With v0.115.0 the condition of one card, Forgotten Ritual, changed. That alone lowered the win rate from 41.0% to 34.7%, because the card was in 37% of the agent's decks. After about 25M more steps it was in 2%.

The engine is checked against recorded human runs. All 314 Ironclad fights in them start with the same enemies, HP and first hand, and 11 of 13 runs can be replayed to the end. These recordings are from v0.111.

Known differences: a few rarely used actions are missing, such as drinking a potion outside of combat. In about one of 37,000 runs the engine stops during an event, and the run is discarded.

## Key cards

During training, a quarter of the runs that start from the beginning have one or two key cards. After every fight the agent gets a small bonus if the key card is in the deck, and a little more if it was played. The bonus does not depend on the result of the fight. The card is never given for free. Until 440M steps some training runs started with the key card in the deck; this was removed because it does not happen in real runs.

If a key card is offered during training, it is taken with a probability of at least 40%, so that the agent learns what follows. Outside of training the agent decides freely when to take it and whether to keep it.

The key card is marked in the input when it is offered and while it is in the deck, but not during fights. When it was marked in fights as well, the agent played it even if another move was better. Removing the mark reduced the cost of a key card from 3.2 to 1.5 points of win rate (8 cards, 300 runs each).

Leaving the timing to the agent works better than a fixed rule. In a test with Rupture, the win rate dropped by 3 points when the agent chose the time and by 8 points when it had to take the first copy it saw (300 runs, ±2).

### Cards with synergy

At first the agent took the key card but did not build around it. Without a key card, 77% of its decks with Rupture also contain Crimson Mantle, the card that fits Rupture best. With Rupture as the key card it was 27%.

In the published model, cards and relics that have synergy with the key card are marked when they are offered, and the agent was trained to use this mark. There is no reward for taking them. The effect on 13 key cards with 300 runs each:

| Key card | Decks with at least one synergy card |
|---|---|
| Rupture | 29% → 50% |
| Feel No Pain | 49% → 78% |
| Dominate | 60% → 70% |
| Barricade | 67% → 82% |
| Perfected Strike | 76% → 87% |
| Demon Form | 80% → 88% |
| All | 68% → 81% |

Only decks that contain the key card are counted. The additional cards are not always the best ones: with Rupture they are mostly Inferno (3% → 26%), while Crimson Mantle, a rare card, stayed at 28%. The win rate over all 3,900 runs did not change (68.1% → 67.9%, ±0.35).

### Limitations

Raising the probability of taking a card, without telling the network about it, costs about as much win rate (1.3 points, ±0.65) as a key card does (1.5 points, ±0.7). This was measured at 440M steps, before the training on synergy. In terms of win rate, the training on key cards had no measurable advantage over that simple method.

Rare cards are not offered in many runs. Corruption and Break only come from relics that Ancients offer, so they are almost never found as key cards.

## Where runs end

Of the 4,800 runs of the published model, 94.9% get past Act 1 and 90.1% past Act 2. At Ascension 10 the last act ends with two bosses in a row. The agent beats the first in 95.5% of the attempts and the second in 81.8%. Half of all losses (51%) happen at the second one.

## How the numbers were measured

Win rates come from greedy play on 4,800 fixed seeds (1,000,000 to 1,004,799) that are not used for training. A ± is one standard error. For a win rate over 4,800 runs it is about 0.7 points, which covers the luck of the seeds only. Repeating the training would add another 0.6 to 0.9 points.

Models were compared and selected on these seeds, so the reported win rate may be slightly too high. The test protocol for key cards is in [PROMISE_TEST.md](PROMISE_TEST.md). Other characters and ascension levels have not been tested.
