# Training notes

How the published model was trained, which changes helped, which did not, and how the numbers were measured. All win rates are for the Ironclad at Ascension 10 over all three acts. The full log of experiments is in [EXPERIMENTS.md](EXPERIMENTS.md).

## Training history

<picture><source media="(prefers-color-scheme: dark)" srcset="art/curve_dark.svg"><img src="art/curve_light.svg" alt="Win rate by training steps: 34.7% at 365 million, 64.5% at 551 million, 79.3% at 1,140 million" width="860"></picture>

| Date (2026) | Stage | Result |
|---|---|---|
| Dec 8 | Imitation of winning human runs | 0 of 100 runs, mean floor 8.2 |
| Dec 18 | PPO, about 600M steps | 1 of 300 runs, mean floor 36.5 |
| Dec 22 | More training, with changes to rewards and observations | 10.7% (2,400 runs) |
| Dec 23 | Bug in the training code fixed, then 53M more steps | 14.7% (4,800 runs) |
| Dec 23 | New network, first trained to copy the previous one. The step count starts again. | 13.6% |
| Dec 24 | 365M steps | 41.0% (after the engine fixes below) |
| Dec 24 | Move to game version v0.115.0 | 34.7% (same network) |
| Dec 28 | 440M steps | 49.3% |
| Dec 29 | 551M steps: average of four training runs, extra training on events | 64.5% |
| Dec 29 | 640M steps, first published model | 69.4% (69.6% after the last [engine correction](#engine-accuracy)) |
| Dec 30 | 765M steps | 73.5% |
| Dec 30 | 1,015M steps: learning rates halved again | 76.4% |
| Dec 30 | 1,140M steps, published model | 79.3% |

One step is one decision of the agent. The results up to December 23 were measured before several engine errors were fixed and are too high. At 365M steps the errors were worth 4.6 points.

## What helped

From December 11 to 22 the training used stale weights. Mixed precision kept a cached copy of the network's weights, so every gradient step of an update after the first was computed with the weights from before the update. The logged change per update was about 30 times smaller than the real one, which hid the problem. After the fix, three more training runs of 53M steps in total raised the win rate from 10.7% to 14.7%. They included other changes as well, such as lower learning rates.

Smaller updates probably brought the largest improvement. Earlier training runs were compared by how much the weights changed per update, relative to their size. Three runs below 0.5% improved, runs around 1.25% stagnated or declined slowly, and runs above about 2% declined clearly. The new network started near 0.6%, and the learning rates were halved later. Over the next 350M steps the win rate rose from 13.6% to 45.5% (41.0% after the engine fixes below). Other settings changed in this time as well.

An option with a bad first outcome quickly falls to a probability near zero and is never tried again. This happened to card removal and to elites. During training such options now keep a small minimum probability.

Two changes to the training loop were tested in separate training runs from the same network. Letting a running average of the recent networks play the training runs added 1.4 points (±0.35). Training only on the half of the decisions whose outcome differed most from the prediction added 0.9 points (±0.35), since it allows 1.2 times as many steps in the same time. The ± values cover the luck of the seeds only. Two trainings with the same settings differ by about 0.6 points more, so the second effect is not certain.

The network has no memory, so it only knows what is in its input. More than ten facts that a player sees or remembers were missing from it, such as whether a relic has already triggered this turn, or what a relic trader offers and takes. After adding them, separate training on eight events that depend on them raised the wins from 3,012 to 3,096 of 4,800.

The learning rates were halved once more at 1,015M steps, with a rule set beforehand: the lower rates would stay if the win rate of the training runs rose by at least 1.3 points within 75M steps. It rose by 2.0 (±0.3), from 53.7% to 55.8%. Training runs contain random moves and restarts at bosses, so their win rate is lower than that of greedy play.

Until 490M steps the agent also got a small bonus for every upgraded card and every relic, which is not the goal itself. The bonus was reduced to zero in three steps by 551M steps, and the win rate kept rising. There was no comparison run with the bonus kept on.

## What did not help

- Fewer random moves during training: −0.8 points (±0.35).
- Teaching the network the moves found by search. Wins rose from 300 to 334 on the first 2,400 seeds but fell from 339 to 315 on another 2,400. Since then, models have been compared on 4,800 seeds instead of 2,400.
- Restarting runs from positions where the agent made a large mistake. This was not tried in training: a measurement beforehand showed that what one decision teaches hardly carries over to other runs.
- Teaching the option with the best average result for each event. 265 options were measured over 22,000 runs, but the wins only changed from 2,349 to 2,363.
- Doubling the learning rates at 551M steps. Starting from the same network, the win rate was lower after 39M steps (64.1% instead of 67.3%) and after 64M steps (66.1% instead of 67.6%). The average of both networks won 68.1%, and training continued from it.

## Search

Search at decision time plays the most promising moves ahead in several copies of the game and picks the best one. Information hidden from the player, such as the order of the draw pile, is shuffled again in every copy.

With the model at 440M steps, search raised the win rate from 48.2% to 63.7% on the same 600 seeds (+15.5 points, ±2.3). It has not been measured with the published model.

## Engine accuracy

The engine runs the game's own code, but removing the graphics left some errors.

Four of them helped the agent: one payment in the shop could remove several cards, the curses of the Knowledge Demon could be skipped, the Ancient at the start of an act could be passed by, and an event gave a reward that does not exist. After fixing them, the same network dropped from 45.5% to 41.0%. Until December 18 the agent also saw which moves the enemies would make in the following turns, including random ones, which a player cannot know. Older results are therefore not comparable.

With v0.115.0 the condition of one card, Forgotten Ritual, changed. That alone lowered the win rate from 41.0% to 34.7%, because the card was in 37% of the agent's decks. After about 25M more steps it was in 2%.

The engine is checked against recorded human runs. All 314 Ironclad fights in them start with the same enemies, HP and first hand, and 11 of 13 runs can be replayed to the end. These recordings are from v0.111.

The engine was also compared with the Steam version of v0.115.0 directly. In 37 runs, which came across all 62 events and 85 of the 87 encounters, a mod repeated every action of the agent on the screens of the game, and the complete state of both games was compared after each action, including the random number generators. Three errors in the engine were found and corrected. If a relic such as Gambling Chip asks for a choice of cards at the start of a turn, the game first carries out the other effects of that moment, and the engine asked before them. The shop relic Wing Charm drew random numbers for card rewards that had already been taken, so the following rewards were not those of the game. If the event Battleworn Dummy paid a potion while every potion slot was taken, the engine asked which potion to give up only after the next room had been chosen. With the corrected engine, all 23,048 states are identical. The win rates of the model at 640M steps were measured again after the first two corrections: 76 of the 4,800 runs ended differently, with 3,333 wins before and 3,341 after. The third one changes the order of two questions, and 123 runs played with and without it end the same. The points of the training curve up to 765M steps were measured before the corrections. Details are in [GAME_BACKEND.md](GAME_BACKEND.md#side-by-side-with-the-steam-version-12-29).

Known differences: a few rarely used actions are missing, such as drinking a potion outside of combat. In about one of 37,000 runs the engine stops during an event, and the run is discarded.

## Key cards

During training, a quarter of the runs that start from the beginning have one or two key cards. After every fight the agent gets a small bonus if the key card is in the deck, and the same amount again if it was played. The bonus does not depend on the result of the fight. The card is never given for free. Until 440M steps some training runs started with the key card in the deck; this was removed because it does not happen in real runs.

If a key card is offered during training, it is taken with a probability of at least 40%, so that the agent learns what follows. Outside of training the agent decides freely when to take it and whether to keep it.

The key card is marked in the input when it is offered and while it is in the deck, but not during fights. Earlier it was marked all the time, also in fights and while the agent was still waiting for the card. In fights the agent then played it even if another move was better. Showing the mark only on offers and while the card is in the deck reduced the cost of a key card from 3.2 (±1.0) to 1.5 points (±0.7) of win rate (8 cards, 300 runs each).

Forcing the agent to take the first copy it sees costs more. In a test with eight key cards at 440M steps, the win rate dropped by 1.5 points when the agent decided and by 2.7 points when it had to take the first copy (difference 1.2 points, ±0.55). Much of this comes from taking the card less often: it was in 42% of the final decks instead of 57%.

### Cards with synergy

At first the agent took the key card but did not build around it. With Rupture as the key card, 27% of the decks with Rupture also contained Crimson Mantle, the card that fits it best, hardly more than decks without Rupture (21%). Without a key card it is 77%, because the agent then takes Rupture almost only when it already has Crimson Mantle.

Since 653M steps, cards on offer and relics in shops that have synergy with the key card are marked, and the agent was trained to use this mark. There is no reward for taking them. The effect of this training on key cards that have synergy cards, with 300 runs each:

| Key card | Decks with at least one synergy card |
|---|---|
| Rupture | 29% → 50% |
| Feel No Pain | 49% → 78% |
| Dominate | 60% → 70% |
| Barricade | 67% → 82% |
| Perfected Strike | 75% → 87% |
| Demon Form | 80% → 88% |
| All nine key cards with synergy cards | 68% → 81% |

Only decks that contain the key card are counted. The additional cards are not always the best ones: with Rupture they are mostly Inferno (3% → 26%), while Crimson Mantle, a rare card, hardly changed (27% → 28%). The win rate over all 3,900 runs with 13 key cards did not change (68.1% → 67.9%, ±0.35).

The effect has become smaller with further training. On the same seeds, naming a key card added 0.20 synergy cards to the final deck at 640M steps and 0.09 at 1,140M (±0.01 each). The agent now follows the mark about half as strongly as right after that training.

### Limitations

Raising the probability of taking a card, without telling the network about it, costs about as much win rate (1.3 points, ±0.65) as a key card does (1.5 points, ±0.7). This was measured at 440M steps, before the training on synergy. In terms of win rate, the training on key cards had no measurable advantage over that simple method.

Rare cards are not offered in most runs. Corruption and Break come only from relics that Ancients offer. Corruption was in none of its 300 final decks, and Break is in about 7% of the decks without a key card.

## Where runs end

Of the 4,800 runs of the published model, 96.6% get past Act 1 and 93.5% past Act 2. At Ascension 10 the last act ends with two bosses in a row. The agent beats the first in 97.6% of the attempts and the second in 87.6%. More than half of all losses (55%) happen at the second one.

## How the numbers were measured

Win rates come from greedy play on 4,800 fixed seeds (1,000,000 to 1,004,799) that are not used for training. A ± is one standard error. For a win rate over 4,800 runs it is about 0.7 points, which covers the luck of the seeds only. Repeating the training would add another 0.6 points or so.

Models were compared and selected on these seeds, so the reported win rate may be slightly too high. The test protocol for key cards is in [PROMISE_TEST.md](PROMISE_TEST.md). The published model has not been tested with other characters or ascension levels.
