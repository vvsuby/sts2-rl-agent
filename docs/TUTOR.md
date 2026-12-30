# How a run is reviewed

`scripts/review.py` judges the choices and the fights of a finished run by the deck the player wanted to build. This page describes the method, how it was checked, and what it cannot tell.

## What it needs

The game writes a record of every finished run to `%APPDATA%\SlayTheSpire2\steam\<id>\profile1\saves\history\*.run`. The record lists what changed on each floor: cards, relics and potions gained, used or removed, HP, gold, the rooms, the cards offered and the one taken. It does not contain the moves of a fight, the map beyond the route, the goods of a shop, or the counters of relics.

The game also keeps the newest 100 records in the Steam Cloud, and Steam copies them to every PC on which the game is installed. The script reads this copy too (`<Steam>\userdata\<id>\2868840\remote\profile1\saves\history`), so runs from a Steam Deck can be reviewed without moving any files.

From this the script rebuilds deck, relics, potions, HP and gold after every floor.

## Choices

Three kinds of choices are judged: card rewards, the relics an Ancient offers at the start of each act, and what was done at a rest site.

1. The state before the choice is put into a save of a run that has not been played yet, at the start of the same act. Its map gets the kinds of rooms the player went through and those that were still ahead. Everything else is new: enemies, events, rewards and the dice.
2. For every option, the agent finishes the run. All options are played in the same worlds, that is with the same map, enemies and random numbers.
3. The options are compared by the share of runs won. While the key card is on offer or in the deck, a run only counts if it is won with that card in the final deck. Otherwise any win counts.
4. The best of several noisy results looks better than it is. The player's choice and the best alternative are therefore played again in up to 900 new worlds, until the difference is clear, and only these runs count. A third option keeps the number of its first 60 runs.

A choice is called costly if the alternative is at least 3 points better and the difference is more than 3 times its standard error. One point is one percent of the runs.

The relics of an Ancient are obtained anew in the engine, also the one the player took, and the agent makes the choices that come with them, such as the cards to remove. At a rest site the recorded result is compared with resting and with the upgrade the agent prefers.

## Fights

The agent plays each fight 60 times from the state before it, against the same enemies, and the HP it has left is compared with the player's.

Where the agent keeps clearly more HP or potions, the run is finished many times from the player's state after the fight, and as often with the HP and potions the agent had left. The difference is what the fight cost. For the fight that ended the run, the cost is the agent's whole remaining chance from the state before it.

A fight can go badly by bad luck alone. It is only called costly if fewer than one in ten of the agent's tries ended as badly, with a potion counted as 5 HP. If more of them did, the page still shows the cost, but says that a hard fight or bad luck is a likelier reason than a mistake.

## The curve

The page also shows the chance to win after every floor. The solid line counts every win, the dashed line only wins with the key card in the final deck. At a costly choice or fight, a red line reaches up to the chance the better option would have given. A missed card does not lower the curve, so without these lines such a mistake would not be visible.

## Habits

One choice says little about a player, because its cost is often smaller than the noise. `scripts/habits.py` therefore looks at many runs at once.

### Rooms

The chance to win is measured after every floor of every run. For a player who does as well as the agent it neither rises nor falls on average. What it loses over all rooms of one kind, for example shops or elites, is therefore what the player lost there.

### Cards

In every card reward the agent is asked what it would take, and where its choice differs from the player's, both are played to the end in the same worlds. The differences are then averaged by card: cards that were taken too often and cards that were passed over too often. The largest of many uncertain averages are too large, so each one is drawn toward the average of all cards, the more the less certain it is (empirical Bayes). A card is only listed if it came up at least five times and the result is more than twice its standard error. The key card of each run is the one among twelve common key cards that its final deck holds. A run without one is judged by wins alone.

### Fights

The HP lost in each fight, and the runs that ended there, are compared with what happens to the agent from the same states.

## How it was checked

### Rebuilt states

The agent played 288 runs while the true save after every floor was kept. From one floor of each run, drawn at random, it then finished the run 12 times from the true save and 12 times from the state rebuilt from the run's record. It won 79.5% of the runs from the true saves and 79.9% from the rebuilt states, a difference of 0.4 points with a standard error of 0.9. `scripts/check_review.py` repeats this check.

### Advice with and without the key card

Two weaker networks from earlier in the training played as students, 1,200 runs each time, with 12 different key cards. A stronger network advised them on card rewards and in shops, and they followed the advice. Advice that did not know the key card made the students win more often, but the card was in fewer of their final decks (12 to 14% instead of 23%). With advice that knew it, they won slightly less often than that, but the card was in 43 to 47% of the final decks, and they won with it more than twice as often.

| Student | Advice | Runs won | Key card in the final deck | Won with the key card |
|---|---|---|---|---|
| 65 million steps | none | 16.1% | 23.5% | 3.4% |
| | without the key card | 23.0% | 12.4% | 3.6% |
| | with the key card | 20.2% | 43.3% | 8.5% |
| 215 million steps | none | 26.0% | 22.8% | 7.6% |
| | without the key card | 37.3% | 13.5% | 6.1% |
| | with the key card | 35.7% | 46.8% | 16.7% |

The standard error of the differences in runs won is 1.3 to 1.5 points. `scripts/coach.py` runs this experiment. Both checks used the network at 1,140 million steps. Their raw data is not part of this repository; the scripts repeat them.

### Verdicts

With made-up results of a known cost, a choice that costs nothing is called costly in at most 0.2% of the cases, one that costs 10 points in 79 to 97%, and one that costs 5 points in 20 to 69%, depending on how likely the run is to be won (`scripts/check_review.py --verdicts`). A review therefore finds large mistakes and misses many small ones. The costs it shows are a little too large, about 11 points for a true cost of 10 and 5.5 to 7 for one of 5, because small costs are only noticed when chance makes them look larger.

### Planted mistakes

`tests/test_review.py` replaces the agent by made-up results in which one card reward and one fight were mistakes. The review has to find both and nothing else.

## Limits

- The numbers hold for the agent's play. A player who fights differently can be right to choose differently.
- Only single-player Ironclad runs can be reviewed.
- The game changes with every version. A run is always judged by the rules of version 0.115.0, also if it was played on an older one.
- The enemies, events and rewards that came later in the run are not used, because the player could not know them either. The rest of the map is not in the record, although the player saw it.
- Relics that count something carry the value they had at the end of the run. The odds of rare cards, potions and "?" rooms are rebuilt approximately.
- Shops, events, the route and floors with two card rewards are not judged. The curve still shows how the chance to win changed there.
