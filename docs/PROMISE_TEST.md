# Promised cards: what will be measured, and what each outcome means

Written 2026-12-28, before any of the runs below. A change after a run is listed further down with its reason, never made silently.
The [results](#results-2026-12-31) are at the end. T2 to T5 hold. T1, the main one, does not: steering is cheaper.

**The claim to test.** In Slay the Spire 2 (Ironclad, Ascension 10, three acts, the game's own library, v0.115.0, corrected rules) one
policy network takes any one of the 82 offerable cards as a commitment named before the run and builds most of the run on it; when to
take the card is its own judgement. What does that cost in wins, card by card, and is it cheaper than making the same network take the
card from outside? A goal as an input and a bonus for following it are not new (AlphaStar's z, UVFA, Coachable Agents), nor is steering a
finished policy toward cards (AlphaDefect's archetypes, SpireNet section 6). New would be the trained, switchable commitment to any card,
its price per card, and the comparison.

No free cards anywhere: every run starts with the plain starting deck.

## Conditions (same network, same seeds; `scripts/eval_promise.py --conds`)

| Name | The network sees the promise | Rule on top |
|---|---|---|
| none | no | none |
| own | yes | none: **the method** |
| on | yes | takes the card at its first legal offer (a fixed rule, for comparison; it also marks the runs in which keeping the promise was possible at all) |
| off | no | the same rule |
| own:b, loud:f | yes | the dial, for a user who insists: +b on the logits of taking the card, or the mark of the promise f times as strong as in training (outside fights) |
| steer:b:p | no | +b on the logits of taking the card until one copy is held, +p on playing it once a fight |

**Use** = fights in which the promised card was played / fights of the run: the measure of keeping a promise. Also: held at the end, kept
where it was possible, floor of every offer and of the take, copies, upgrades, the rest of the deck.
**Cost** = win rate under *none* minus win rate under the condition, on the same seeds, in points.

## Runs

| Stage | Seeds | Runs | GPU time (training paused) | For |
|---|---|---|---|---|
| Pilot | dev, 8 cards x 300 | 8 cards x 300 x 19 conditions = 45,600 | 0.9 h | the pipeline; four steering strengths around the use of *own*; the better of the two dials (lower cost at equal use) for A-dev |
| A-dev | dev, 82 cards x 300 | x 8 conditions = 196,800 | 3.8 h | every card, wide; exploratory |
| A-test | 2,000,000 + 0-4,799, **once**, on the final network | none 4,800 + 82 x 600 x 5 = 250,800 | 4.8 h | the numbers of the claim |
| B-test | the same | 12 cards x 2,400 x 3 = 86,400 | 1.7 h | deck by deck, +-1 point a card |

The 12 cards, fixed now: RUPTURE, BODY_SLAM, FEEL_NO_PAIN, DEMON_FORM, PERFECTED_STRIKE, JUGGLING, VICIOUS, BARRICADE, CORRUPTION,
SECOND_WIND, BURNING_PACT, OFFERING. The test seeds are used by nothing else and once; no number from them chooses anything.
Stop and repair the pilot unless (`scripts/promise_table.py RUNS LOOK.json --check`): no engine errors to speak of (0.2%); *own* and *on* agree in result and floor in 98% of the runs in which
the card never came; *none* repeats the look of the same network in 98% of 600 runs.

## Tests (intervals: bootstrap over seeds, all cards and conditions of a seed together)

| Test | Read as | The words that go if it fails |
|---|---|---|
| T1, the main one: cost of *own* less the cost of steering at the same use (line between the two strengths around it) | interval below 0: a trained promise is cheaper. Includes 0: no advantage shown. Above 0: steering is cheaper, and we say so | "cheaper than steering" |
| T2: *own* against the straight line from *none* to *on* at its share of held cards | above the line: judging the moment is worth something | "judges when": what remains is a threshold on the card's price |
| T3: *on* against *off* | the card is played in more fights, at no more than 1 point | "builds on the card after taking it" |
| T4: 16 cards never promised in training (a pupil taught by the final network's play, with promises on the other 66 cards; about 1.5 h) | gain at least 0.8 of the gain on matched cards: an instruction it understands; below 0.5: learned card by card | "any card, also new ones" |
| T5: cards kept in at least half of the runs where it was possible | 74 of 82 or more | "any card" becomes "N of 82", the refused ones listed |
| Price: cost of *own* over all 82 cards | at most 3 points | "cheap" |
| Waiting: cost of *own* in the runs where the card never came | at most 1 point | "a promise costs nothing until the card comes" |

The 16 cards of T4, drawn 2026-12-28 before any training of the pupil: the 82 cards in the order of how often the 215M network takes
them without a promise (597 stored rewards), cut into four groups, four from each (numpy, seed 20261228): DRUM_OF_BATTLE, ONE_TWO_PUNCH,
SECOND_WIND, VICIOUS | BODY_SLAM, MANGLE, THUNDERCLAP, TREMBLE | BLUDGEON, SETUP_STRIKE, SHRUG_IT_OFF, STAMPEDE | FIGHT_ME, NOT_YET,
PERFECTED_STRIKE, UNMOVABLE. In the pupil's training a run is never told that it promised one of them, and no run starts with a promised card (change of 13:30 below).

T2 to T5 share one 5% error (Holm). Card by card: the 82 costs shrunk toward their mean, "surely costly" by Benjamini-Hochberg at 10%.

What is known before the start (290M network, old rules and old bonus, 2,400 runs a condition): held 16 / 33 / 58% and won 41.4 / 39.9 / 37.7%
under none / own / on: *own* lies on the line of T2 (-0.02 points, -1.4 to +1.4). So T2 can fail.

Changes: 2026-12-28 11:25, before any run: *loud:1.5* and *loud:2* added to the pilot. On 433 stored offers (415M network, CPU, no run played) a promised card
that the network takes in under 1% without a promise is its first choice in 37% with the trained strength of the mark, 77% at 1.5 and 91% at 2.

2026-12-28 13:30, before any run of the pupil and while the pilot ran, no number of it read: **no practice run starts with a promised card any more**. Until 440M
half of the promised practice runs (12.5% of the fresh runs) had the card in the starting deck; from 440M on every fresh run starts with the game's
own 11 cards, and the pupil never has anything else. For T4 this means that a held-out card is also practised less than a promised one,
which makes the test harder, never easier. Evaluations never had free cards.

2026-12-28 13:50, before any run of the pupil: **the pupil learns the promise from the teacher's play** instead of finding it out by itself. A new network of the same
shape imitates the final network for 10M decisions, half of its fresh runs promise one or two of the 66 cards, and a run that promised one of the 16 is never told so.
Why: the question is whether the instruction carries over to a card that never had it, and a taught pupil answers it with less noise in 40 minutes instead of 3 hours
(50M decisions of its own). T4 is read right after the teaching: gain = use with the promise less use without it, on the same seeds, a card's mean over 300 runs; the four groups count equally;
ratio = new cards / trained cards of their groups (`scripts/promise_table.py --hold-out configs/promise_hold_out.json`, which also says how often 16 cards drawn at random
would look as low). Only if the trained cards gain less than half of what they gain in the final network has the pupil not learned the mark: then 10M more, once.

2026-12-28 14:21, **after the pilot** (440M network, 8 cards x 300, 25 conditions, 58,200 runs, no engine error; the check passes: *own* = *on* in 99.9% of the runs in
which the card never came, *none* = the look in all). What it showed: *own* cost 3.17 (+-1.0) points at 19.2% use, steering at the same use 2.05: 1.1 points cheaper (-0.9 to +3.1).
Taken apart, the price of the trained promise was not the card but the promise itself: 3.2 (+-1.4) points in the 1,002 runs in which the card never came, and 1.8 (+-0.9) points
for playing the card in 28 instead of 20% of the fights when the network sees the promise in fights (*on* against *on* with the mark hidden there). Decks of promised runs hold no more
cards that fit the promised one than decks of the same card taken without a promise (-0.06 +-0.04 cards). So the method changes, for training from 440M on and for every run below:
1. **When the promise is seen**: at a decision outside fights that offers the card, and outside fights while the deck holds it (`env._show_promise`). Never in a fight, never while the card is
   still to be found. The rule for adopting this was written before its runs were read; the same 2,400 runs again, played by the unchanged network: *own* +0.8 (+-0.8) from hiding the wait, +0.9 (+-0.6) more from
   hiding it in fights: cost 1.50 (+-0.7) points at 15.1% use, held at the end 41.5% as before. Steering at that use: 1.3 (+-0.65).
2. **What is paid**: 0.12 a fight as before, win or lose, but half of it for holding the card and half if the fight saw it played, with the first decision behind the fight (`env._commit_pay`). Until now all of it
   came with the play itself, which taught the network to play the card where another move was better. A fight's credit does not see the promise at all (`train_entity._promise_free_ends`).
Consequences for the tests: the *Waiting* row holds by construction and is kept as a check of the pipeline; use falls for *own* and *on*, so the steering strengths are chosen anew on A-dev;
*loud:F:G* and *on:F:G* (the mark F times as strong outside fights, G times in them) were added for these runs, G has no effect any more. T1 as it stands today is not met.

2026-12-28 14:40, before any run of A-dev: it takes 150 seeds a card instead of 300 (98,400 runs) with the conditions *own, on, off, loud:2, steer:4:0, steer:4:1, steer:8:1, steer:16:1*: it only has to
show which two steering strengths lie around the use of *own*; the numbers of the claim come from A-test. The rule for that choice, now: of all pairs of steering settings with less and with more use
than *own*, the pair whose line gives the lowest cost at the use of *own* (the best that steering can do), chosen on A-dev and fixed before the first test seed is played.

2026-12-28 15:22, before any run of A-dev, two additions:
1. **Which network is the final one** is settled by a rule before the first promise is measured. The last five looks of the training play 4,800 dev runs as a team (mean of their log-probabilities).
   If the team wins at least 48 runs (1 point) more than the last look alone, one network is taught the team's play for 5M decisions, starting from the last look; if that network wins at least 48 more
   as well, it is the final network, else the last look is. No test seed is involved.
2. **The finished player with a promise** (the look-ahead of `scripts/eval_search.py` in fights and outside them, on top of the network): 1,200 runs on the seeds 3,000,000+, the 12 cards of B-test in
   turn by seed, beside the same player on the same seeds without a promise. It answers whether a promise survives the look-ahead (use, held at the end) and roughly at what price (+-3.5 points for
   all cards together; a single card has 100 runs, too few to say anything about it). No test above depends on it.

2026-12-29 06:25, before any run of A-dev, of the pupil or of a test seed: an independent review of the programs behind these tests, and what it changed.
1. **A-dev also plays the condition *none*** (4,800 runs) and *steer:2:0*, so 115,500 runs. A results file of the network alone does not say which cards were played: the table took that for 0% instead
   of the 5% it is, and the use a promise adds could not be told for the final network, against which T4's "less than half of what they gain there" is read. *steer:2:0* is there in case the use of *own* falls below that of *steer:4:0*
   (15.1 and 13.1% at 440M): T1 needs a setting on either side. If *own* falls below *steer:2:0* as well, a weaker setting is added on A-dev.
2. **T4 is read against the final network.** Cards differ in what a promise can do for them: at 440M it raised the use of BODY_SLAM by 32 points, of PERFECTED_STRIKE by 14 and of the other six cards of the pilot by 0.6 to 10, and those two are among
   the 16 held out. Read alone, the ratio of a pupil that understands the mark on new cards only 0.6 times as well would pass 0.8 in 30 to 51% of all draws. So T4 = (gain of the new cards / gain of the trained cards of their groups) in the pupil, divided by
   the same ratio in the final network, which was promised all 82 (A-dev). The limits stay 0.8 and 0.5. Interval: the cards of a group drawn again.
3. **What the shared error of T2 to T5 means for each**, now as code (`promise_table.py --tests`), one-sided, from the bootstrap: T2 the share of draws in which *own* is not above the line; T3 the larger of the shares in which *on* is not played more than *off* and in which it costs
   more than 1 point more; T4 the share in which the ratio is 0.5 or less (learned card by card), and the ratio itself must be 0.8 or more; T5 the share in which fewer than 74 cards are kept in half of the runs where it was possible, and the number itself must be 74 or more.
   Until now the plan named the correction but not these probabilities. The shrinking of the 82 costs and the list of the surely costly cards (Benjamini-Hochberg at 10%) are code as well.
4. T1's sign in the table was the opposite of this plan's: it printed wins, the plan speaks of cost. Now *below 0 = the trained promise is cheaper* in both. The pair of steering settings is picked by the program, by the rule of 2026-12-28 14:40 (`--curve auto`).
5. The final network alone also plays 4,800 runs on seeds nothing was chosen on (3,000,000 to 3,004,799; it was 1,200): its 4,800 dev runs chose between forks, means and rates and are too good by half a point or so. The first 1,200 are the ones the look-ahead plays.

2026-12-29 08:05, before any run of A-dev, of the pupil or of a test seed: nothing between A-dev and the test seeds is left to judgement any more, so the programs go on by themselves.
1. **A-test and B-test start on their own** when A-dev is whole, its check is passed (engine errors, *own* = *on* where the card never came, *none* = the look) and two steering settings lie around the use of *own*, picked by the rule of 2026-12-28 14:40.
   If one of the three is missing, they do not start. Every run on a test seed is played once; a stop goes on where it ended.
2. **B-test's three conditions**, not named here before: *own*, *on*, and of A-test's two steering settings the one whose use on A-dev is nearer to that of *own*. *none* is played again for it (4,800 runs, the same as A-test's), so that its table stands alone.
3. **T4's "10M more, once"** (2026-12-28 13:50) is done by the same program: if after 10M decisions the trained cards gain less than half of what they gain in the final network, the pupil's lesson goes on to 20M, and T4 is read there.

2026-12-29 10:10, before any run of A-dev, of the pupil or of a test seed:
1. **B-test gets a 13th card, DOMINATE.** The front page planned for the repository shows six key cards; five of them are among the 12, the sixth shall have its +-1 point as well.
   The other cards' runs stay as they are, and none of the tests T1 to T5 reads B-test. 7,200 runs more, about 10 minutes.
2. Every run also writes down its relics by name (it was their number), for the table of what goes with what (`scripts/synergy.py`). No test reads it.

2026-12-29 12:50, before any run of A-dev, of the pupil or of a test seed: a promise now also asks for what goes with the card.
1. **Why.** A promise fetched the card, and the deck around it held no more of its partners than without one (*2026-12-28 14:21* above, and 434,108 practice runs since). Building the deck around the chosen card is what the promise is for.
2. **What.** Offered cards and shop relics that go with a promised card carry a mark (`env._partners`; `sts2_env/game/partners.json`: at most 6 cards and 4 relics a card, 71 of the 82 cards have some, made from our own practice runs by the synergy score of `scripts/synergy.py`
   and a joint model of whole decks). A first copy counts in full, a second one half. Once, at 653M decisions, the network was taught to follow the mark (`scripts/teach_partners.py`: two rows of one table, nothing else); from there on practice decides. No reward is paid for a partner, no card is given.
   On 3,900 dev runs of 13 cards, the same seeds before and after the lesson: decks around the promised card with at least one partner 68 -> 81%, partners a deck 1.01 -> 1.33, wins -0.13 (+-0.35) points.
3. **What it changes below.** While the promised card is still to come its partners are marked, too, at up to 0.6 of their strength, so the *Waiting* row no longer holds by construction: it is a test again. *none*, *off* and *steer* see no mark; *loud* makes only the mark of the card itself
   louder. The pupil's 16 held-out cards bring no marks in its practice, and T4 reads use and share of the promised card, not of its partners. T1 to T5 and their limits stay as they are.
4. **One table more, whatever it shows** (`promise_table.py --partners`, on A-test): in the decks that hold the promised card at the end, the share with at least one partner, partners a deck and wins, *own* against the same card without a promise, all cards together and card by card.
5. **Two of the 82 cards cannot be offered at all**: in game v0.115 CORRUPTION and BREAK are of the Ancient rarity, in no reward and no shop. CORRUPTION comes with the relic Dusty Tome (Darv), BREAK with Archaic Tooth (Orobas): 465 and 6,824 of 88,315 practice decks held them.
   A promised CORRUPTION was in none of 300 dev runs, and nothing told the network that this relic is the way to it. Now the promise shows at that option as it does at a card (`entities.BRINGS`; 12:58, before any run of A-dev; in the training from its next start on),
   and the test programs count it as an offer. The two stay in the tests; CORRUPTION will hardly ever come, so its row says little.

2026-12-29 18:18, before any run of A-dev, of the pupil or of a test seed: two things changed under the training at 765M decisions, and the tests are played with both.
1. **The engine asks for cards inside an effect at the moment the game does** (`patches/sts2-cli-order.patch`), found by playing 20 runs in the Steam version at the same time. It concerns a few relics and powers at the start of a turn; 69 of 4,800 dev runs of the 640M network end differently, 3,333 wins before and 3,340 after.
2. **A stricter table of what goes with a promised card** (352 marks for 383: a mark only where decks with the promised card also win more with the partner than without it): +0.60 (+-0.29) points on the 25 cards whose marks differ, 120 dev runs each.
   T1 to T5, their limits and the 16 held-out cards stay as they are.

2026-12-29 20:03, before any run of A-dev, of the pupil or of a test seed: one more correction from the same comparison under the training at 790M decisions, and the tests are played with it. **A card reward ends when its card is taken** (`patches/sts2-cli-rewards.patch`): Wing Charm drew dice for rewards already taken. 7 of 3,900 runs with a promised card end differently, 2,648 wins before and 2,649 after; the odds were the same.

2026-12-30 10:54, before any run of A-dev, of the pupil or of a test seed: a third correction from the comparison with the Steam version, under the training at 1,140M decisions, and the tests are played with it. **A potion that finds every slot taken is asked about before the map** (`patches/sts2-cli-rewards.patch`): the event Battleworn Dummy can pay one, and the question came only after the next room had been chosen. 123 runs played with and without the correction end the same.

2026-12-30 14:35, before any run of A-dev, of the pupil or of a test seed: **a further copy of the promised card is a card like any other.** A promise asks for one copy, but the mark stood on every copy on offer, and the 1,140M network
took 92% of the 1,214 further copies (Body Slam 2.18 a deck, 1.17 without a promise). Now a card in a reward, a bundle or a shop has the mark only until the deck holds one; the card in the deck keeps it. The same 3,900 dev runs of 13 cards, played by the
unchanged network: 34% of the further copies taken, 3,014 -> 3,048 wins (+0.87 +-0.28 points), the card in 46.8% of the final decks before and after, played in 14.6 instead of 15.6% of the fights. *steer* always meant the first copy only. In the training from 1,172M on.
T1 to T5 and their limits stay as they are.

2026-12-30 14:46, before any run of A-dev, of the pupil or of a test seed: **the final network is taught once more what goes with the promised card** (`scripts/teach_partners.py`, the lesson of 653M, strength 8), after its last look and before A-dev.
Practice wears the lesson off, because no reward pays for these cards: on the same seeds, told less not told, decks held 0.204 of them more at 640M, right after the first lesson, and 0.089 at 1,140M. Tried on the 1,140M network, 3,900 dev runs of
13 cards each, all with the mark on the first copy only: not taught again 3,048 wins and +0.102 cards a deck; strength 8 3,056 wins and +0.180; strength 16 3,030 wins and +0.291. Strength 8 is taken, because 16 costs 0.67 +-0.29 points against it.
Only the two rows of the mark change, so *none* and every run without a promise stay as they are. T1 to T5 and their limits stay as they are.

2026-12-30 22:53, after A-dev, while the runs of A-test were being played and before any of them was read: **one comparison more in the table of 12-29 12:50**. On the runs whose final decks hold the promised card under both conditions,
the cards and relics that go with it (`sts2_env/game/partners.json`), *own* less every other condition (`promise_table.py --partners`, one standard error, seeds as clusters). It asks what steering cannot give: a higher score for one card
fetches this card, and says nothing about the others. On A-dev: own less *steer:8:1* +0.132 +-0.008 a deck (5,220 runs), less *steer:16:1* +0.139 +-0.008, less *off* +0.143 +-0.008, less *on* +0.001 +-0.001. A-test is read the same way, and the number is
reported whatever it is. T1 on A-dev was +0.48 [-0.05, +1.00]: at the same use the promise was not cheaper than steering. T1 to T5 and their limits stay as they are.

## Results, 2026-12-31

The final network is the last look of the training (1,290M decisions) with the lesson of 2026-12-30 14:46. A-test: 250,800 runs, no engine error; where the card never came, *own* and *on* agree in all
21,831 runs. B-test: 98,400 runs, 3 engine errors.

| Condition | Runs | Won | Wins against *none* [95%] | Use | Held at the end | Kept where it was possible |
|---|---|---|---|---|---|---|
| none | 4,800 | 81.3% | | 8.0% | 18.2% | |
| own | 49,200 | 80.1% | −1.17 [−1.64, −0.68] | 20.3% | 52.1% | 94.6% |
| on | 49,200 | 79.9% | −1.41 [−1.90, −0.92] | 21.0% | 54.9% | 99.7% |
| off | 49,200 | 80.1% | −1.21 [−1.61, −0.82] | 20.3% | 51.7% | 93.8% |
| steer:8:1 | 49,200 | 80.7% | −0.57 [−0.95, −0.18] | 20.0% | 47.2% | 85.7% |
| steer:16:1 | 49,200 | 80.0% | −1.30 [−1.75, −0.85] | 23.5% | 51.7% | 93.8% |

| Test | Outcome | |
|---|---|---|
| T1 | at the same use (20.3%) *own* costs 0.54 points more than steering [0.26, 0.82] | **steering is cheaper**; the words "cheaper than steering" go |
| T2 | *own* is 0.14 points above the line [0.06, 0.21], shared p 0.001 | holds, but judging the moment is worth little |
| T3 | *on* plays the card in 0.67% more of the fights than *off* [0.61, 0.73], at 0.20 points [−0.07, 0.46], shared p 0.001 | holds |
| T4 | the 16 new cards gain 1.01 times as much as the trained ones [0.96, 1.06], shared p 0.001; the pupil's trained cards reach 98% of the gain they have in the final network | holds: an instruction it understands |
| T5 | 81 of 82 cards, shared p 0.001; not CORRUPTION, which was never taken | holds |
| Price | 1.17 points [0.68, 1.64] | holds (at most 3) |
| Waiting | 0.13 points [−0.03, 0.30] in 22,114 runs | holds (at most 1) |

**What goes with the card** (the tables of 2026-12-29 12:50 and 2026-12-30 22:53). Of 22,281 final decks with the promised card 48% hold at least one of its partners, of the decks that hold the same card without a promise 45%;
0.65 and 0.59 partners a deck (+0.06 [+0.05, +0.07]), won 82 and 83%. On the runs whose final decks hold the card under both conditions, partners a deck, *own* less the other condition:

| Less | Runs | Partners a deck |
|---|---|---|
| steer:8:1 | 20,941 | +0.139 ±0.004 |
| steer:16:1 | 22,501 | +0.144 ±0.004 |
| off | 22,511 | +0.141 ±0.004 |
| on | 24,074 | −0.000 ±0.001 |

So the promise brings them, not the judgement of when to take the card.

**Card by card.** Eleven of the 82 surely cost wins (points, shrunk): Havoc 2.9, One-Two Punch 2.6, Blood Wall, Drum of Battle, Juggling and True Grit 2.3, Rampage and Taunt 2.2, Perfected Strike 2.0, Stomp 1.9, Pact's End 1.8.
B-test, 13 cards with 2,400 runs each: *own* −1.41 [−1.89, −0.93], *on* −1.92 [−2.43, −1.42], *steer:8:1* −0.59 [−0.95, −0.20]. Every card is in [DECKS.md](DECKS.md).

**Looked at afterwards, not planned.** With the card in as many final decks (*own* 52.1%, *steer:16:1* 51.7%) the two cost the same: *own* less *steer:16:1* +0.13 ±0.14 points (49,200 pairs). *steer:16:1* plays the card in more fights,
because the second part of its rule asks for that.

**The finished player.** The network with search in all fights and outside them (`scripts/eval_search.py --rooms Boss,Elite,Monster --k 3 --worlds 4 --tau 0.02`) on seeds 3,000,000 to 3,001,199, used for nothing else:
1,051 of 1,200 won without a promise (87.6%), 1,048 with one of the 12 cards promised in each run (87.3%), −0.25 ±1.05 points. The network alone wins 80.1% of these seeds without a promise,
and 3,870 of 4,800 on seeds 3,000,000 to 3,004,799 (80.6%). With a promise the card is in 50.5% of the final decks, and 45.5% of the runs are won with it.

**What is left of the claim.** One network builds on any card named before the run, also on cards it was never told to use in training, for 1.2 points of win rate. Raising the score of the card in the finished network gets it played as often
for about half of that. The higher score does not bring the cards that go with it; the promise does.
