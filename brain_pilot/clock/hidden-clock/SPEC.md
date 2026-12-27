# The hidden clock: frozen specification

Written before any computation of this experiment. The primary metric, pass rule and controls below are copied exactly from the assignment and
will not be changed. Anything added later is labelled exploratory in REPORT.md.

## Claim

Pretrained EEG models carry a 'how long has this person been in the lab' signal shared by strangers. A clock fitted on Dortmund orders another
laboratory's recordings 90 minutes apart, resets a month later, is stronger in pretrained models than in classical features, and is already
readable across 80 seconds. Splitting a benchmark by person therefore does not remove condition-order effects.

## Primary metric (verbatim)

Cross-lab order accuracy: Clock A, fitted on Dortmund only, applied to SWU. Mean of the shares of people whose session 2 reads later than session 1
and later than session 3, averaged over the four pretrained models and both eye conditions. 0.50 is chance.

## Pass rule (verbatim)

PASS needs all four.
(1) Primary at least 0.65, with the 95% person-bootstrap lower bound above 0.55.
(2) Reset: S2-vs-S1 and S2-vs-S3, taken separately, each have a lower bound above 0.50.
(3) Pretrained mean minus classical mean (same electrodes, same recipe) is at least 0.05, lower bound above 0.
(4) Clock B: pretrained order accuracy, pooled over SWU and ds007176 recordings, is at least 0.55, lower bound above 0.50 (bootstrap over people).

If 1-3 pass and 4 fails: 'a clock over hours only, so far', not a main-track claim about ordinary benchmarks.
KILL: primary below 0.55, or S2 not later than S3. The signal is then one laboratory's protocol.

Power, simulated by the proposer with 60 people: standard error about 0.04, so a true value near 0.60 would usually fail.

## Controls (verbatim)

POSITIVE. The clock on held-out Dortmund people. An eyes-open/closed classifier carried from Dortmund to SWU by the same remapping, to prove that
transfer works.

NEGATIVE. Dortmund before/after labels flipped at random per person (100 times): SWU order accuracy must centre on 0.50. Random-weight twins for
UBM and LaBraM (in both datasets).

EXPOSES RECORDING DRIFT.
(a) The month-later session is the key test. Equipment drift moves in one direction with calendar time, so it cannot make session 2 read later than
BOTH session 1 and session 3. A clock of time on the day can.
(b) Dortmund equipment cannot be shared with SWU.
(c) A 'calendar' direction trained on Dortmund visit 1 vs 2 should not order SWU session 1 vs 3.
(d) Clock A on ds007176 consecutive visits should stay near 0.50.
(e) Repeat UBM, LaBraM and classical with the 0.5 Hz high-passed files in feats_hp05 (names end in _f05 or contain _f05_75). If the clock vanishes,
it was slow electrode drift.
(f) Repeat using only log recording amplitude ('amp'), to rule out loudness.

This design cannot separate fatigue from gel drying or warm-up. The wording must stay 'time in the lab'.

## Recipe (from the assignment)

- Clock A: Dortmund, halves averaged, each feature divided by its SD over all Dortmund recordings of that eye state; 416 differences (post - pre, both
  visits); ridge without intercept to target +1; penalty from {.01,.1,1,10,100} x mean kernel diagonal by 5-fold cross-validation over people; EC and EO
  separately; frozen. SWU divided by SWU's own SD. Order accuracy = share of people with a positive difference for S2 vs S1, S2 vs S3, S3 vs S1.
- Clock B: the same on second half minus first half inside each Dortmund recording (832 differences), applied to every SWU and present ds007176 recording.
- Part C (reported, not a gate): Dortmund, 4 folds x 5 repeats (default_rng(100+rep)); eyes closed vs open trained at visit 1; fixed order (closed from
  before, open from after; averaged with the mirror) against an honest counterbalanced design with the same number of training examples; tested on new
  people at visit 2 in the matching design; also sex as the label; both rankings of the seven methods.
- Part D (reported): placebo benchmark, label = before or after, new people, unpaired accuracy.
- Statistics: order accuracy averaged per person over models and eyes, then 10,000 person bootstraps.
- Develop on Dortmund only; apply frozen weights once to SWU and ds007176; no refitting, no labels from them, no change of model list or read-out.

## Details the assignment left open, fixed here before computing

1. Electrodes: the Dortmund clock is refitted once per target electrode set (60 shared with SWU, 54 shared with ds007176), always on Dortmund only.
   Shared electrodes are kept in Dortmund order.
2. The penalty is the one with the best held-out order accuracy in the 5 folds (folds from default_rng(0)); ties go to the larger penalty.
3. Features with SD below 1e-6 get weight zero. An exact tie in a difference counts 0.5.
4. Clock B uses the same SD as Clock A (over recordings, halves averaged).
5. Pooling for pass rule 4: each recording counts once per model and eye; people from both datasets are resampled together (105 people), and the
   statistic is correct orderings / orderings.
6. Label flips: one random sign per Dortmund person, applied to all of that person's differences, the same signs for every model and eye, penalty kept.
   The first 100 are the registered control. 2,000 are drawn in all to give the primary a permutation p-value with the +1 correction. This matters
   because a person bootstrap does not cover the possibility that ANY direction would order SWU sessions the same way for everybody (all people share a
   protocol): the spread of the flipped clocks shows that.
7. Eye-state classifier: same recipe on EO minus EC differences (832), SD over both eye states.
8. Part C classifier: ridge on features standardised with the training examples of that design, penalty from the same grid by closed-form
   leave-one-out; targets coded so that both classes weigh the same, threshold zero; balanced accuracy for sex. Counterbalanced design = a random half of
   the people contribute (closed before, open after) and the other half the reverse, averaged with the complementary assignment; the same for test people.
9. The frozen weights are written to disk, with a checksum, before any SWU or ds007176 file is opened. A smoke run prints only shapes, not scores.
