# Confirmation tests: rules fixed before any COG-BCI EEG was downloaded

Written 26 December 2026. Seen so far from COG-BCI: the info PDF, trigger list, questionnaires, the notebook with task orders, and the
list of file names and sizes for person 1. No EEG sample has been read. This is a local, hashed record, not a public registration.

SWU (ds004148) is NOT untouched: its rest recordings gave the first cross-lab clock result, and its task features were used earlier for
matching people. Task decoding under fixed or balanced order was never computed on it.

## Common processing (COG-BCI)
- 29 adults, 3 weekly sessions. Electrode Cz is dropped for everybody (missing in people 1-9), and so is ECG. 50 Hz mains.
- Models see all remaining EEG electrodes. Features compared with Dortmund use only the electrodes present in both, matched by name.
- 8-second windows, 200 Hz, the filters used for each model on Dortmund: Meta base own processor; LaBraM 0.1-75; CBraMod 0.3-75;
  REVE 0.5-99.5; classical 0.1-75. 50 Hz notch.
- Rest (one minute): windows start at 1 s, up to 7, used as an even number (6). Tasks: skip the first 8 s, first 20 windows, as for SWU.
- Feature of a recording = mean over its windows. A recording that is missing or shorter than 4 windows is left out and listed.
- Before any COG-BCI result: the local pipeline must reproduce stored SWU features for one recording (cosine at least 0.99 per model).

## Test 1a: the shared clock (start against end of a session)
- Direction: fitted on 208 Dortmund people (before against after), same ridge, penalty rule and scaling as `hidden-clock` clock A, on the
  shared electrodes. COG-BCI features are divided by their own SD over recordings (no labels used).
- Score: in each session and eye state, is RS_End placed later than RS_Beg? Mean over 4 pretrained models, 2 eye states, sessions.
- PASS needs all of:
  1. accuracy at least 65%, lower 95% limit (10,000 resamples of people) above 55%;
  2. at least 5 points above the best of three simple frozen baselines: head-average band power (common average reference; FCz/original
     reference), both with ridge penalty 100, and loudness.
- Reported: each model, untrained twins, classical per-electrode features, 2,000 before/after label flips on Dortmund, result without Meta's
  model (its training list includes Hinss2021Open, a related study that may share participants).

## Test 1b: a personal change
- Change = End minus Beg in one session, both eye states joined, Meta base averaged over electrodes; features scaled by SD over recordings;
  the group-mean change of that session is subtracted.
- Score: for each pair of sessions (both directions), the share of other people whose change is less similar (cosine) than the person's own.
- PASS: mean at least 65%, lower 95% limit above 55%.
- Reported: the other models, band power, untrained twin, residual after removing what resting level predicts (ridge, people held out),
  own-label shuffle (expected 50%).
- Known weakness: one-minute recordings are noisier than Dortmund's, so a miss is weaker evidence against than a pass is for.

## Test 2: does a fixed task order inflate task-decoding scores?
- People are never shared between training and test: 4 folds, 10 repeats. Classifier: the ridge of `hidden-clock/job3_benchmark.py`,
  one vector per recording. Models: 4 pretrained (primary); classical and untrained twins reported.
- The same test recordings are scored in both arms. Only the order in the training recordings differs; numbers of training recordings match.
- COG-BCI: real order inside a session, from the notebook. Fixed = all training sessions have task A before B, tested on sessions with A
  before B; and the mirror image. Balanced = training sessions half and half, tested on the same sessions.
  Primary: the six load contrasts inside one task (0/1/2-back; MATB easy/medium/difficult). All 28 pairs are reported.
- SWU: three tasks (memory, music, arithmetic), three pairs. Fixed = task A from session 1, task B from session 2 (about 90 minutes later),
  and the mirror image. Balanced = half the people each way. The order inside a session is unknown to us and equal in both arms.
- Overstatement = fixed accuracy minus balanced accuracy, in points, averaged over pairs and pretrained models.
- PASS: at least 5 points in BOTH datasets, each with a lower 95% limit above 0.
- FAIL: under 2 points in EITHER dataset. Anything else: IN BETWEEN.
- Reported: trained in a fixed order and tested on the opposite order; every model; session placebo in SWU (same task, session 1 against 2).

## What follows
- 1a and 2 both pass: the shared-clock paper goes ahead. 2 fails: no NeurIPS main-track claim about benchmarks.
- 1b fails: the personal half is dropped from the headline.
- Everything not listed above is exploratory and will be labelled so. No threshold will be changed.
