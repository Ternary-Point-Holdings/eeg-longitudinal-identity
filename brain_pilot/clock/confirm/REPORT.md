# Confirmation tests: results (27 December 2026)

Rules: SPEC.md (locked 23:38 on 26 December, before any COG-BCI EEG was downloaded) and SPEC_AMENDMENT_1.md (reference electrode, before any
COG-BCI feature was computed). All in points of accuracy; brackets are 95% intervals from resampling people. Chance is 50.

| Test | Result | Needed | Verdict |
|---|---|---|---|
| 1a. Dortmund before/after direction orders start and end of a session in 29 new people (COG-BCI) | 85.8 [82.0, 89.4]; 24.9 [16.8, 33.2] above loudness, the best simple baseline | 65, lower limit 55, lead 5 | **PASS** |
| 1b. A person's own change is matched across weekly sessions | 58.6 [52.2, 65.0] | 65, lower limit 55 | **FAIL** |
| 2. Fixed task order inflates task decoding, SWU (session 1 against 2) | 3.55 [2.19, 4.87] | 5 in both | below the bar |
| 2. Same, COG-BCI (real order inside a session) | 0.57 [-0.19, 1.36] | 5 in both; under 2 in either = fail | **FAIL** |

Consequences fixed in advance: no main-track claim about benchmark damage; the personal half leaves the headline.

## Checks
- Local pipeline against stored features, one recording: cosine 1.000 for all four models and all classical features.
- 1a with the reference as recorded: 80.0 [75.1, 84.8], pass. 1b: 58.5, fail. Without Meta's model: 86.0. Correction added later on 27 December: the package's extended training
  list names a copy of COG-BCI people 1-15 themselves, not just a related study. People 16-29 alone: 88.7 (Meta's model 91.7).
- 1a per model: REVE 93.7, Meta 85.1, LaBraM 83.9, CBraMod 80.5. Classical per-electrode: 64.9 to 69.0. 2,000 flipped directions: p = 0.0005 (floor).
- Separate code (recheck.py; features averaged over electrodes): 1a 80.3 [76.0, 84.3]; Test 2 COG-BCI 0.73 [0.12, 1.36]. Same verdicts.

## Exploratory, after seeing the results
- Loudness removed: 82.0. Front electrodes only 82.9, back only 79.3. Plain mean difference without ridge 79.3.
- The clock resets: next week's start reads earlier than this week's end in 77.4 [71.8, 83.0]; week number is unreadable, 50.0 [44.2, 55.8].
- Comparing different people without pairing: AUC 0.665, so the clock is much weaker without the person's own reference recording.
- The Dortmund direction also follows the position of a task inside the session (0-7): correlation 0.30 averaged over models (REVE 0.53, Meta
  0.33, LaBraM 0.19, CBraMod 0.15) after removing task and session means; order shuffled: 97.5th percentile 0.05, p = 0.002 (floor). This also
  shows that the order file was read correctly, so the small Test 2 effect there is not a parsing error.
- SWU, trained in one order and tested in the opposite one: 53.8 against 59.9 balanced. In REVE 48.8, below chance.

## Limits
- "Later in the visit" is not separated from time of day, tiredness, tasks or electrode settling.
- The tasks of a pair were about three positions apart in COG-BCI but in sessions about 90 minutes apart in SWU. This may explain the
  smaller effect, but it was not tested.
- SWU was not an untouched dataset. COG-BCI rest recordings last one minute, so 1b had less power than in Dortmund.

## Deviations
- 15 task pairs reported instead of 28: PVT and Flanker were not downloaded. The six primary pairs are complete.
- Untrained twins could not be used in 1a: their random weights could not be reproduced with the local PyTorch version.
- Meta's model ran with the package's own standard attention path (no flash attention on Windows); see the cosine check.
