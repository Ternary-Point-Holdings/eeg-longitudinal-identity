# Pre-registration: confirmatory test on a third, untouched dataset (OpenNeuro ds007176)

Frozen on 10 December 2026, before any EEG signal of ds007176 was downloaded, opened or analysed.
A SHA-256 hash of this file is stored in `logs/v3_prereg_hash.txt` at the moment of freezing.

## What had been seen when this was written

- Only the public file listing and the small text files of ds007176 (`participants.tsv`, `README.md`,
  `dataset_description.json`, the `*_eeg.json`, `*_channels.tsv`, `*_scans.tsv` and `.vhdr` headers).
  Script: `inspect_ds007176.py`, `inspect_ds007176_b.py`; log: `logs/v3_inspect_ds007176.log`.
- No recording was read. The `derivatives/` folder of the dataset was not opened and will not be used.
- All hypotheses below come from the two earlier datasets (Dortmund ds005385, SWU ds004148).
- A 2026 preprint (Gebregergis, Yhdego & Teklu) reportedly used ds007176 with frozen EEG models. I have
  not read it, so nothing here is informed by its numbers.

## The dataset as its metadata describes it

- "Longitudinal EEG Test-Retest Reliability in Healthy Individuals", Henao Isaza et al., v1.0.2.
- 45 people with raw data. Visits are labelled V0, V1, V2, V3, V4; the README says about 7.2 months
  between visits. Visit sets: V0-V3: 24 people; V0,V1,V2,V4: 5; V0,V1,V2: 5; V0,V1,V3: 3; V0,V1: 2;
  V0 only: 6. So 39 people have two or more visits, 37 have three or more, 29 have four.
  This is fewer than the 35 four-visit people the plan hoped for, and more than its stop threshold of 30
  multi-visit people, so the dataset is used.
- Each visit has ONE eyes-closed (`task-CE`) and ONE eyes-open (`task-OE`) recording of about 5 minutes.
  There is no second recording on the same day, so "same-day" fixes cannot be tested here.
- 60 channels at 1000 Hz, identical channel list in all 300 files: 58 scalp channels plus HEO and VEO
  (eye channels, dropped). Reference: right mastoid. Mains frequency: 60 Hz (not 50).
- Exact dates are missing from many `scans.tsv` files, so time gaps are defined by visit label.

## Processing (fixed; same as Version 2 unless stated)

- 58 scalp channels in the file order, names mapped to the standard 10-05 names for sensor positions.
- Notch at the `PowerLineFrequency` read from each file's JSON, band-pass 0.1-75 Hz, resample to 200 Hz,
  8-second windows starting 8 s into the recording, at most 20 windows per recording (as for SWU),
  split into a first half and a second half (10 windows each). Each half is prepared on its own.
- Fingerprints: classical (`band_power`, `connectivity`, `coh_complex`; in the recorded reference
  `_orig` and in average reference `_car`), `ubm_tiny`, `ubm_base`, `ubm_base_random` (same network,
  random weights), `labram`, `cbramod`, `reve`; each network in the `_perchannel` and `_mean` read-out.
- CBraMod: its published 0.3-75 Hz filter, whatever Wave 2 shows.
- REVE filter: chosen from Wave 2 using Dortmund and SWU only. Rule: of the four filters
  (0.1-75, 0.5-75, 0.1-99.5, 0.5-99.5 Hz) take the one with the highest cross-visit plain accuracy of the
  final-layer `_perchannel` read-out, eyes closed, averaged over the two datasets; filters within one
  point of the best count as tied and the tie goes to 0.5-75, then 0.1-75, then 0.5-99.5.
- REVE "middle layer" = output of transformer block 11 of 22 (counting from 1). "Final layer" = the
  model's normal output, as in Version 2.

## Evaluation design (fixed)

- Units: (visit, half). Top-1 matching by cosine similarity, scored in both directions.
- Design A (all hypotheses except H3): the 39 people with two or more visits are split into 4 folds,
  10 repeats (permutation seeds 100..109, same scheme as Version 2). Training people = the other three
  folds plus the 6 single-visit people (who can only contribute to standardisation and to the
  identity-free PCA). For a visit pair (a, b), the probe and gallery are the test-fold people who have
  both visits; a visit pair with fewer than 5 such people in a fold is skipped. A person's score is the
  mean over all their scored comparisons.
- Design C (H3 only): the 24 people with V0-V3 are split into 2 folds, 20 repeats (seeds 200..219),
  gallery 12. Everyone else is always training. Same people and same gallery size at every time gap.
- Rungs: `within_recording` (first half vs second half of the same recording, every visit);
  `gap_1`, `gap_2`, `gap_3` (visit labels differ by 1, 2, 3; about 7, 14, 21 months);
  `all_cross_visit` (every pair of different visits); `future` (every pair that includes V2, V3 or V4,
  i.e. everything except V0-V1).
- Matchers. All statistics are fitted on training people only.
  - `plain`: standardise each feature with the mean and SD of training people's V0 halves; cosine.
  - `within|wccn`: PCA to K = min(100, training people - 2) then within-class whitening (shrinkage 0.1),
    fitted on V0 first half vs V0 second half (Version 2 definition).
  - `cross|wccn`: the same, fitted on V0 vs V1 (same half). This is also forward in time.
  - `pca_m20`: remove the top 20 principal directions (centred) of training people's V0 recordings
    ("All-but-the-Top", Mu et al. 2018). Needs no second recording and no identity labels.
  - `within_m20`: remove the top 20 directions (uncentred) of (V0 second half - V0 first half).
  - `nap_fwd_m20`: remove the top 20 directions (uncentred) of (V1 - V0) of training people
    (Nuisance Attribute Projection, Solomonoff et al. 2004). Scored on the `future` rung it is strictly
    forward in time: directions learned from the first two visits of other people, tested on later visits.
  - `fusion`: both models' similarity matrices are z-scored with the mean and SD of the corresponding
    training-people similarity matrix, then averaged 50/50. No fitted weight.
- Eyes closed is the primary condition for every hypothesis. Eyes open is reported as secondary.
- Also reported, not part of the confirmatory family: Rank-5, equal error rate, ROC-AUC, the exact
  full-space matcher defined in Wave 1, and everything else.

## Statistics (fixed)

- Each test is a paired comparison of per-person scores: mean difference, 95% bootstrap interval
  (10,000 resamples of people), two-sided sign-flip permutation p-value over people with B = 10,000,
  computed as (count + 1) / (B + 1).
- The eight primary tests below form one family, Holm-corrected, alpha = 0.05.
- Verdicts: CONFIRMED = predicted direction, Holm p < 0.05, and any stated size threshold met by the
  point estimate. CONTRADICTED = Holm p < 0.05 in the opposite direction. Otherwise NOT CONFIRMED.
- No test, read-out, matcher or subset will be swapped after seeing results. Any deviation forced by
  the data (for example a recording that cannot be read) will be listed in the results file.

## The eight primary hypotheses

All use eyes closed, Design A, top-1 accuracy, unless stated.

- H1 (within-recording does not tell you about later visits). Primary test: `ubm_base_pretrained_perchannel`,
  `plain`: `within_recording` minus `all_cross_visit` > 0, and the point estimate is at least 15 points.
  Descriptive companions (not tests): median `within_recording` accuracy over the nine per-electrode
  methods of Set A (band_power_car, connectivity_car, coh_complex_car, ubm_tiny, ubm_base, labram,
  cbramod, reve, and ubm_base_random in place of ubm_small) is at least 95%; Spearman rank
  agreement between `within_recording` and `all_cross_visit` over the eight non-random methods.
- H2 (a matcher fitted inside one recording is the wrong calibration). Primary test:
  `ubm_base_pretrained_perchannel`, `all_cross_visit`: `cross|wccn` minus `within|wccn` > 0.
  Secondary: the same difference minus the same difference for `ubm_base_random_perchannel` > 0;
  `within|wccn` minus `plain` (predicted: not above zero).
- H3 (recognition decays with time in the same people). Design C, `plain`,
  `ubm_base_pretrained_perchannel`: `gap_1` minus `gap_3` > 0. Secondary: the same for `coh_complex_car`;
  whether `gap_2` lies between them.
- H4 (All-but-the-Top helps). `ubm_base_pretrained_perchannel`, `all_cross_visit`: `pca_m20` minus
  `plain` > 0. Secondary: equal error rate falls.
- H5 (nuisance directions learned from earlier visits help on later visits).
  `ubm_base_pretrained_perchannel`, `future` rung: `nap_fwd_m20` minus `plain` > 0.
  Secondary: on `ubm_base_pretrained_mean`, `nap_fwd_m20` minus `pca_m20` > 0; equal error rate.
- H6 (pretraining matters). `all_cross_visit`, `pca_m20`: `ubm_base_pretrained_perchannel` minus
  `ubm_base_random_perchannel` > 0, and the point estimate is more than 20 points.
  Secondary: `ubm_base_pretrained_perchannel` minus `coh_complex_car` (both `pca_m20`): the 95% interval
  lies inside -10..+10 points ("no large gap either way").
- H7 (the network and phase coupling fail on different people). `all_cross_visit`, `pca_m20`: the 50/50
  fusion of `ubm_base_pretrained_perchannel` and `coh_complex_car` beats BOTH single methods. The p-value
  of H7 is the larger of the two paired p-values; the effect reported is the smaller of the two gains.
- H8 (REVE's middle layer beats its final layer). `reve` `_perchannel`, `plain`, `all_cross_visit`,
  REVE filter fixed by the rule above: block-11 output minus final output > 0.

## Fixed anchors for re-analysing the two earlier datasets (not confirmatory)

The Dortmund and SWU comparisons were chosen after seeing tables and stay exploratory. From now on the
classical anchors are fixed in advance instead of being picked as the best on the test data:
`coh_complex_car` for eyes closed; `coh_complex_car` and `band_power_car` for eyes open. Holm correction
is applied across all four dataset-by-eyes blocks together.
