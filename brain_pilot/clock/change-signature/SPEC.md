# SPEC: change-signature (written before any computation, 26 Dec 2026)

Sections 1-4 are copied from the assignment and are frozen. Section 5 fixes details the assignment left open; it was also written
before any number was computed. Anything added later is labelled EXPLORATORY in REPORT.md.

## 1. Claim
After removing the group-average change and everything predictable from a person's resting level, the vector (after-tasks minus
before-tasks) at visit 1 matches the same person's change vector about five years later. The match is stronger than any shared function
of resting level can produce, and stronger than the drift between two halves of one recording.

## 2. Primary metric
Residual AUC_all: the chance that a person's own five-years-later change is more similar than a stranger's, after removing the
level-predicted part. Meta base averaged (ubm_base_pretrained_mean), eyes closed and open joined, all 208 people held out in turn.
0.50 is chance.

## 3. Pass rule
PASS only if all four hold.
(1) Residual AUC_all is at least 0.65, with the 95% person-bootstrap lower bound above 0.58.
(2) Residual AUC_all AND AUC_look each exceed the 97.5th percentile of the raw-matched null, worst of the four families.
(3) Matched-noise real change beats pseudo-change on AUC_all, paired 95% interval above 0.
(4) The point estimate of residual AUC_all is above the null's 97.5th percentile in at least one classical fingerprint
    (band_power_car or coh_complex_car), with that fingerprint's own matched null.
KILL: residual AUC_all is inside the null range, or pseudo-change does as well. Then "personal change" is only resting level, and that
is reported as a clean negative. Raw AUC above chance counts for nothing; it is already implied by stored numbers.

## 4. Controls
POSITIVE. Eyes-open minus eyes-closed change, visit 1 against visit 2, same code; it should repeat. Synthetic check: add a known
personal response to the null and confirm the test detects it.
NEGATIVE. The matched level-only null. People shuffled at visit 2 (must give 0.50). Pseudo-change inside one recording. Random-weight
twin (reported).
EXPOSES RECORDING DRIFT.
(a) Any constant offset between visits cancels in post minus pre, and a drift shared by everyone cannot favour the right person.
(b) A personal electrode-settling drift should also appear in pseudo-change and should weaken in the 0.5 Hz high-passed features.
    coh_complex_car uses only 8-30 Hz.
(c) Repeat after regressing out the change in log recording amplitude (tensor 'amp').
(d) Repeat without people whose amp exceeds 100 anywhere, and without sub-005 and sub-516.
REPLICATION, unchanged code: two disjoint halves of the Dortmund people (seed 20261226), each run alone with 4 folds, both must give
residual AUC_all with a lower bound above 0.50; EC alone and EO alone; eyes-open minus eyes-closed change in SWU (session 1 vs 3) and
ds007176 (first vs second visit).

Pipeline (from the assignment): reps 0-4, perm=default_rng(100+rep).permutation(208), test=perm[f::4]. 1. Average halves; z-score with
the training people's visit-1 recordings (pre and post pooled); drop SD<1e-6. 2. D_v=post-pre, M_v=(pre+post)/2; subtract the training
mean of D_v per visit and the pooled training mean of M. 3. Dual ridge M->D on training people, both visits pooled (312 rows), penalty
{.01,.1,1,10,100} x mean kernel diagonal by closed-form leave-one-out; subtract for test people; remove each residual's component along
that person's own centred level. 4. S[i,j]=cos(residual D_1 of i, residual D_2 of j). Per person AUC_all, AUC_look (15 same-sex test
people with the most similar level, cosine of M_1+M_2), top-1; average over repeats.
Matched null: change = amplitude x shared function of level + the real change vector of ANOTHER person from the same side of the split,
shuffled independently at each visit. Families (a) proportional to level, (b) random low-rank linear, (c) random tanh, (d) rank-1:
training group-mean change scaled by a random linear function of level. Bisect the amplitude until raw AUC matches within .005; 200
draws of 4 folds; 97.5th percentile of AUC_all and AUC_look; worst family. Stress test (reported only): random Fourier features.
Statistics: 10,000 person bootstraps of per-person values.

## 5. Details fixed by me before computing
- "Raw AUC" = AUC_all of the centred D_v after step 2 and before step 3. Ties count one half. Rows are visit-1 probes.
- Null draw b uses the folds of repeat b mod 5. One random map per draw, shared by its 4 folds. "Another person" = a random derangement
  (one random cycle), so nobody keeps their own vector. The observed value averages 5 repeats and a null draw uses one, which makes the
  null slightly wider, i.e. conservative. The amplitude is bisected on the same 200 draws. If a family cannot reach the observed raw AUC,
  its largest achievable value is used and this is stated.
- Families (b), (c) and the stress test act on the top 40 whitened level components and write into the top 20 change components, exactly
  as in the prototype. (d) uses the pooled training mean change and a random direction in the 40 whitened level components.
- Null p-value = (1 + draws at least as large as observed)/(1 + 200). Person-level p-value = sign flip of (AUC_i - 0.5), 10,000 flips, +1.
- Pseudo-change: level = mean of the two halves of that recording. Matched-noise real change: level = mean of the two halves used.
  z-scoring is the one from step 1.
- Eyes-open minus eyes-closed on Dortmund uses the before-tasks recordings only, so it is one recording minus one recording.
  Level = mean of the two eye states. No sex data is loaded for SWU and ds007176, so AUC_look is not computed there.
- ds007176: people present at both of the first two visits. SWU: sessions 1 and 3 of 3.
- Synthetic check: (i) personal response only (one other person's visit-1 change vector, given identically at both visits, added to the
  shuffled noise) with raw AUC matched to the observed one; (ii) half of the raw excess from the worst null family, the rest personal.
  Report the share of 200 draws above the null's 97.5th percentile (power).
- Amplitude control: the changes in log amp (all columns of 'amp') are regressed out of D on training people, both visits pooled.
- USE TEST. Nothing from 2post may enter the forecast. The assignment's level M_2 contains 2post, so the level-predicted change is
  evaluated at the visit-1 level M_1, and the look-alike is the closest same-sex test person by M_1. c is fitted by least squares on
  training people with leave-one-out ridge residuals, separately for own and look-alike; look-alike with the own c is also given.
  Second baseline: ridge from the before-tasks recording alone (1pre and 2pre pooled) to the change, evaluated at 2pre. Outcome:
  reduction in squared error against the forecast without any D_1 term.
- Cheap exact trick: all rows are rotated into their own span when there are more features than rows; nothing in the pipeline depends
  on the rotation.
