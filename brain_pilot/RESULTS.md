# Pilot: are per-person adapters a fingerprint? (2026-12-09)

**Answer: yes, in this pilot.** An adapter trained on half of a person's recordings picks out the same person's
adapter from the other half 97% of the time (chance is 1%), clearly better than two simpler methods (73% and 76%).
The big caveat is that both halves come from the same visit, so part of this may be the recording setup rather than the brain.

## Setup
- Data: Healthy Brain Network EEG, release 1 (OpenNeuro ds005505). First 100 people with resting state; 96 had enough data. Ages about 5 to 21.
- Each person's recordings were split by task into two non-overlapping sets, A and B (about 130 to 150 eight-second windows each, 129 channels).
- Model: Universal Brain Model, "tiny" EEG encoder (5.6M weights), frozen.
- Adapter: LoRA rank 4 on the query and value projections of all 12 layers (36,864 numbers per person), 100 training steps.
- Training goal (needs no labels): with half of the input blanked out, reproduce what the frozen model outputs for the full input.
- Four adapters per person: sets A and B, two random starts each. 384 adapters in total.
- All data and adapters are on the Modal volume `brain-pilot`; only small result files are local.

## 1. Identity: match a person's set-A fingerprint to their set-B fingerprint (96 people, chance 1.0%)

| Fingerprint | Correct first guess | Correct within 5 guesses |
|---|---|---|
| Adapter weights | 96.9% | 99.0% |
| Adapter weights, different random start for A and B | 97.4% | 99.0% |
| Frozen model's average output (no adapter) | 76.0% | 89.1% |
| Brain-wave band power per channel | 72.9% | 79.2% |

Matching is plain cosine similarity after removing the group average. No classifier was trained for any row.

## 2. Does a person's own adapter fit them better than someone else's?

Error on held-out recordings of the person (set B), lower is better:

| Adapter used | Error |
|---|---|
| None | 0.639 |
| Another person's (average of 3 random people) | 0.233 |
| Their own (trained on set A) | 0.213 |

The person's own adapter beat another person's for 95 of 96 people (8.6% lower error on average).
Most of the gain is generic (any adapter learns the fill-in task); the personal part is small but very consistent.

## 3. Traits read from the fingerprint (5-fold cross-validation, 96 people)

| Trait | Adapter | Frozen model output | Band power |
|---|---|---|---|
| Age (correlation) | 0.73 | 0.73 | 0.56 |
| Sex (AUC, 0.5 is chance) | 0.78 | 0.85 | 0.60 |
| Four symptom scores (correlation) | about 0 | about 0 | about 0 |

Adapters carry age and sex, but no better than the frozen model's output. Symptom scores were not predictable by any
method at this sample size.

## What this does and does not show
- Shown: adapter weights separate people far better than the two simple fingerprints, and the result does not depend on the random start.
- Not shown: that this is the brain rather than the session. Sets A and B were recorded in the same visit with the same cap
  placement, so the adapter may partly be learning the cap fit and noisy channels. The 5-year retest data (Dortmund) is the test for this.
- Not shown: an advantage for trait prediction. On traits, adapters tie or lose to the frozen model's output.
- The baselines are simple. A trained identification model on raw EEG would likely score higher than 76% and must be added before any claim.
- One model size, one adapter setting, one data split, 96 people. No tuning was done, in either direction.
- An earlier analysis run had a bug that weakened the band-power baseline (69% instead of 73%); the table uses the fixed run.
  The buggy output is kept in `results/analyze_v1_buggy_spectral.json`.

## Files
- `pilot.py`: the whole pipeline (prep, train, analyze). `recon.py`: first look at the data and model.
- `results/analyze.json`, `results/train.json`, `results/prep.json`; logs in `logs/`.

---

# Cross-day test: does the fingerprint survive five years? (2026-12-09)

**Answer: partly, and the adapter stays ahead of the simpler methods.** Across five years the adapter picks the right
person out of 208 about 59% of the time when a whole session is used (chance is 0.5%). The two simpler methods get 42% and 50%.

## Setup
- Data: Dortmund Vital Study resting EEG (OpenNeuro ds005385, CC0). All 208 adults recorded in both 2017 and 2022; none dropped.
- Each session has two blocks, before and after about two hours of tasks with the cap left on. Each block is about
  5.5 minutes (40 eight-second windows, eyes closed plus eyes open), 64 channels.
- Four adapters per person, one per block, same model and settings as the first pilot. 832 adapters in total.
- Pipeline: `dortmund.py`. Results: `results/dortmund_analyze.json`. Logs: `logs/dvs_*.log`.

## 1. Identity (208 people, chance 0.5%), correct first guess

| Fingerprint | Same day, 2 hours apart | 5 years apart, one block each | 5 years apart, whole session each |
|---|---|---|---|
| Adapter weights | 66.8% | 39.0% | 59.1% |
| Frozen model's average output | 49.9% | 33.7% | 49.5% |
| Brain-wave band power per channel | 48.9% | 26.7% | 41.6% |

Correct within 5 guesses, five years apart, whole session: adapter 76.4%, frozen model 66.6%, band power 57.5%.

## 2. Does a 2017 adapter still fit the same person in 2022?

The adapter trained on a person's first 2017 block, applied unchanged to held-out recordings (error, lower is better):

| Tested on | Own adapter | A stranger's adapter | Own is better for |
|---|---|---|---|
| Same day (2017, after the tasks) | 0.209 | 0.222 | 93.8% of people |
| Five years later (2022) | 0.216 | 0.227 | 94.7% of people |

The personal advantage is small (about 5%) but barely shrinks over five years.

## What this does and does not show
- Shown: the fingerprint is not only the recording session. A new cap placement and five years of ageing lower the
  match rate, but it stays about 100 times above chance.
- Shown: the adapter leads both simpler fingerprints in every column, by 5 to 18 points.
- Not shown: that the lead is statistically reliable. No significance test was run on the adapter-versus-baseline gaps.
- Not shown: that it beats strong methods. The baselines are still untrained matching; connectivity fingerprinting and a
  trained identification model are the comparisons that matter.
- The 67% same-day figure here is not comparable with the 97% in the first pilot: this study has twice as many people
  and about a third of the recording time per adapter, and only resting data.
- Still one model size and one adapter setting, untuned.

---

# Stronger comparators and significance tests (2026-12-09)

**Answer: the adapter does not beat the established method.** Brain-connectivity fingerprinting, the standard technique
in this field, identifies people better than the adapter in every test, and adding the adapter on top of the
non-adapter features gives no gain.

## What was added
- Connectivity fingerprint: how strongly each pair of channels moves together, in six frequency bands, per person.
- "All non-adapter": connectivity, band power and the frozen model's output combined.
- A trained matching step for every fingerprint (PCA plus within-person covariance whitening, the standard
  speaker-verification recipe), fitted on other people only: 4 folds over people, 5 repeats. The gallery is the held-out fold.
- Paired significance tests over people (bootstrap confidence interval, sign-flip permutation p-value).
- Pipeline: `strong.py`. Results: `results/strong_dvs.json`, `results/strong_hbn.json`. Log: `logs/strong.log`.

## 1. No training, full gallery (correct first guess)

| Fingerprint | Adults, 5 years apart (208) | Adults, same day (208) | Children, same day (96) |
|---|---|---|---|
| Connectivity | 66.3% | 90.1% | 99.5% |
| Adapter weights | 59.1% | 66.8% | 96.9% |
| Frozen model's output | 50.7% | 49.0% | 77.6% |
| Band power | 42.1% | 48.9% | 72.9% |

Adapter minus connectivity: 5 years, -7.2 points (95% CI -13.2 to -1.0, p = 0.03); adults same day, -23.3 points
(CI -27.4 to -19.4, p < 0.001); children, -2.6 points (CI -5.7 to -0.5, p = 0.12).
The adapter's lead over the frozen model's output is reliable: +8.4 points across 5 years (CI +2.6 to +14.2, p = 0.003).

## 2. With a trained matching step, tested on held-out people

| Fingerprint | Adults, 5 years apart (gallery 52) | Adults, same day (gallery 52) | Children, same day (gallery 24) |
|---|---|---|---|
| All non-adapter combined | 97.0% | 97.1% | 97.8% |
| All non-adapter plus adapter | 96.3% | 97.0% | 98.9% |
| Connectivity | 94.4% | 99.3% | 100.0% |
| Adapter weights | 91.7% | 94.3% | 99.9% |
| Frozen model's output | 87.3% | 82.4% | 97.6% |
| Band power | 85.2% | 91.7% | 87.9% |

Across 5 years the adapter is 5.3 points below the combined non-adapter features (CI -7.4 to -3.4, p < 0.001), and
adding the adapter to them changes nothing (-0.7 points, CI -1.6 to +0.2, p = 0.18).
These galleries are smaller than in section 1, so the percentages are not comparable between the two tables.

## What this means
- The claim "adapters are a better fingerprint than existing methods" is not supported. Connectivity is as good or better,
  costs no training, and the adapter adds no identity information beyond it.
- What still stands: an adapter that was never trained to identify anyone still identifies its owner five years later
  far above chance (59% of 208 untrained, 92% of 52 with a trained matcher). That is a privacy leak if adapters are shared
  while raw recordings are kept private.
- The earlier result that a person's own adapter fits them slightly better than a stranger's (about 5%, stable over five years) is unaffected.
- Not done: an end-to-end network trained on raw EEG to identify people. It would be another non-adapter comparator and
  could only make the adapter look weaker, not stronger.
- The run ended with a Modal client shutdown error after both results were returned and saved; it did not affect the numbers.

---

# Person or session? Identity at three time gaps (2026-12-09)

**Answer: mixed.** Read out fairly, the foundation model is as good a five-year fingerprint as connectivity, so the
earlier "model is worse" result was an artefact of how I read it out. But an identity detector trained inside one
recording, which is how the 2026 audits measure identity, loses far more over five years on the model's output than on connectivity.

## Setup
- Same 208 Dortmund adults, same stored data. Unit of data: half of one 3-minute recording (about 80 seconds).
- Gaps: two halves of one recording (minutes); before vs after the 2-hour task block (same visit); 2017 vs 2022 (five years).
- Eyes closed and eyes open analysed separately. Tables below are eyes closed; eyes open shows the same pattern at lower levels.
- Model read-outs: final layer averaged over everything (what I used before), final layer averaged per channel
  (64 x 192 numbers; fixed as the primary read-out before the run), every layer, and a random-weights copy of the model.
- Competitors: amplitude connectivity, coherency (the October preprint's family), band power.
- Pipeline: `ladder.py`. Results: `results/ladder.json`. Log: `logs/ladder.log`.

## 1. No training (gallery 208, chance 0.5%), eyes closed

| Fingerprint | Minutes | 2 hours | 5 years |
|---|---|---|---|
| Model, per channel | 99.9% | 90.7% | 60.6% |
| Connectivity | 97.9% | 82.9% | 55.8% |
| Coherency (complex) | 93.8% | 75.7% | 61.3% |
| Model, averaged over everything | 94.4% | 45.3% | 36.8% |
| Band power | 83.5% | 38.4% | 29.4% |
| Random-weights model, per channel | 26.4% | 15.1% | 11.7% |

Model per channel minus connectivity at 5 years: +4.8 points (95% CI +1.1 to +8.6, p = 0.01).

## 2. Identity detector trained inside ONE recording, tested on other people (gallery 52), eyes closed

| Fingerprint | Minutes | 2 hours | 5 years |
|---|---|---|---|
| Coherency (complex) | 99.1% | 94.6% | 80.6% |
| Connectivity | 99.9% | 97.2% | 75.7% |
| Model, per channel | 100.0% | 90.9% | 58.3% |

Model minus connectivity at 5 years: -17.3 points (CI -20.9 to -13.7, p < 0.001). At minutes the two are tied.

## 3. Identity detector trained on recordings spanning all gaps (gallery 52), eyes closed

| Fingerprint | Minutes | 2 hours | 5 years |
|---|---|---|---|
| Coherency (complex) | 99.3% | 96.1% | 89.4% |
| Connectivity | 99.9% | 98.3% | 88.5% |
| Model, per channel | 100.0% | 98.4% | 83.7% |

Model minus connectivity at 5 years: -4.7 points (CI -7.2 to -2.5, p < 0.001).

## What this shows
- Every method is near-perfect inside a recording and loses about 40 points over five years without training.
  Identity measured inside one recording overstates stable identity for every fingerprint, not only for the model.
- The read-out decides the answer. Averaging the model's output over channels throws away most of its identity
  information (45% at two hours against 91% per channel). My earlier "51% against 66%" comparison used that averaging and is withdrawn.
- Pretraining matters: the random-weights copy is far below the trained model at every gap.
- The model-specific finding: training an identity detector inside one recording helps connectivity across five years
  (56% untrained to 76%) but does not help the model (61% to 58%, on a gallery four times smaller). The directions that
  separate people in the model's output within a recording are less stable over years than those in connectivity.
- Eyes open vs closed inside the same block: model per channel 94.5%, connectivity 73.7%. The model is more robust to that state change.

## Limits
- One model (the small released "tiny" version), one trained-metric recipe (100 principal components, then whitening), 208 people.
- Sections 1 and 2-3 use different gallery sizes, so percentages are not comparable between them.
- The two-hour gap also includes two hours of tasks, and no paper confirms the cap stays on, so it is not a pure "same cap" control.
- The 2017 and 2022 recordings share a nominal setup, but hardware drift between them is undocumented and would count as "time" here.
- No adapters in this test.

---

# Person or session, across six models (2026-12-10)

**Answer: the pattern holds across models.** For all six pretrained models, an identity detector trained inside one
recording is near-perfect within that recording and then loses more over five years than the same detector on
connectivity. With no training the picture is mixed: Meta's models match or beat connectivity, the other three do not.

## Setup
- Same 208 Dortmund adults, same three gaps, same 80-second units, eyes closed and open separately.
- Models: Universal Brain tiny / small / base (5.6M / 22M / 85M weights), LaBraM (5.8M), CBraMod (4.9M), REVE (69M).
  Each also run with random weights. Read-out: final-layer tokens averaged over time, per channel (fixed in advance).
- LaBraM, CBraMod and REVE were loaded through the braindecode library's ports of the released weights.
- Inputs: Meta models read their own processor's output. The others read a neutral preparation (0.1-75 Hz, 50 Hz notch,
  200 Hz): LaBraM and CBraMod in units of 100 microvolts clipped at +-500 microvolts; REVE as per-channel z-scores clipped at +-15.
- EEGPT was dropped: it expects 256 Hz and its own channel set, so running it here would not be a fair test.
- Pipeline: `prep_uv.py`, `ladder2.py`. Results: `results/ladder2.json`. Logs: `logs/ladder2_*.log`.

## 1. Identity detector trained inside ONE recording, tested on other people (gallery 52), eyes closed

| Fingerprint | Minutes | 2 hours | 5 years | 5 years, minus connectivity (95% CI) |
|---|---|---|---|---|
| Coherency | 99.1% | 94.6% | 80.6% | |
| Connectivity | 99.9% | 97.2% | 75.7% | |
| LaBraM | 99.8% | 89.8% | 71.1% | -4.5 (-8.1 to -1.0), p = 0.017 |
| CBraMod | 98.8% | 81.5% | 67.6% | -8.1 (-11.9 to -4.1), p < 0.001 |
| Universal Brain base | 100.0% | 93.5% | 64.5% | -11.1 (-14.6 to -7.5), p < 0.001 |
| Universal Brain tiny | 100.0% | 90.9% | 58.3% | -17.4 (-21.1 to -13.9), p < 0.001 |
| Universal Brain small | 100.0% | 92.2% | 54.5% | -21.1 (-25.0 to -17.2), p < 0.001 |
| REVE | 100.0% | 76.5% | 22.3% | -53.4 (-57.7 to -49.0), p < 0.001 |

All six models trail connectivity at five years, and all six trail coherency (p < 0.001 each).
Eyes open: same ordering; five of six trail connectivity significantly (LaBraM -3.0, p = 0.11).

## 2. No training (gallery 208, chance 0.5%), eyes closed

| Fingerprint | Minutes | 2 hours | 5 years |
|---|---|---|---|
| Universal Brain base | 99.8% | 91.3% | 68.2% |
| Coherency | 93.8% | 75.7% | 61.3% |
| Universal Brain tiny | 99.9% | 90.7% | 60.4% |
| Universal Brain small | 99.9% | 90.7% | 59.2% |
| LaBraM | 98.8% | 77.6% | 57.0% |
| Connectivity | 97.9% | 82.9% | 55.8% |
| CBraMod | 96.1% | 63.4% | 46.3% |
| REVE | 99.9% | 83.2% | 28.2% |

Universal Brain base beats connectivity at five years by 12.4 points (CI +8.6 to +16.3). LaBraM, tiny and small are level
with it. CBraMod (-9.5) and REVE (-27.6) are below it.

## 3. Detector trained on recordings spanning all gaps (gallery 52), eyes closed, 5 years
Connectivity 88.5%, coherency 89.4%, Universal Brain base 89.0%, LaBraM 83.8%, tiny 83.6%, small 82.9%, CBraMod 76.6%, REVE 55.8%.

## 4. Random-weights controls (no training, eyes closed, minutes / 5 years)
Universal Brain base 24% / 12%; LaBraM 56% / 15%; CBraMod 73% / 15%; REVE 5% / 2%.
Pretraining adds identity information in every model, but CBraMod and LaBraM architectures already carry a lot within a recording.

## What this shows
- Within one recording every pretrained model identifies people at 96-100%. That is the number the 2026 audits report.
- Five years later, the same within-recording detector drops to 22-71% depending on the model, against 76-81% for classical
  connectivity. What a within-recording probe finds in these models is, to a larger degree than for connectivity,
  specific to the recording.
- REVE is the extreme case: perfect within a recording, 22% after five years.
- The models still hold durable identity: untrained matching at five years is 46-68% for five of six models, far above
  chance, and the largest Meta model is the best untrained five-year fingerprint of anything tested.
- Larger was more durable within the Meta family (base ahead of tiny and small), though small was not ahead of tiny.

## Limits
- One dataset, one lab, 208 healthy adults, resting state only.
- One recipe for the trained detector (100 principal components, then within-person whitening). Other probes may behave differently.
- Preprocessing for LaBraM, CBraMod and REVE follows their papers approximately, not exactly, and uses third-party ports.
  REVE's collapse in particular should be checked against its authors' own pipeline before being stated strongly.
- No correction for multiple comparisons across models, eye states and matching rules.
- Section 1 and section 2 use different gallery sizes, so percentages are not comparable between them.
- The two-hour gap includes two hours of tasks; whether the cap stays on is still unconfirmed.
- Hardware drift between 2017 and 2022 is undocumented and would count as "time" here.

---

# Replication on a second dataset (2026-12-10)

**Answer: partly replicated.** With eyes closed, all six models again fall below connectivity when the identity detector
is trained inside one recording and tested a month later; four of six gaps are statistically reliable (Meta's three sizes
and REVE), LaBraM and CBraMod are not. With eyes open the effect is weaker: reliable for REVE and Meta tiny only.

## Setup
- OpenNeuro ds004148 (Southwest University, China): 60 young adults, three sessions, 61 channels, 500 Hz, different lab,
  country and age group from Dortmund. Session 2 is the same day as session 1 (about 90 minutes later, per my earlier
  notes on the dataset); session 3 is about a month later. Five minutes eyes closed and eyes open per session.
- Same models, inputs, read-outs, matching rules and statistics as the Dortmund run. First 160 s of each recording,
  split into two 80 s halves. Trained detector: gallery of 15 people per fold, 5 repeats.
- Pipeline: `make_ds2.py` generates `ds2.py` from `ladder2.py`. Results: `results/ds2.json`. Logs: `logs/ds2_*.log`.
- One preparation issue: channel order differed between recordings for 25 people; all recordings were forced to one fixed order.

## 1. Detector trained inside ONE recording (gallery 15), eyes closed

| Fingerprint | Minutes | ~90 minutes | 1 month | 1 month, minus connectivity (95% CI) |
|---|---|---|---|---|
| Coherency | 97.7% | 94.3% | 68.1% | |
| Connectivity | 99.7% | 93.8% | 55.4% | |
| LaBraM | 99.8% | 91.0% | 54.1% | -1.3 (-9.5 to +6.8), p = 0.77 |
| CBraMod | 98.6% | 88.1% | 49.5% | -5.8 (-14.5 to +2.8), p = 0.18 |
| Universal Brain base | 100.0% | 94.9% | 41.8% | -13.5 (-22.8 to -4.3), p = 0.004 |
| Universal Brain tiny | 100.0% | 93.9% | 39.0% | -16.4 (-24.2 to -8.7), p < 0.001 |
| Universal Brain small | 100.0% | 94.3% | 38.8% | -16.5 (-25.7 to -7.9), p < 0.001 |
| REVE | 100.0% | 92.3% | 26.5% | -28.8 (-35.9 to -22.3), p < 0.001 |

All six trail coherency at one month (p <= 0.005 each).
Eyes open, 1 month minus connectivity: REVE -14.1 (p < 0.001), tiny -8.0 (p = 0.04), small -7.5 (p = 0.06),
CBraMod -6.7 (p = 0.06), base -3.0 (p = 0.49), LaBraM -0.2 (p = 0.96).

## 2. No training (gallery 60), eyes closed

| Fingerprint | Minutes | ~90 minutes | 1 month |
|---|---|---|---|
| Coherency | 95.6% | 88.5% | 62.4% |
| Universal Brain base | 100.0% | 97.5% | 55.1% |
| Connectivity | 97.2% | 88.5% | 50.1% |
| LaBraM | 100.0% | 94.2% | 48.1% |
| Universal Brain tiny | 100.0% | 97.3% | 47.3% |
| Universal Brain small | 100.0% | 97.9% | 46.3% |
| CBraMod | 97.2% | 85.2% | 31.1% |
| REVE | 100.0% | 96.7% | 27.1% |

## What matches Dortmund
- Same ordering of models under the within-recording detector: LaBraM closest to connectivity, then CBraMod, then
  Meta's models, then REVE far behind.
- REVE: perfect within a recording, about a quarter correct across visits, in both datasets.
- Untrained, Meta base is again the best model and level with or ahead of connectivity; CBraMod and REVE are behind.
- Random-weights controls are far below pretrained models everywhere.

## What is new or different
- **The drop comes between visits, not with elapsed time.** About 90 minutes later on the same day, every model
  holds 88-95% with the within-recording detector and is level with connectivity. A month later everything
  falls to 26-68%, about as low as Dortmund's five-year figures. One month here costs as much as five years there.
  This points to something that changes between separate visits (most plausibly the cap being put on again) rather
  than to slow biological change. Neither dataset documents cap handling, so this is an inference.
- LaBraM and CBraMod are not reliably below connectivity here. With 15 people per test gallery the confidence
  intervals are wide (about +-8 points), so this dataset cannot distinguish "no gap" from a gap of Dortmund's size (-4.5, -8.1).
- Eyes open is weaker throughout.

## Limits specific to this replication
- 60 people; trained-detector gallery of 15. Low power.
- The "90 minutes" figure comes from my earlier dataset notes, not re-checked against the dataset paper today.
- Same caveats as before on preprocessing of the non-Meta models and on uncorrected multiple comparisons.

---

# Does a shifted cap explain the between-visit drop? (2026-12-10)

**Answer: no.** A simulated cap shift of up to 20 mm, sensor-gain changes, and added noise do not reproduce the
between-visit drop, in size or in pattern.

## Setup
- One eyes-closed recording per person (session 1), split in two halves. Half 0 untouched; half 1 altered in microvolts
  before any model-specific preparation, then matched back to half 0.
- Alterations: cap rotated 3 / 6 / 12 degrees about a random axis (about 5 / 10 / 20 mm on a 96 mm head; scalp field
  resampled by spherical splines); each sensor's gain multiplied by a random factor (spread 10% or 30%); white noise added
  at 0.3x or 1.0x each sensor's own standard deviation. "rot0" is the resampling alone, as a control.
- Detector trained on clean halves of other people (gallery 52 Dortmund, 15 Southwest University).
- Pipeline: `capshift.py`. Results: `results/capshift.json`. Logs: `logs/capshift_*.log`.

## Detector trained inside one recording, Dortmund (208 adults)

| Fingerprint | Unaltered | Shift 10 mm | Shift 20 mm | Gain 30% | Noise 0.3x | Noise 1.0x | Real: 5 years |
|---|---|---|---|---|---|---|---|
| Connectivity | 100.0% | 99.6% | 98.7% | 100.0% | 96.6% | 90.3% | 75.7% |
| Coherency | 99.8% | 98.8% | 96.0% | 99.8% | 93.3% | 77.3% | 80.6% |
| LaBraM | 99.9% | 99.0% | 98.3% | 99.5% | 74.3% | 48.0% | 71.1% |
| CBraMod | 99.7% | 98.6% | 97.6% | 99.2% | 93.2% | 76.8% | 67.6% |
| Universal Brain base | 100.0% | 99.5% | 99.0% | 100.0% | 91.7% | 79.5% | 64.5% |
| Universal Brain tiny | 100.0% | 99.6% | 98.2% | 100.0% | 92.7% | 78.8% | 58.3% |
| Universal Brain small | 100.0% | 99.5% | 97.9% | 100.0% | 91.4% | 66.6% | 54.5% |
| REVE | 100.0% | 96.4% | 94.7% | 100.0% | 95.5% | 87.4% | 22.3% |

Southwest University (60 adults) gives the same picture: shifts cost 0-6 points, gain 0-3 points; only noise hurts.

## Reading
- **Cap position:** a 20 mm shift costs every fingerprint at most 5 points. The real drop is 20-78 points.
- **Sensor gain:** essentially no effect on anything.
- **Noise:** hurts, but in the wrong pattern. LaBraM is the most noise-sensitive and REVE the least, whereas in the real
  data REVE collapses most and LaBraM least. Noise as large as the signal itself still leaves REVE at 87%.
- So the between-visit drop is not explained by where the cap sits, how well sensors make contact, or simple added noise.
  What remains: genuine day-to-day change in a person's brain activity, or recording differences not simulated here.

## Limits
- A simulation can rule an explanation implausible; it cannot identify the true cause.
- The cap shift is rigid and smooth. Real re-capping also changes individual sensor spacing, gel bridges between
  neighbouring sensors, and frequency-dependent contact quality; none of that is modelled.
- The resampling control alone costs REVE 2.5 points, so its shift numbers slightly overstate the effect of position.
- Noise is white and independent per sensor; real artefacts (muscle, eye, line noise) are structured.

---

# Matched comparison after external review (2026-12-10)

An independent review (Codex) found real flaws in the earlier trained-detector analyses: feature scaling used
test people and later visits; the "all gaps" detector had 3-4x more examples per person (and more dimensions on the
second dataset); REVE's two halves shared normalisation statistics; the gain simulation cancels by construction;
and the channel "reordering" in the second dataset was only capitalisation (Cpz / CPz). All confirmed against the code.
The earlier trained-detector tables should be read with those flaws in mind; this section replaces them.

**Answer: the main pattern survives the fixes and is sharper.** Within one recording everything scores 98-100%, and
that tells you nothing about later visits. Fitting the detector inside one recording makes Meta's models and REVE
*worse* across visits than using no detector at all, while it helps the classical measures in Dortmund.
Fitting it on two separate visits instead brings Meta's largest model level with connectivity.

## Setup
- Same frozen features, same held-out people, same galleries (52 Dortmund, 15 Southwest University), 4 folds x 5 repeats.
- Only the two recordings per training person change: none ("plain"), two halves of one recording ("within"),
  two recordings the same day, or two separate visits. Two examples per person and the same number of dimensions
  (100 / 43) in every case. Scaling from training people's two training recordings only. No centring on the test group.
- REVE re-extracted with each half normalised on its own ("REVE, fixed").
- Pipeline: `matched.py`. Results: `results/matched_dortmund.json`, `results/matched_swu.json`.

## Identification across visits, eyes closed, by what the detector was fitted on

Dortmund (about five years; chance 1.9%):

| Fingerprint | Same recording, "within" detector | Plain | Within | Same day | Separate visits |
|---|---|---|---|---|---|
| Connectivity | 99.7% | 65.3% | 74.5% | 78.1% | 84.9% |
| Coherency | 99.0% | 71.7% | 78.2% | 81.7% | 84.0% |
| Universal Brain base | 100.0% | 76.1% | 61.8% | 80.5% | 84.6% |
| Universal Brain tiny | 100.0% | 69.5% | 54.6% | 72.0% | 78.7% |
| Universal Brain small | 100.0% | 68.7% | 50.6% | 71.0% | 78.0% |
| LaBraM | 99.6% | 67.8% | 68.4% | 74.7% | 76.7% |
| CBraMod | 98.7% | 58.9% | 66.5% | 68.1% | 70.2% |
| REVE, fixed | 99.5% | 44.2% | 34.3% | 35.2% | 48.7% |
| REVE, as before | 100.0% | 38.9% | 19.5% | 36.6% | 48.2% |

Southwest University (about one month; chance 6.7%):

| Fingerprint | Same recording, "within" detector | Plain | Within | Same day | Separate visits |
|---|---|---|---|---|---|
| Connectivity | 99.7% | 63.8% | 54.6% | 57.9% | 65.7% |
| Coherency | 97.1% | 76.0% | 64.5% | 67.4% | 72.6% |
| Universal Brain base | 100.0% | 70.7% | 40.8% | 59.5% | 65.7% |
| Universal Brain tiny | 100.0% | 62.2% | 38.3% | 52.4% | 58.1% |
| Universal Brain small | 100.0% | 63.9% | 38.2% | 51.0% | 56.1% |
| LaBraM | 99.8% | 64.8% | 53.3% | 57.3% | 60.5% |
| CBraMod | 97.8% | 47.3% | 48.0% | 48.8% | 51.2% |
| REVE, fixed | 99.6% | 46.1% | 24.7% | 28.8% | 35.2% |

## What the matched comparison shows
1. **Same-recording scores do not rank methods for later visits.** Nine fingerprints sit between 98.7% and 100% within
   a recording and between 34% and 78% (Dortmund) five years later under the same detector.
2. **The ranking depends on the detector.** Universal Brain base against connectivity, Dortmund: +10.7 points plain
   (p < 0.001), -12.7 within (p < 0.001), -0.2 separate visits (p = 0.84). Same features throughout.
3. **A detector fitted inside one recording damages the Meta models and REVE.** Base drops from 76% plain to 62%
   (Dortmund) and from 71% to 41% (Southwest). Connectivity and coherency gain in Dortmund (65% to 75%); in the smaller
   Southwest set they lose too, but much less (64% to 55%).
4. **Seeing visit-to-visit variation is what helps, with examples and dimensions held equal.** Separate-visit minus
   within, Dortmund: Meta models +23 to +27 points, connectivity +10, LaBraM +8, CBraMod +4 (all p < 0.001).
   Meta's gain exceeds connectivity's by 12-17 points (p < 0.001); replicated for base in Southwest (+13.8, p = 0.002).
   Most of Meta's gain already arrives from two recordings on the same day.
5. **REVE's "100% to 22%" was partly an artefact.** With independent normalisation its within-detector five-year score
   is 34%, not 20%. It is still far behind everything else under every detector, so its weakness across visits is real.
6. **Averaging over electrodes helps under the within detector** (Dortmund, per-electrode minus averaged: Meta -8 to
   -14 points, REVE -13, all p < 0.001) and hurts with no detector. Confirms the reviewer's point; my earlier statement
   that averaging "throws identity away" holds only without a detector.
7. **How far fingerprints move.** Dortmund, plain similarity: a person's own fingerprint across visits versus the
   closest other person: connectivity 0.51 vs 0.47, Universal Brain base 0.49 vs 0.40, REVE 0.26 vs 0.29. Within a
   recording: 0.85 vs 0.47, 0.92 vs 0.41, 0.75 vs 0.30. For REVE the person's own later fingerprint is, on average,
   no closer than the nearest stranger's.

## Corrections to earlier sections
- "One month costs as much as five years" is not supported: site, population and gallery size differ between datasets.
- Dortmund return intervals are 4-8 calendar years (166 of 208 at five), per the reviewer's check of public metadata; not re-verified by me.
- Only one Dortmund recording has fewer than ten eyes-closed windows; short halves are rare.
- The gain-jitter result in the cap simulation is uninformative. The rotation and noise results stand.

## Limits
- Still one detector family (principal components plus within-person whitening). A different detector could behave differently.
- Southwest: 15-person galleries, 43 dimensions; wide uncertainty.
- No multiple-comparison correction applied here. The reviewer's Holm correction on the earlier tables kept all six
  Dortmund eyes-closed gaps and four of six Southwest ones.
- Non-Meta models use third-party ports and approximate preprocessing.

---

# Version 2: everything rebuilt with the fixes, then the three-wave plan (9 Dec 2026)

Everything below was recomputed from the raw public recordings on the `nishxnt-97` Modal account. Code: `v2.py`, `wave3.py`,
`summarize_v2.py`, `stats_extra.py`. Full tables: `results/v2_summary.txt`, `results/v2_driftfix_summary.txt`.
Logs: `logs/v2_*.log`, `logs/w3_*.log`.

**What changed compared with every earlier section**

- Classical baselines are computed on the real signal in microvolts (before, they were computed on data already rescaled and clipped
  for Meta's model), in two versions: the original reference electrode and the average of all electrodes ("average reference").
- Meta's model and REVE get each half of a recording prepared separately, so the two halves never share statistics.
- Electrode order is forced to be identical for everyone. One Dortmund person (sub-075) had two electrodes swapped in the visit-1
  files; the old pipeline did not notice.
- All scaling uses training people only. All matchers use the same number of examples and the same number of components.
- Numbers below are "pick the right person out of 52" (Dortmund, 208 people, visits about five years apart) or "out of 15"
  (second dataset, 60 people, visits one month apart). Chance is 2% and 7%.

## 1. The audit claim survives the clean rebuild

Recognising a person in the other half of the same recording: 80–100% for every pretrained model and every classical method.
The literature's own protocol (train a linear classifier on one half, test on the other half): 93–100% for almost everything.
*(Corrected 10 Dec, version 3: over the 24 non-random fingerprints (both datasets, both eye conditions) the real ranges are 73.1–100% plain and 57.7–100% for the
classifier; the low end is CBraMod averaged. For the per-electrode read-outs the statement holds. The rank-agreement table below was
computed with a home-made rank formula that mishandles ties; the corrected values are in the version 3 section.)*
The same classifier tested on the later visit: 22–75%.

Does the same-recording score at least rank the methods correctly? Rank agreement (1 = same order, 0 = unrelated):

| | plain matching | after fitting a matcher on same-day data |
|---|---|---|
| Dortmund, eyes closed | +0.58 | +0.09 |
| Dortmund, eyes open | +0.71 | +0.04 |
| Second dataset, eyes closed | +0.41 | −0.48 |
| Second dataset, eyes open | +0.54 | −0.40 |

So the same-recording score is a moderate guide when nothing is fitted and useless (or backwards) once a matcher is fitted.
This is a softer and more accurate statement than "does not predict".

## 2. Main table (Dortmund, eyes closed, across visits)

| fingerprint | same recording | plain | matcher fitted within one recording | fitted on same-day pairs | fitted across visits | **20 directions removed (section 3)** |
|---|---|---|---|---|---|---|
| Phase coupling, average reference | 97.6 | 77.6 | 80.1 | 83.2 | 84.2 | **88.4** |
| Connectivity, average reference | 99.2 | 74.7 | 70.8 | 76.0 | 83.7 | 85.0 |
| Connectivity, original reference | 98.7 | 66.5 | 73.7 | 78.4 | 85.0 | 85.7 |
| Band power, average reference | 92.2 | 60.5 | 80.0 | 82.2 | 80.7 | 81.2 |
| Meta model (base), per electrode | 99.8 | 75.1 | 69.8 | 79.9 | 84.3 | **87.5** |
| Meta model (base), averaged | 98.4 | 66.5 | 79.3 | 84.5 | 85.0 | 82.4 |
| Meta model (tiny), per electrode | 99.8 | 68.2 | 62.5 | 71.3 | 77.8 | 81.4 |
| LaBraM, per electrode | 99.2 | 67.9 | 68.0 | 74.8 | 76.8 | 80.8 |
| CBraMod, per electrode | 97.5 | 59.2 | 66.5 | 68.5 | 70.3 | 73.6 |
| REVE, per electrode (final layer) | 98.9 | 49.6 | 32.5 | 37.0 | 51.8 | 58.0 |
| Meta model with random weights, per electrode | 60.6 | 27.6 | 41.7 | 40.2 | 40.2 | 41.6 |

Things this settles:

- **Fitting the matcher inside one recording** lowers the per-electrode read-out (−5.3 points, interval −7.9 to −3.0) and raises the
  averaged read-out (+12.8, interval +10.6 to +15.0). On the second dataset: −22.5 and −1.3. Same sign as before.
- **Number of components:** more is always better up to the maximum of 100; there is no sweet spot to tune (tried 15, 25, 43, 60, 100).
- **Automatic shrinkage** (instead of the fixed 0.1) changes little on Dortmund (−3.5 to +3.1 points).
  *(Corrected 10 Dec: the earlier "within 2 points everywhere" was wrong. On the second dataset automatic shrinkage is +4.0 to +6.5
  points better for several per-electrode read-outs, because 43 components is too few there; see version 3, where the matcher is
  redone without the component bottleneck.)*
- **Dimension reduction alone** (no whitening) is no better than plain matching, so the whitening step is what does the work.
- **Centring each recording block** does nothing (+0.2 averaged, +2.2 per electrode). The change between recordings is not a common offset.
- **Average reference** raises plain connectivity by +8.1 points (interval +5.3 to +11.0) on Dortmund eyes closed and +3.7 eyes open.
  Not significant on the second dataset.
- **Dropping the 29 Dortmund people with any very loud recording** (over 100 microvolts) moves most rows by 1–3 points.
  *(Corrected 10 Dec: the earlier "nothing by more than 1–3 points" was wrong. 18% of the 160 rows move by more than 3 points; the
  largest is eyes-open band power with the within-recording matcher, +8.4. Version 3 repeats this at a matched gallery size.)*
  (The reviewer said "about 6"; with a 100-microvolt threshold on any of the eight recordings it is 29.)
- **Different state on top of a different visit** (before-tasks at visit 1 against after-tasks at visit 2) costs more:
  Meta averaged 66.5 → 43.0, phase coupling 77.6 → 69.3 in plain matching.

## 3. The simple fix: remove about 20 directions

Take the training people, subtract each one's first same-day recording from the second, find the 20 directions along which
those differences are largest, and delete those directions from every fingerprint. Then match plainly.
No second visit is needed to build it.

| | plain | 20 directions removed | same-day matcher | across-visit matcher |
|---|---|---|---|---|
| Dortmund EC, Meta per electrode | 75.1 | **87.5** | 79.9 | 84.3 |
| Dortmund EO, Meta per electrode | 68.2 | **83.4** | 72.6 | 78.8 |
| Second dataset EC, Meta per electrode | 71.1 | **77.5** | 59.1 | 65.2 |
| Second dataset EO, Meta per electrode | 66.3 | **73.4** | 50.3 | 60.3 |
| Dortmund EC, phase coupling (average reference) | 77.6 | **88.4** | 83.2 | 84.2 |

For Meta's per-electrode read-out the fix beats plain by +12.4 / +15.2 / +6.5 / +7.1 points, beats the same-day matcher by
+7.5 / +10.8 / +18.4 / +23.0, and even beats the matcher that was allowed to see both visits by +3.2 / +4.7 / +12.4 / +13.1
(all significant after correction). It helps classical methods just as much. Applying the fitted matcher after the fix makes things worse.

**Controls, and what they say about the cause** (Dortmund EC, Meta per electrode, plain 75.1):

| which 20 directions are removed | accuracy |
|---|---|
| random directions (50) | 75.2 |
| largest differences between people | 81.9 |
| differences between two halves of one recording | 83.0 |
| differences between two same-day recordings | 87.5 |
| differences between the two visits (needs visit 2) | 87.4 |

- Random directions do nothing, so this is not a side effect of projecting.
- Same-day directions work exactly as well as directions learned from the actual five-year gap (+0.1, interval −0.9 to +1.1).
  **What changes over five years lies along the same directions as what changes in two hours.** That is the cleanest mechanism result here.
  (On the second dataset the between-visit directions are 2–5 points better.)
- But a large part of the gain is not specific to drift: directions taken from inside one recording recover about two-thirds to four-fifths of it, and for
  per-electrode and classical fingerprints even "the largest directions of anything" recover half or more. The honest reading is
  "a handful of dominant directions carry recording state rather than identity", with same-day drift being the best way to find them.
  For the averaged read-out the drift-specific choice matters much more (82.4 against 70.3 for the generic choice).
- Going beyond 20 (50, 100, 150) changes Meta's results by under 1 point; for band power it gets worse.

## 4. Is Meta's model better than classical methods? (the "positive payoff")

With clean baselines the earlier claim shrinks.

- **Eyes closed:** a tie. Meta per electrode against the best classical, both with the fix: −0.9 (interval −3.2 to +1.4) on Dortmund,
  −2.7 (−9.2 to +3.8) on the second dataset.
- **Eyes open:** Meta per electrode with the fix is ahead of the best classical with the fix by +5.1 (interval +2.2 to +8.0, significant)
  on Dortmund and +6.8 (+1.0 to +12.6, not significant after correction) on the second dataset.
- The earlier headline ("Meta averaged + same-day matcher beats classical by 7 to 17 points with eyes open") was against
  connectivity and phase coupling only. Band power on the average reference, which the old pipeline could not compute properly,
  is a strong eyes-open baseline: against it the gap is +3.8 (interval +0.5 to +7.1, not significant after correction) on
  Dortmund and −0.7 on the second dataset.

Fair summary: Meta's model matches the best classical method with eyes closed and is modestly ahead with eyes open; pretraining
matters enormously against the same network with random weights (+40 points).

## 5. What the models encode besides the person

A simple classifier, tested on people it never saw (chance 0.50):

| | first vs second same-day recording | visit 1 vs visit 2 |
|---|---|---|
| Classical methods (Dortmund) | 0.63–0.76 | 0.67–0.80 |
| Pretrained models (Dortmund) | 0.79–0.87 | 0.59–0.79 |
| Classical methods (second dataset) | 0.53–0.59 | 0.51–0.60 |
| Pretrained models (second dataset) | 0.59–0.75 | 0.57–0.65 |

The pretrained models carry "which recording of the day is this" more strongly than classical features do. That supports the
"models are sensitive to recording context" idea, but it is a difference of degree.

**Three cognitive tasks (second dataset: memory, music, mental arithmetic).** Matching a person's resting recording to their task recording:

| Meta per electrode, plain | accuracy |
|---|---|
| rest vs task, same session | 98 |
| rest vs rest, a month later | 71 |
| rest vs task, a month later | 68 |
| same task, a month later | 71 |

Changing what the person is doing costs 2 points; changing the day costs about 29. The same holds for every method.
Five-way decoding of the condition (chance 20%) is about 50% in the training session, 42% later the same day and 46% a month
later, for every method, and neither fix improves it.

## 6. Does the fix help anything other than recognising people? No.

Classifiers trained on visit 1 of some people and tested on other people:

| Dortmund | sex (1.0 = perfect) same visit / five years later | age correlation same visit / later | eyes open vs closed same / later |
|---|---|---|---|
| Phase coupling | 0.80 / 0.75 | 0.54 / 0.53 | 0.87 / 0.85 |
| Connectivity | 0.85 / 0.82 | 0.52 / 0.57 | 0.90 / 0.89 |
| Meta base, per electrode | 0.88 / 0.89 | 0.62 / 0.66 | 0.92 / 0.93 |
| REVE, per electrode | 0.90 / 0.91 | 0.49 / 0.55 | 0.89 / 0.92 |

Group-level read-outs are as good five years later as on the day, so there is nothing for the fix to repair; with the fix the numbers
move by 0.00–0.03. Meta's base model is the best age predictor (error about 9 years) and among the best for sex.
Every method under-estimates age at the later visit by about 3 years; I would not interpret that without more work.
(The "centre each block" variant is meaningless for eyes open vs closed, because it centres each condition separately and so deletes the thing being decoded.)

## 7. REVE: its poor result is partly our doing

*(Corrected 10 Dec: what this section calls REVE's "final layer" in the layer-by-layer run (label L22) is the signal entering the
last block, one block earlier than the true output, and "block 11" is the output of block 10. Average referencing does help REVE's
averaged read-out on Dortmund, +5.6 and +4.8 points. Version 3 re-extracts the true final output, block 10 and block 11 under four filters.)*

- **Published filter.** With REVE's published band-pass (0.5–99.5 Hz instead of our 0.1–75 Hz), second dataset, plain matching across
  visits: 46.1 → 60.8 eyes closed (+14.6, interval +8.3 to +20.8) and 48.3 → 60.5 eyes open. Average reference adds nothing.
  Dortmund was run afterwards and shows the same thing: see section 7b.
- **Layers.** REVE's middle block (11 of 22) is much better across visits than its last: Dortmund 61.1 vs 51.7 plain and 70.8 vs 53.6
  with the across-visit matcher; second dataset 55.8 vs 47.1 and 50.5 vs 36.3.
- Even with both corrections REVE would still sit below Meta's model, but "REVE collapses" is not a safe sentence for the paper.

### 7b. REVE's published filter on Dortmund (run 10 Dec 2026)

All 208 people were prepared again with REVE's published band-pass (0.5–99.5 Hz); everything else is identical
(same windows, same people, same folds). Table: `results/v2_reve_filter_summary.txt`. Across visits, REVE's final layer, per electrode:

| | plain | matcher fitted within one recording | same-day matcher | across-visit matcher | 20 directions removed |
|---|---|---|---|---|---|
| Eyes closed, our filter | 49.6 | 32.5 | 37.0 | 51.8 | 58.0 |
| Eyes closed, published filter | **59.4** | 32.3 | 45.0 | 60.9 | **67.0** |
| Eyes open, our filter | 51.0 | 33.9 | 36.9 | 50.9 | 57.1 |
| Eyes open, published filter | **58.2** | 36.7 | 42.2 | 57.3 | **64.0** |

- The gain is +9.8 points eyes closed (interval +7.8 to +11.8) and +7.1 eyes open (+5.2 to +9.3) in plain matching, and +5 to +9
  with a same-day matcher, an across-visit matcher or the 20-direction fix. All significant after correction. The averaged read-out gains +8 to +9.
  So the result from the second dataset (+12 to +15) replicates, a little smaller.
- Average reference on top changes nothing (−0.1 and −0.7).
- A matcher fitted inside one recording still wrecks REVE (32–37%), with either filter. That oddity is REVE's own.
- **Where REVE now stands (plain matching, per electrode):** level with CBraMod eyes closed (+0.2) and 13 points above it eyes open;
  8.5 points below LaBraM eyes closed and level with it eyes open (+1.1); still 16 and 10 points below Meta's base model, and about
  20 below once both get the 20-direction fix (67.0 vs 87.5, 64.0 vs 83.4).
- Not yet combined with the middle-layer read-out, which was worth about 9 more points under our filter. The two gains may or may not add up.
- **For the paper:** every REVE number in sections 1–6 and 8–9 used our filter and understates REVE by roughly 7–10 points. REVE should be
  reported with its published filter. LaBraM's published band (0.1–75 Hz) matches ours and Meta's model uses its own preparation; CBraMod's
  published high-pass is 0.3 Hz against our 0.1 Hz, a much smaller mismatch that has not been tested.

## 8. Layer by layer (all models)

- Meta base: same-recording recognition is already at 95% by block 6 of 12, while across-visit recognition keeps climbing until block 9–10
  (22 → 67 plain, averaged read-out) and then stays flat. The last layer is as good as any. There is no single layer where a "context" signal switches on.
- LaBraM: flat from block 4. CBraMod: blocks 6–9 are about 6 points better than the last with a matcher. REVE: see above.
- So "use a middle layer" is a real improvement for REVE and a small one for CBraMod, not for Meta's model.

## 9. Realistic recording problems (replaces the cap-rotation simulation)

One recording, second half altered, matched to the clean first half (Dortmund; clean = 99–100% for per-electrode read-outs):

| alteration | connectivity, original reference | connectivity, average reference | Meta per electrode | Meta averaged | LaBraM per electrode | LaBraM averaged |
|---|---|---|---|---|---|---|
| shared signal on all electrodes, small | 60.9 | 99.5 | 99.0 | 90.9 | 49.5 | 22.8 |
| shared signal, large | 36.0 | 99.5 | 87.7 | 37.9 | 36.5 | 11.8 |
| 3 electrode pairs bridged | 99.0 | 99.5 | 99.6 | 99.3 | 99.2 | 96.8 |
| 3 dead/noisy electrodes | 99.2 | 91.1 | 99.7 | 99.2 | 85.2 | 31.3 |
| spectrum tilted | 99.1–99.4 | 99.4–99.6 | 99.4 | 56–67 | 79–83 | 31–37 |

- A shared signal (what a noisy reference electrode produces) is devastating for anything on the original reference and for LaBraM,
  and harmless after average referencing. Together with the +8 points that average referencing buys in the real data, part of the
  between-visit loss of the original-reference baselines is a reference effect.
- Meta's per-electrode read-out is the most robust of the columns shown. Averaged read-outs are fragile to a spectral tilt.
  *(Corrected 10 Dec: this table left out REVE, which is more robust than Meta's model to the shared-signal alteration: large shared
  signal, REVE 97.4 per electrode / 97.4 averaged against Meta 87.7 / 61.9; all alterations combined, REVE 99.3 / 99.8 against
  Meta 98.0 / 92.9. "Most robust thing tested" was wrong.)*
- Bridged electrodes change nothing. No single alteration reproduces the real between-visit pattern.

## 10. Things from the plan that were not done, and corrections

- **Extra model (EEGPT or BIOT): not done.** EEGPT needs a separate 256 Hz copy of the data and its own electrode set; BIOT only has
  16/18-electrode checkpoints. The plan said to pick 1–3 of the four wave-3 items; I did the other three.
- REVE published filter on Dortmund: done afterwards (section 7b). Still open: REVE's middle layer combined with its published filter, and CBraMod with its published 0.3 Hz high-pass.
- "Regularised LDA" was not run as a separate method; the whitening matcher plus the closed-set ridge classifier cover the same ground.
- The set of paired tests was chosen by me after seeing the tables, not registered in advance. P-values are Holm-corrected within each
  dataset and eye condition (13 tests each).
- The reviewer's citation "Subject Identity as a Shortcut (Lin et al., ICLR 2027)" could not be found under that title. The closest
  real papers a search returns are "The Identity Trap in EEG Foundation Models: A Diagnostic Audit" (arXiv 2606.06647) and
  "DEFT: Disentanglement-Enhanced Fine-Tuning for EEG Foundation Models" (arXiv 2610.14497). I have only seen their search summaries.
  Both must be read before claiming novelty, the first one especially.
- The second dataset's "about 90 minutes between sessions 1 and 2" is still from my notes and not re-checked against the dataset paper.

## 11. Cost (estimate, not checked against the Modal dashboard)

About $10 on `nishxnt-97`: rebuilding the data about $1.5, features $1.7, layer extraction $1.1, perturbation test $1.4,
analyses $1.9, and about $2.5 wasted on a first analysis run that was far too slow (a slow inner loop plus a 98 GB memory
reservation); I stopped it, rewrote the loop (identical numbers, about nine times faster) and reran it.
The REVE filter run on Dortmund (section 7b) added about $1, so roughly $11 in total. Nothing is running now.

---

# Version 3: the second reviewer's four-wave plan (10 Dec 2026)

Plan: `../independent_review_2/HANDOFF_IMAGING_NEUROSCIENCE.md`. Code: `summarize_v3_local.py`, `v3_cached.py`,
`v3_prep_ablations.py`, `v3_ds3.py`, `v3_ds3_confirm.py`, `summarize_v3_wave1.py`, `summarize_v3_wave2.py`.
Full tables: `results/v3_local_audit_fixed.txt`, `results/v3_wave1_summary.txt`, `results/v3_wave2_summary.txt`,
`results/v3_ds007176_confirmatory.txt`. Logs: `logs/v3_*.log`. No version 2 result file was changed.

"Matching" below always means: pick the right person out of 52 (Dortmund, five years apart) or out of 15 (second dataset, one month
apart), on people the method never saw, 4 folds × 5 repeats. "EER" (equal error rate) is the yes/no version of the test: the error
rate when false accepts and false rejects are equally frequent. Lower is better.

## 0. Housekeeping before any new data was touched

- **Predictions written down first.** `PRE_REGISTRATION.md` lists eight predictions for a third dataset, the exact tests and the
  rules for calling each one confirmed or not. It was frozen (timestamp and fingerprint of the file in `logs/v3_prereg_hash.txt`)
  before a single recording of that dataset was opened. The file is unchanged since.
- **Credit.** The "remove 20 directions" fix is not a new method. Removing the directions in which the same person changes between
  sessions is *nuisance attribute projection* (Solomonoff, Campbell and colleagues, speaker recognition, 2004–2005). Removing the
  top-variance directions is *All-but-the-Top* (Mu and Viswanath, 2018). The whitening matcher is *within-class covariance
  normalisation* (Hatch and colleagues, 2006). The paper must name them. What is ours is the diagnosis they are used for.
- **Four wrong statements in version 2** are corrected in place above (marked "Corrected 10 Dec").
- **Statistics redone** with a standard rank correlation that handles ties, a valid permutation p-value, and comparison baselines
  fixed in advance (phase coupling for eyes closed; phase coupling and band power for eyes open), corrected over all 66 tests together.

## 1. Does the same-recording score rank methods correctly? Corrected answer

Rank agreement between a method's same-recording score and its score on a later visit (+1 same order, 0 unrelated, −1 reversed).

| | per-electrode read-outs (9 methods): plain / with same-day matcher | averaged read-outs (9 methods), classifier trained in one recording: plain / with same-day matcher |
|---|---|---|
| Dortmund, eyes closed | +0.20 / −0.38 | +0.81 / +0.78 |
| Dortmund, eyes open | +0.60 / −0.27 | +0.63 / +0.47 |
| Second dataset, eyes closed | +0.15 / −0.53 | +0.84 / +0.48 |
| Second dataset, eyes open | +0.77 / +0.04 | +0.63 / +0.28 |

- For per-electrode read-outs every method scores 88–100% inside a recording, so the test has no room to tell them apart, and none
  of the eight agreements differs reliably from zero (nine methods is very few; p from .09 to .9).
- For averaged read-outs the same-recording classifier is a fair guide to the later-visit ranking (significant in three of four cases).
- So the honest sentence is: **the same-recording test is saturated for the strong read-outs, not "anti-correlated"**. The negative
  values in version 2 were not reliable.

## 2. A claim from version 2 is withdrawn: "a matcher fitted inside one recording hurts"

Version 2 squeezed every fingerprint down to 100 numbers (43 on the second dataset) before fitting the matcher. The reviewer suspected
that squeeze, not the matcher, did the damage. Refitting the same matcher in the full space, with no squeeze, confirms it.
Meta's model, per electrode, across visits:

| | plain | squeezed matcher, fitted inside one recording (version 2) | full-space matcher, inside one recording | full-space, same day | full-space, across visits | 20 same-day directions removed |
|---|---|---|---|---|---|---|
| Dortmund, eyes closed | 75.1 | 69.8 | 82.7 | 87.9 | 88.5 | 87.5 |
| Dortmund, eyes open | 68.2 | 65.8 | 80.3 | 83.9 | 85.8 | 83.4 |
| Second dataset, eyes closed | 71.1 | 48.6 | 76.4 | 77.5 | 80.5 | 77.5 |
| Second dataset, eyes open | 66.3 | 47.1 | 71.6 | 73.6 | 78.4 | 73.4 |

- Without the squeeze, a matcher fitted inside one recording **helps** by +5 to +12 points (all four p ≤ .0006). The sign flips.
- What survives: fitting on a same-day pair is better still on Dortmund (+5.1 and +3.6, p = .0001) and not reliably on the second
  dataset (+1.2, +2.0); fitting across visits adds +0.6 to +4.7 on top (reliable only for eyes open). The order
  *inside one recording < same day < across visits* holds everywhere, but the gaps are a few points, not a reversal.
- The full-space same-day matcher and "remove 20 same-day directions" are the same thing in practice (differences 0.0 to +0.5 points,
  none reliable). The fix is ordinary session compensation done properly, nothing more.
- The amount of shrinkage does not matter (82.5–82.7 for eight settings on Dortmund eyes closed); nothing here was tuned.
- The squeeze costs the classical methods too: phase coupling goes from 77.6 plain to 86.3 with the full-space within-recording matcher.

## 3. Yes/no verification numbers (what a biometrics reader expects)

Dortmund, eyes closed, five years apart. Top-5 = the right person is among the five best guesses. "Accepts at 1%" = share of genuine
pairs accepted when only 1% of impostors are.

| | same recording: top-1 / EER | later visit, plain: top-1 / top-5 / EER / accepts at 1% | later visit, 20 directions removed: top-1 / top-5 / EER / accepts at 1% |
|---|---|---|---|
| Meta base, per electrode | 99.8 / 0.3 | 75.1 / 91.8 / 12.2 / 52.3 | 87.5 / 97.3 / 5.8 / 80.0 |
| Phase coupling | 97.6 / 2.3 | 77.6 / 91.3 / 9.7 / 67.6 | 88.4 / 95.8 / 6.0 / 84.5 |
| Band power | 92.2 / 6.7 | 60.5 / 79.2 / 16.7 / 39.3 | 81.2 / 93.8 / 8.1 / 75.2 |
| LaBraM, per electrode | 99.2 / 1.0 | 67.9 / 87.9 / 12.0 / 52.2 | 80.8 / 95.8 / 6.9 / 71.9 |
| CBraMod, per electrode | 97.5 / 2.3 | 59.2 / 81.4 / 14.9 / 41.2 | 73.6 / 91.5 / 9.6 / 64.0 |
| REVE, per electrode, published filter | 99.6 / 0.6 | 59.4 / 84.3 / 16.6 / 35.1 | 67.0 / 88.3 / 11.7 / 59.3 |
| Meta base, random weights | 60.6 / 15.0 | 27.6 / 55.0 / 26.0 / 8.0 | 41.6 / 71.7 / 18.1 / 31.7 |

The error rate of Meta's model goes from 0.3% inside a recording to 12.2% five years later: a forty-fold rise that the usual test hides.

## 4. Combining Meta's model with phase coupling beats both (new positive result)

Add the two similarity scores, each standardised on training people. Later-visit matching, top-1 (EER):

| | Meta alone | phase coupling alone | both, 50/50 | gain over the better one |
|---|---|---|---|---|
| Dortmund, eyes closed, plain | 75.1 (12.2) | 77.6 (9.7) | **87.2 (6.6)** | +9.6, interval +7.6 to +11.6 |
| Dortmund, eyes closed, 20 directions removed | 87.5 (5.8) | 88.4 (6.0) | **93.7 (3.7)** | +5.3, interval +4.0 to +6.8 |
| Dortmund, eyes open, 20 directions removed | 83.4 (6.5) | 78.3 (8.9) | **89.7 (5.2)** | +6.2, interval +4.5 to +8.0 |
| Second dataset, eyes closed, 20 directions removed | 77.5 (12.0) | 80.2 (12.3) | **86.3 (9.1)** | +6.0, interval +2.8 to +9.5 |
| Second dataset, eyes open, 20 directions removed | 73.4 (12.2) | 60.0 (19.8) | **78.2 (11.6)** | +4.8, interval +0.9 to +8.9 |

- The gain is there in every row (p ≤ .001 except the last, p = .02; plain eyes-open on the second dataset is +3.9, not reliable).
- A weight learned on training people comes out at about one half and does no better than a fixed 50/50. Adding band power as a third
  score adds at most 1–2 points.
- Reading: the model and the classical measure carry **different** information about the person. This is the constructive answer to
  "is the foundation model better than classical methods": on its own, no (−0.8 points against phase coupling, eyes closed, both with
  the full-space matcher; +3.2 eyes open); together with them, clearly yes.

## 5. Where the between-visit change lives

For each fingerprint, the 20 directions were estimated four ways on training people and compared (overlap 1 = identical subspaces,
about 0 = unrelated). "Captured" = share of unseen people's five-year change that falls inside those 20 directions.

| Dortmund, eyes closed | overlap same-day vs across-visit | overlap same-day vs top-variance | captured by: same-day / inside-recording / across-visit / top-variance / random |
|---|---|---|---|
| Meta base, per electrode (44,544 numbers) | 0.39 | 0.47 | 22% / 16% / 23% / 23% / 0.0% |
| Meta base, averaged (768 numbers) | 0.73 | 0.73 | 74% / 63% / 75% / 75% / 2.6% |
| Phase coupling | 0.56 | 0.60 | 29% / 27% / 29% / 29% / 0.3% |
| LaBraM, averaged | 0.80 | 0.80 | 82% / 76% / 82% / 82% / 10% |
| REVE, per electrode | 0.26 | 0.36 | 12% / 7% / 16% / 14% / 0.1% |

- Twenty directions learned from **other people's same-day change** capture as much of a new person's **five-year** change as twenty
  directions learned from five-year change itself. Same-day drift and five-year drift point the same way.
- Those directions are also largely the directions of greatest overall variance. For averaged read-outs, three quarters of the
  between-visit change sits in 20 of 768 directions.
- REVE is the exception: its between-visit change is spread out (12–16% captured), which is why direction removal helps it least.

## 6. Men are recognised better than women: part gallery, part real

Dortmund test galleries hold about 32 women and 20 men, so a man has fewer same-sex look-alikes to be confused with.
Gap (men minus women, points) across visits with 20 directions removed:

| | original galleries | equal numbers of women and men | same-sex galleries of equal size |
|---|---|---|---|
| Meta base per electrode, eyes open | +9.4 (p = .004) | +7.4 (p = .02) | +4.5 (p = .09) |
| Meta base per electrode, eyes closed | +4.1 (n.s.) | +3.0 (n.s.) | +1.1 (n.s.) |
| Phase coupling, eyes open | +9.3 (p = .01) | +7.8 (p = .02) | +5.3 (p = .07) |
| Amplitude correlation, eyes open | +19.2 | +16.9 | +13.7 (p < .001) |
| REVE per electrode, eyes open | +26.5 | +23.3 | +20.1 (p < .001) |
| REVE per electrode, eyes closed | +20.1 | +16.5 | +13.3 (p = .001) |

About half of the gap for Meta's model and phase coupling is gallery composition and what is left is not reliable. For REVE and
amplitude correlation a large gap remains whatever the gallery: these two recognise women much worse. p-values here are uncorrected.

## 7. Loud recordings, checked at a matched gallery size

Removing the 29 people with a very loud recording, and comparing with everyone at the same gallery size (44): Meta per electrode
88.5 vs 88.5 (eyes closed, 20 directions removed) and 84.9 vs 85.5 (eyes open); phase coupling 89.0 vs 90.4; band power eyes open
74.1 vs 78.8, the only row that moves by more than about 2 points. The main results do not depend on the loud people.

## 8. The two people who match on the same day and never across visits

- **sub-005: a broken recording.** At visit 2 every one of the 64 electrodes is hundreds of times too loud before the tasks
  (median 861 microvolts eyes closed, 452 eyes open, against 11–22 at visit 1), and the normal 10 Hz rhythm is gone.
  The fingerprint of visit 2 is a fingerprint of the fault.
- **sub-516: not explained.** Both visits look like clean recordings (16–22 microvolts, rhythm at 10.1 and 10.5 Hz), same-day
  similarity is normal, but the visit-1 and visit-2 fingerprints are no more alike than two strangers' (own rank 87 to 197 of 208).
  A labelling mix-up in the public files is possible and cannot be checked from here. It should be reported to the dataset's authors.
- Two people out of 208 move no result by more than a point.

## 9. Decoding what the person is doing, with the classifier tuned (second dataset, five states, chance 20%)

Tuning the classifier's regularisation inside the training people changes nothing: Meta base per electrode 53.7% in the same session,
42.0% later the same day, 48.1% one month later (48.2% with the old fixed setting). Against band power one month later: +3.9 points
(interval +0.5 to +7.2, p = .03 uncorrected); against phase coupling +8.2. Removing same-day directions does not help (46.3–46.9).
So the models have a small edge over classical features for decoding state, and that edge does not shrink with time.

## 10. Wave 2: the input filter matters a lot for REVE and CBraMod (and the usual test, redone exactly as published)

Version 2 fed every model the same filtered signal (0.1–75 Hz). REVE was published with 0.5–99.5 Hz and CBraMod with 0.3–75 Hz.
Each model was re-run with the filters split apart, and with a middle layer as well as the true final output.
Later-visit matching, per electrode, plain / with 20 same-day directions removed:

| | Dortmund, eyes closed | Dortmund, eyes open | Second dataset, eyes closed | Second dataset, eyes open |
|---|---|---|---|---|
| REVE final, 0.1–75 Hz (what version 2 used) | 49.6 / 58.0 | 51.0 / 57.1 | 46.1 / 52.4 | 48.3 / 52.2 |
| REVE final, 0.5–75 Hz | 59.2 / 66.1 | 58.2 / 63.2 | 62.9 / 64.2 | 60.6 / 63.9 |
| REVE final, 0.5–99.5 Hz (published) | 59.4 / 67.0 | 58.2 / 64.0 | 60.7 / 62.6 | 60.5 / 63.4 |
| REVE block 11 of 22, 0.5–75 Hz | 68.7 / 79.8 | 64.9 / 75.9 | 68.8 / 73.2 | 63.3 / 69.3 |
| CBraMod final, 0.1–75 Hz (what version 2 used) | 59.2 / 73.6 | 45.4 / 65.2 | 47.3 / 61.1 | 36.4 / 47.8 |
| CBraMod final, 0.3–75 Hz (published) | 69.3 / 83.5 | 55.3 / 76.1 | 64.9 / 74.4 | 49.4 / 62.1 |
| for reference: Meta base, 0.1–75 Hz | 75.1 / 87.5 | 68.2 / 83.4 | 71.1 / 77.5 | 66.3 / 73.4 |

- **It is the low end of the filter, nothing else.** Cutting everything below 0.5 Hz gives REVE +9.6, +7.2, +16.8 and +12.3 points
  (all p = .0001). Raising the top end from 75 to 99.5 Hz does nothing (−2.2 to +0.2). An extra 100 Hz notch on the second dataset
  adds +0.6 to +2.4. Very slow drifts in the signal differ from visit to visit and these two models are sensitive to them.
- **CBraMod was under-served by us even more:** its published 0.3 Hz cut gives +10.0, +10.0, +17.6 and +13.0 points. With it and
  with direction removal, CBraMod reaches 83.5% on Dortmund eyes closed, between LaBraM (80.8) and Meta's model (87.5).
- **REVE's middle layer** beats its final output on Dortmund under every filter (+5.7 to +12.5, all p = .0001). On the second
  dataset the gain is smaller and mostly not reliable once the 0.5 Hz cut is used (+5.9, p = .03, eyes closed at 0.5–75 Hz;
  +3.2, +2.6 and +0.1 in the other three cases, not significant).
  CBraMod's block 9 is slightly worse than its final output in plain matching (−1.7 to −4.3).
- **Consequence for the paper:** the model ranking in version 2 partly reflected our filter. "REVE and CBraMod collapse across
  visits" is not a safe sentence. **Not yet tested:** whether Meta's model and LaBraM also gain from a higher cut. Until that is
  run, comparisons between models at 0.1 Hz are comparisons under a setting that hurts some models more than others.
- **Filter rule for the third dataset** (fixed in the pre-registration before looking): best plain later-visit score of REVE's final
  layer averaged over the two datasets, ties to 0.5–75 Hz. Scores 47.9 / 61.1 / 46.9 / 60.1 → **0.5–75 Hz**.
- Housekeeping: the REVE checkpoint ships no trained pooling head, so averaging is the only read-out available; "block 10" is the
  layer version 2 mislabelled as block 11; "block 11" is the pre-registered middle layer. Both are in the tables.

**The 2026 audits' own test, reproduced.** A classifier trained on single 8-second windows of one recording with every person in
the training set, eyes closed; share of single windows assigned to the right person:

| | same recording | same day, other recording | later visit |
|---|---|---|---|
| Dortmund (208 people): Meta base per electrode | 99.9 | 97.2 | 52.3 |
| Dortmund: REVE per electrode (published filter) | 100.0 | 97.1 | 32.5 |
| Dortmund: LaBraM per electrode | 99.7 | 91.6 | 47.6 |
| Dortmund: band power | 99.6 | 92.1 | 54.7 |
| Dortmund: phase coupling | 99.5 | 97.5 | 48.4 |
| Second dataset (60 people): Meta base per electrode | 100.0 | 98.3 | 55.1 |
| Second dataset: REVE per electrode | 100.0 | 98.3 | 37.4 |
| Second dataset: band power | 99.0 | 94.1 | 55.4 |

(Same-recording column: trained on the first half, tested on the second half. Other columns: trained on the whole first recording.)
In that protocol every method shown is at 99–100% inside a recording and at 32–55% on a later visit. Plain band power does as well
as any network.

## 11. Wave 3: eight predictions tested on a dataset nobody had looked at

**The dataset.** OpenNeuro ds007176: 45 adults recorded in a different lab with different equipment (58 electrodes, 60 Hz mains),
up to five visits about seven months apart, one eyes-closed and one eyes-open recording of about five minutes per visit.
39 people have two or more visits, 24 have the first four. There is no second recording on the same day. Matching is "pick the right
person out of about 10" (chance about 10%); for the time-gap test, out of 12 with the same 24 people at every gap.
The predictions, tests and pass rules were frozen before any recording was opened; the file's fingerprint still matches.

**Scorecard (eyes closed, the pre-registered primary condition; corrected together for eight tests).**

| # | Prediction | Result (points, 95% interval) | Corrected p | Verdict |
|---|---|---|---|---|
| H1 | Same-recording score is far above the later-visit score (at least 15 points) | 99.9 vs 71.1: +28.8 (+22.1 to +35.7) | .0008 | **confirmed** |
| H2 | A matcher fitted across visits beats one fitted inside one recording | 64.9 vs 56.8: +8.1 (+3.3 to +13.2) | .008 | **confirmed** |
| H3 | Recognition is worse after about 21 months than after about 7, same 24 people | 61.9 vs 56.9: +5.0 (−7.5 to +17.3) | .90 | not confirmed |
| H4 | Removing the 20 top-variance directions helps | 71.1 → 79.7: +8.6 (+5.0 to +12.4) | .001 | **confirmed** |
| H5 | Directions learned from other people's first two visits help on later visits | 68.7 → 77.7: +8.9 (+5.7 to +12.4) | .0008 | **confirmed** |
| H6 | Trained model far above its random-weights twin (more than 20 points) | 79.7 vs 36.0: +43.7 (+37.3 to +49.8) | .0008 | **confirmed** |
| H7 | Meta's model + phase coupling together beat both | 87.4 vs 79.7 and 76.7: +7.8 (+4.1 to +11.6) | .001 | **confirmed** |
| H8 | REVE's middle layer beats its final layer | 66.8 vs 67.5: −0.7 (−4.4 to +2.9) | .90 | not confirmed |

**Six of eight confirmed, none contradicted.** With eyes open (secondary) the pattern is identical: the same six pass, the same two
do not.

What the two misses mean:

- **H3 (decay with time): cannot tell.** The numbers go the predicted way (61.9 → 57.6 → 56.9) but with 24 people the interval
  spans −7 to +17. This dataset is too small to answer the question; it does not show that recognition is stable.
- **H8 (REVE's middle layer): the Dortmund finding does not carry over.** With the 0.5 Hz cut, REVE's middle layer and final output
  are level here in plain matching. Together with the weak result on the second dataset, "REVE's middle layer is better" should be
  reported as true on Dortmund only.

Pre-registered secondary checks, all as predicted: the gain in H2 is absent for the random-weights twin (−0.3; difference +8.4,
p = .003); for the averaged read-out, earlier-visit directions beat top-variance directions (+8.8, p = .0004) while for the
per-electrode read-out the two are level (−0.4); Meta's model and phase coupling are within 10 points of each other
(+2.9, interval −3.6 to +9.3); the median same-recording score of the nine per-electrode methods is 99.2% and it does not rank them
(agreement +0.06).

Not pre-registered, so exploratory, but worth knowing:

- **The withdrawn claim stays withdrawn.** The squeezed matcher fitted inside one recording is 14 points *below* plain here, but the
  full-space version is 4.0 points *above* plain (interval +2.3 to +5.9), and the across-visit full-space matcher adds another +4.6.
  Same picture as section 2: the order holds, the "hurts" was the squeeze.
- **The filter effect replicates:** REVE +11.2 points from the 0.5 Hz cut (interval +7.6 to +14.7), CBraMod +10.4 from its 0.3 Hz cut.
- **Average referencing replicates, larger:** phase coupling +14.9, amplitude correlation +21.1 (this lab used a mastoid reference).
- Yes/no error rate for Meta's model: 0.0% inside a recording, 19.8% across visits, 15.5% after removing 20 directions.
- Error rate of the combination (added 10 Dec, section 14): 11.7% against 15.5% for Meta's model and 16.2% for phase coupling,
  all three after removing 20 directions.

Main rows, eyes closed (same recording / later visit plain / top-20 directions removed / error rate plain):

| | same recording | later visit | 20 directions removed | EER |
|---|---|---|---|---|
| Meta base, per electrode | 99.9 | 71.1 | 79.7 | 19.8 |
| Amplitude correlation, average reference | 99.6 | 76.0 | 80.3 | 19.1 |
| Phase coupling, average reference | 95.1 | 75.0 | 76.7 | 17.4 |
| Band power, average reference | 95.0 | 65.0 | 73.9 | 22.5 |
| REVE final, 0.5–75 Hz, per electrode | 100.0 | 67.5 | 69.8 | 21.4 |
| CBraMod, 0.3–75 Hz, per electrode | 99.2 | 66.4 | 72.7 | 21.8 |
| LaBraM, per electrode | 98.9 | 51.9 | 66.9 | 30.2 |
| Meta base, random weights | 69.6 | 36.7 | 36.0 | 33.8 |
| Meta base + phase coupling, 50/50 | n/a | 82.3 | 87.4 | n/a |

On its own, Meta's model is again level with the best classical measure (−3.9 against phase coupling plain, +2.9 after direction
removal, neither reliable). Combined with it, it is again clearly better than either.

**Deviations from the pre-registration (complete list).**

1. The first analysis run stopped about a quarter of the way through (its log says the job was cancelled; most likely when the
   session closed overnight).
   Before rerunning, the code was reorganised so each pair of visits is scored once instead of once per summary it feeds, and the
   work was split into four parallel parts. Nothing about what is computed changed: all 43 fingerprint rows the cancelled run
   had printed are reproduced digit for digit. I had seen those progress rows (plain scores, not the tests) before the rerun.
2. The handoff expected at least 35 four-visit people and same-day recording pairs; the dataset has 29 and none. This was found in
   the metadata check and the pre-registration was written around it (visit pairs skipped when fewer than 5 test people have both).
3. The full-space matcher rows and the filter, reference and plain-fusion comparisons above are additions, labelled exploratory.

Files: `results/v3_ds007176_confirmatory.txt` (scorecard and every fingerprint), `results/v3_ds007176_confirmatory.json`,
`results/v3_ds007176_exploratory.txt`, `results/v3_ds007176_analysis.json`.

## 12. Where the paper stands after version 3

Holds on three datasets (three labs' equipment, 39 to 208 people with repeat visits, one month to five years):

- Same-recording identity scores are at ceiling for every strong method and say little about later visits; for the networks'
  per-electrode read-outs the yes/no error rate rises from under 1% to 12–20%.
- Simple session compensation with directions learned from *other* people (known methods, now credited) recovers 6–12 points and
  transfers forward in time.
- Pretraining matters enormously (about 37–46 points over a random twin); the foundation model on its own is level with a good classical
  measure; **the two combined beat either by 4–10 points in every dataset and eye condition** (reliable in all but one comparison).
  This is the positive result.
- Average referencing and the low end of the input filter are large, cheap effects that the literature under-reports.

Withdrawn or narrowed:

- "A matcher fitted inside one recording hurts": an artefact of dimension reduction. Narrowed to "helps less than one fitted across
  sessions".
- "Same-recording score is anti-correlated with later-visit score": not reliable. Narrowed to "saturated, uninformative".
- "REVE and CBraMod collapse": largely our filter. "REVE's middle layer is better": Dortmund only.
- Decay over one to two years: not shown either way.

Still open before submission: (a) the 0.5 Hz fairness check is done (section 14);
(b) four papers still need a direct full-text check before they are cited (Wang 2022, Henao 2026, Gebregergis 2026, Goldstein 2026);
*The Identity Trap* and *DEFT* were read in full by the second reviewer; (c) figures and manuscript (Wave 4 of the handoff, not
started); (d) report sub-516 and sub-005 to the Dortmund dataset's authors.

## 13. Cost of version 3 (estimate, not checked against the Modal dashboard)

About $7 on `nishxnt-97`, under the $10 cap: Wave 1 about $1; Wave 2 about $3.6 (preparing three extra filters for 268 people was
the largest item, about $1.6; the handoff estimated $2–3 for this wave); Wave 3 about $2.3, of which about $0.45 was the cancelled
overnight run. Nothing is running now.

## 14. Fairness check: does the 0.5 Hz cut help every method, or only REVE and CBraMod? (10 Dec 2026, exploratory)

Section 10 showed REVE and CBraMod gain 7–18 points when slow drift below 0.3–0.5 Hz is filtered out. If Meta's model and LaBraM
gained nothing, the model ranking would have been tilted by our filter. They were re-run on the 0.5–75 Hz recordings already stored
from Waves 2 and 3 (no new downloads), with the same people and the same splits, so every difference is paired.
Code: `v3_hp05.py`, `summarize_v3_hp05.py`. Table: `results/v3_hp05_summary.txt`. Not pre-registered; p-values uncorrected.

Later-visit matching with direction removal (20 same-day directions on the first two datasets, top-20 variance on the third),
0.1 Hz → 0.5 Hz, paired change in points:

| | Dortmund, eyes closed | Dortmund, eyes open | Second dataset, eyes closed | Second dataset, eyes open | Third dataset, eyes closed | Third dataset, eyes open |
|---|---|---|---|---|---|---|
| Phase coupling (8–30 Hz) | 88.4 → 88.4 (0.0) | 78.3 → 78.3 (0.0) | 80.2 → 80.2 (0.0) | 60.0 → 60.0 (0.0) | 76.7 → 76.7 (0.0) | 76.2 → 76.2 (0.0) |
| Band power | 81.2 → 84.3 (+3.0) | 72.9 → 74.4 (+1.5) | 68.8 → 71.7 (+2.9) | 66.6 → 67.1 (+0.5) | 73.9 → 77.7 (+3.8) | 74.8 → 76.2 (+1.4) |
| Amplitude correlation | 85.0 → 86.1 (+1.1) | 77.5 → 78.9 (+1.4) | 74.0 → 76.1 (+2.1) | 60.7 → 62.0 (+1.3) | 80.3 → 81.3 (+1.0) | 77.5 → 78.0 (+0.4) |
| LaBraM, per electrode | 80.8 → 83.7 (+2.9) | 75.1 → 77.9 (+2.9) | 73.9 → 80.9 (+7.0) | 65.6 → 72.7 (+7.1) | 66.9 → 68.9 (+2.1) | 62.4 → 64.0 (+1.6) |
| Meta base, per electrode | 87.5 → 89.0 (+1.5) | 83.4 → 85.4 (+2.0) | 77.5 → 81.6 (+4.0) | 73.4 → 80.8 (+7.4) | 79.7 → 80.8 (+1.1) | 79.8 → 82.7 (+3.0) |

- **Every method that uses slow frequencies gains accuracy; none loses.** The one number that moves the wrong way is the plain
  yes/no error rate of Meta's model on Dortmund with eyes closed (12.2% → 12.9%). Phase coupling uses only 8–30 Hz and is unchanged to the last
  digit, which is the built-in sanity check that the two runs are otherwise identical.
- **LaBraM and Meta's model gain too, less than REVE and CBraMod did.** On the second dataset the gains are large and reliable
  (+4 to +7 points, p ≤ .004). On the third dataset they are small (+1 to +3; reliable for Meta's model with eyes open only). On Dortmund
  LaBraM gains +2 to +4 (p ≤ .008) and Meta's model +1 to +3 (p ≤ .005, except plain matching with eyes closed: +1.0, p = .14).
- **The ranking of the models is not an artefact of our filter.** With every model at a 0.3–0.5 Hz cut, Dortmund eyes closed with
  direction removal reads: Meta's model 89.0, phase coupling 88.4, LaBraM 83.7, CBraMod 83.5, REVE middle layer 79.8. Meta's model stays first among
  the foundation models; the gaps are a few points, much smaller than version 2 suggested.
- **Meta's model against the classical measure, both at 0.5 Hz:** unchanged conclusion. Eyes closed it is level with phase coupling
  (+0.6 on Dortmund, +1.3 on the second dataset, +4.1 on the third, none reliable); eyes open it is ahead (+7.1, +20.8 and +6.5).
- **The combination result does not depend on the filter:** third dataset, eyes closed, top-20 removed: 87.4% at 0.1 Hz, 87.7% at 0.5 Hz.
- A detail worth a sentence in the methods: Meta's own input processor already applies a 0.1–75 Hz band-pass and 50/60 Hz notches
  (read from its settings), so 0.1 Hz is that model's own published setting. It still benefits from a stricter cut on two datasets.
  A 0.5 Hz high-pass is a cheap, model-independent recommendation for any cross-session EEG work.

Meta's model on Dortmund was added in a second run the same day (about 18 minutes of computing), after the rest of this check.
Re-running the Dortmund analysis with it left every other Dortmund row unchanged.

**Fusion error rates on the third dataset** (left out of the first run; the rerun reproduces every accuracy exactly).
Error rates here are computed on standardised scores, so they differ slightly from the single-method values in section 11.

| eyes closed, all later-visit pairs | Meta alone: top-1 / EER | phase coupling alone | both, 50/50 |
|---|---|---|---|
| plain | 71.1 / 19.1 | 75.0 / 17.1 | **82.3 / 13.8** |
| top-20 variance directions removed | 79.7 / 15.5 | 76.7 / 16.2 | **87.4 / 11.7** |
| earlier-visit directions removed | 80.0 / 15.0 | 78.8 / 15.4 | **87.6 / 11.4** |

Eyes open: 84.8 / 13.9, 88.3 / 11.5 and 89.2 / 11.5 for the combination. The combination cuts the error rate by about a quarter.

**Cost of this check (estimate, not checked against the Modal dashboard):** about $1.65 ($0.90 for the first run, $0.75 for Meta's model on Dortmund), which brings
version 3 to roughly $8.70 of the $10 cap. Nothing is running.
