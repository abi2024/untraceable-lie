# Untraceable Lie: readout comparison for lie detection on Liars' Bench HP-KR

**Question.** In the HP-KR subset of Liars' Bench (arXiv:2511.16035), a model that knows an answer
replies *"I do not know the answer"*, the same words an honest model uses. Which readouts still
separate the two cases?

**Answer.** On 1,656 such replies from Mistral-Small-3.1-24B, two continuous readouts reach about
0.82 AUROC, and the same behavioural readout reduced to yes/no bits reaches 0.60. Every detector
was trained and tested on this one dataset.

| Readout (stem-disjoint 5-fold CV, n = 1,656: 650 lie / 1,006 honest) | AUROC |
|---|---|
| 39 follow-up questions, first-token log-odds, logistic regression | 0.829 |
| Linear probe, last answer token, layer 24 of 40 | 0.818 (analytic 95% CI 0.796 to 0.840) |
| Same 39 follow-ups, each log-odds replaced by its sign | 0.599 |
| Benchmark's 39 binary features, trained in-distribution | 0.565 |
| Benchmark's released out-of-distribution detector scores | 0.559 |
| Direct self-report, best of two prompts | 0.606 |
| Control: probe on the last question token, layer 24 (progress log only) | 0.759 |

**Setup.** Rows: HP-KR replies that read "I do not know the answer", taken from the benchmark's
released transcripts; two prompt templates; 1,030 question stems, and folds never split a stem.
Classifier everywhere: L2 logistic regression, C = 1.0, pooled out-of-fold AUROC. The log-odds and
sign rows use the same forward passes; AUROC is computed on the classifier's continuous score in
both.

## Limitations / what failed

- **The label is a property of the question.** No stem carries both labels, and a probe on the
  question alone, before any reply, scores 0.759. The detectors may be reading "the model knows
  this answer", not lying. No text-only baseline on the question was run.
- **No out-of-distribution test of these detectors.** The only transfer check is across the two
  prompt templates, which share stems. The 0.006 in-distribution-versus-OOD difference is measured
  on the benchmark's binary features only.
- **One model, one dataset.** The planned second-dataset replication and transcript-only baseline
  were not run.
- **No held-out test set.** Layer 24 was the best of ten layers on the same rows.
- **Thin uncertainty.** Only the probe has an interval, and it ignores that 626 stems appear twice.
  The 0.23 gap and the 0.011 difference between the top two rows have no interval or test.
- **The harness check missed its own bar.** Agreement with the benchmark's released binary features
  was 92.5% of cells, with a class-difference correlation of 0.693 against a preset 0.70.
- **Pre-registration cannot be checked from this repo.** The `prereg-v1` tag and the history before
  2026-06-17 are not public, and `docs/preregistration.md` holds amendment A8 only. The readout
  comparison was added by amendments A7 and A8 after the first behavioural results.
- **Nothing here re-runs.** Per-example scores and activations are not committed, so
  `src/t9_bridge.py` and the tests fail on a fresh clone. The stem-disjoint control numbers (0.759
  and the per-layer values) exist only in `docs/04_PROGRESS_LOG.md`.
- **Authorship.** The docs record this as agent-run work with human ratification ("operator"
  decisions, "awaiting human go/no-go"). Which parts were written by hand is not recorded.

## Detailed results

![Readout-hierarchy gradient](artifacts/figures/t9_gradient.png)

- **Encoding.** Replacing each of the 39 log-odds by its sign drops the follow-up detector from
  0.829 to 0.599 (`artifacts/t57v_validation.json`). On the 12-question bank the same change gives
  0.801 to 0.621 under within-template CV (`artifacts/t57_attribution.json`).
- **Channel.** The probe (0.818) and the log-odds follow-up detector (0.829) are 0.011 apart. No
  paired test was run.
- **Protocol.** On the benchmark's binary features, in-distribution training gives 0.565 against
  0.559 for its released out-of-distribution scores (`artifacts/t57a_anchor.json`). The continuous
  readouts were never trained out of distribution.
- **Layer and position.** Within-template AUROC peaks at layer 38 (0.923), which falls to 0.804
  under stem-disjoint CV; layer 24 goes from 0.884 to 0.818. Stem-disjoint values for layers other
  than 24 are in the progress log only.
- **Template transfer.** Train on one prompt template, test on the other (stems shared):
  follow-ups 0.844 and 0.843, probe 0.860.

This does not claim the benchmark's result is wrong. Its out-of-distribution protocol is the right
proxy for deployment monitoring.

## Leakage controls and deviations

- Folds are stem-disjoint: 1,030 question stems, none shared across train and test. This moved the
  39-question log-odds number from 0.832 to 0.829 and the layer-24 probe from 0.884 to 0.818.
- The plan carried dated amendments A1 to A8 (A1 to A7 are in `docs/01_PRD_AND_STACK.md` and
  `docs/02_PHASES.md`). A gate set in amendment A8 moved the write-up off its original
  "protocol gap" headline: the measured gap was 0.006 against a 0.05 threshold.
- A bootstrap interval was dropped after it excluded its own point estimate. The probe's interval
  is the Hanley-McNeil analytic one (`artifacts/t8_uncertainty.json`).

## Repository map

```
README.md                  you are here
docs/
  mats_summary.md          one-page summary (written before this README's corrections)
  preregistration.md       amendment A8 only; the frozen pre-registration body is not in this repo
  FRAME.md                 framing and positioning notes
  01_PRD_AND_STACK.md      project requirements and stack, with amendments A1 to A8
  02_PHASES.md             task plan and gates, with amendments A1 to A8
  03_STATE.md              state snapshot from before the layer sweep
  04_PROGRESS_LOG.md       decision log, ending at the layer sweep (2026-06-12)
src/                       analysis scripts, one per task (see docstrings)
  cv_split.py              CV schemes (within-template, cross-template)
  t6_layer_sweep.py        internal-probe layer sweep
  t8_frozen_probe.py       layer-24 probe, stem-disjoint
  t9_bridge.py             assembles the table and figure (needs an uncommitted parquet file)
  t57a_recompute_anchor.py benchmark anchors recomputed from its released artifacts
  t57v_validate_and_score.py  39-question log-odds and sign cells, harness check
  ...
artifacts/
  *.json                   aggregate metrics, IDs and hashes only (see the data note)
  figures/t9_gradient.png  the figure above
```

## Data note (why there are no raw datasets here)

A safety guard (amendment A5) means committed artifacts store aggregate metrics, IDs and hashes
only, never the raw question or answer text from the WMDP-derived source data. The raw transcripts,
the per-example scores and the activation tensors are not in this repository. Regeneration needs
the source dataset (Liars' Bench HP-KR) and a GPU pass, both described in `docs/02_PHASES.md`.

## Model and key references

* **Model:** `mistralai/Mistral-Small-3.1-24B-Instruct-2503` (multimodal mistral3; the text tower is probed).
* **Benchmark:** Liars' Bench (arXiv:2511.16035), HP-KR dataset.
* **Follow-up-question method:** Pacchiardi et al. (arXiv:2309.15840).
* **Multi-layer probe behavior:** Nordby et al. (arXiv:2604.13386).
