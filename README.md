# Which Stage Introduced the Bias?

*Metamorphic fault localisation for fairness bugs in machine learning pipelines.*

Fairness testing reports **that** a pipeline is biased. It does not report
**which stage** made it so, and a production pipeline has many stages. This
builds the localisation step, then asks the question that decides whether it can
ever be deployed: can the paired clean run it depends on be removed?

![Architecture diagram](architecture.png)

## Method

A four-stage pipeline, `impute → encode → resample → model`, with a known
fairness bug injected into exactly one stage. Because the injection is
controlled, there is **ground truth** for which stage is guilty, so localisation
accuracy is measurable rather than merely plausible. Metamorphic relations are
applied to the intermediate representation after each stage, and blame is
attributed to the stage where the violation jumps.

The injected bugs are realistic rather than strawmen: group-conditional mean
imputation, a feature-engineering term that leaks the sensitive attribute, class
balancing that drops positives from one group, and an unregularised model left to
overfit leaked structure.

## What it found

**Localisation works on three stages of four: 0.750 accuracy, 36 of 48**,
against a paired clean run of the same pipeline. Encoding, resampling and model
bugs are named correctly every time; the same holds on UCI Adult.

**The imputation bug is never localised, and that is the interesting part.** It
fills missing values from a group-conditional mean that shifts group 1
*against* the real group gap, so the measured separation goes **down** rather
than up and no stage clears its noise floor. The localiser answers "not
localised" instead of guessing — a metamorphic relation built on the size of a
group difference is structurally blind to a bug that shrinks it.

**The paired run is the problem, and three attempts to remove it failed.** A
deployed auditor cannot re-execute a clean copy of the pipeline on every audit.
Three baseline-free localisers all landed at chance:

| attempt | accuracy | chance |
|---|---|---|
| 1 | 0.275 | 0.250 |
| 2 | 0.275 | 0.250 |
| 3 | 0.250 | 0.250 |

**The fourth works, and it inverts the diagnosis.** Taking the per-column
reference from **history**, each column's mean and standard deviation of group
separation over twelve earlier clean runs, reaches **0.875** with no
re-execution at audit time. The entire residual is a single `impute`/`encode`
confusion.

The interesting part is that this reference is **noisy**: its median coefficient
of variation is above 0.5, and it works anyway. So the first three attempts did
not fail for want of a *stable* reference, they failed for want of *any*
reference. That is a cheaper requirement than it looked, and it is the finding
that makes the method deployable.

![Localisation accuracy by method](figure_localisation.png)

## A companion result: repairs do not survive maintenance

A fairness repair is fitted once and then the model goes through routine
maintenance, which nobody re-audits. On UCI Adult, the repair takes the
demographic-parity gap from **0.1784 to 0.0079**. Then:

| operation | accuracy | DP gap | repair lost? |
|---|---|---|---|
| fine-tune on new data | 0.8372 | **0.1704** | **yes** |
| quantise 8-bit | 0.7677 | 0.0082 | no |
| quantise 4-bit | 0.7663 | 0.0073 | no |
| prune 30% | 0.7667 | 0.0061 | no |
| prune 50% | 0.7649 | 0.0047 | no |
| retrain on refresh | 0.8478 | **0.2030** | **yes** |

**Two of six routine operations destroy the repair**, the worst taking the gap
from 0.0079 to 0.2030, a **25.7×** regression that lands past the unrepaired
model. The split is clean and not obvious: the gradient-based operations break
it and the compression operations do not. That makes fairness regression a
testable property in CI rather than a one-off audit.

## Scope

| | |
|---|---|
| **pipeline** | four stages, logistic classifier |
| **data** | synthetic for ground-truth bug injection, **UCI Adult** (48,842 rows) for the real-data arm |
| **bugs** | one injected at a time |
| **replication** | 10 paired trials per stage, 12 calibration runs for the history arm |
| **shows** | stage attribution works, and the paired-run requirement is largely removable |
| **does not show** | multiple simultaneous bugs, or transfer across pipeline *versions* rather than seeds |

## Running it

```bash
pip install -r requirements.txt
python experiment.py              # synthetic, ground-truth bug injection
python experiment_real.py         # UCI Adult, clean-run profile
python experiment_regression.py   # does a repair survive maintenance
python experiment_prior.py        # the reference from history
```

| script | runtime | downloads | outputs |
|---|---|---|---|
| `experiment.py` | ~40 s | none | `results.json`, `figure_localisation.png` |
| `experiment_real.py` | ~3 min | Adult, ~5 MB once | `results_real.json`, `figure_real_localisation.png` |
| `experiment_regression.py` | ~3 min | cached | `results_regression.json`, `figure_regression.png` |
| `experiment_prior.py` | ~6 min | cached | `results_prior.json`, `figure_prior.png` |

CPU only. The synthetic arm needs no download, because ground-truth bug injection
is what makes localisation measurable at all. The real-data arm exists to check
that the conclusions survive a dataset nobody constructed for the purpose.

## Full write-up

The complete report, with the metamorphic relations, all four baseline-free
attempts and the per-column reference analysis, is in
**[report.pdf](report.pdf)**. The architecture diagram is also available as
[architecture.pdf](architecture.pdf). The report’s closing section states the limitations of every result in full.
