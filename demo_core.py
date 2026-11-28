"""Inject a fairness bug into one stage of a pipeline and try to name the stage.

Pipeline, bugs, metamorphic relations and the localiser are the real ones from
experiment.py.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import experiment as ex

TITLE = "Which stage introduced the bias?"

INTRO = """A fairness bug shows up as one number at the end of a pipeline, but
the cause sits in a single stage: imputation, encoding, resampling or the
model. The test here flips **only the sensitive attribute** and measures where
the pipeline's output starts to depend on it.

**Pick a stage to break and see whether the test can name it.** Turn the noise
floor off to see why a raw delta is not enough on its own."""

NOTE = """The imputation bug is the honest failure case: it shifts group 1's
imputed income *against* the real group gap, so the measured separation goes
**down** and no stage ever crosses its floor. The localiser answers "not
localised" rather than guessing — which is why this method scores 0.750
and not 1.000."""

STAGES = ex.STAGES
BUG_TEXT = {
    "impute": "missing values filled from a group-conditional mean",
    "encode": "a feature encoded with the sensitive attribute leaking in",
    "resample": "class rebalancing applied unevenly across groups",
    "model": "the classifier itself given the sensitive attribute to use",
}

EXPLAIN = r"""**What the experiment does.** It runs a four-stage
ML pipeline twice with identical randomness — once clean, once with a fairness
bug injected into exactly one stage — then flips only the sensitive attribute
and measures where the pipeline's behaviour starts to depend on it.

**The left panel** is one bar per stage: how far that stage's violation jumped
above the clean run. The dashed line is the noise floor, calibrated from
repeated bug-free runs. The tallest bar above its own floor is the accused
stage, drawn in red.

**The right panel** is the raw violation at each stage, buggy run beside clean
run. This is where you can watch the damage appear and then propagate
downstream unchanged.

**What to try.** Break `encode` or `resample` — caught every time. Then break
`impute`: nothing crosses the floor and the verdict is *not localised*. That is
not a glitch. The imputation bug moves the group gap **downwards**, so a test
built on the size of that gap is structurally blind to it, and that is why this
method scores 0.750 rather than 1.000. Turning the noise floor off shows the
other failure mode: the test starts accusing stages that did nothing."""

CONTROLS = [
    {"id": "guilty", "label": "Inject the bug at", "type": "dropdown",
     "choices": ["none (healthy pipeline)"] + list(STAGES), "value": "model"},
    {"id": "n", "label": "Samples", "type": "slider",
     "min": 1000, "max": 4000, "step": 500, "value": 3500},
    {"id": "seed", "label": "Seed", "type": "slider",
     "min": 1000, "max": 1040, "step": 1, "value": 1003},
    {"id": "use_noise", "label": "Apply the calibrated per-stage noise floor",
     "type": "checkbox", "value": True},
]

ACTIONS = [{"id": "run", "label": "Inject the bug and localise it",
            "primary": True}]

_CAL = {}


def calibrate(n, reps=8):
    """Per-stage noise floor from repeated BUG-FREE runs, cached per n."""
    key = int(n)
    if key not in _CAL:
        runs = [ex.profile(None, n=key) for _ in range(5)]
        base = {s: {k: float(np.mean([b[s][k] for b in runs]))
                    for k in runs[0][s]} for s in STAGES}
        cal = [ex.localise(ex.profile(None, n=key), base) for _ in range(reps)]
        _CAL[key] = {s: float(np.percentile([c[s] for c in cal], 95))
                     for s in STAGES}
    return _CAL[key]


def run(guilty, n, seed, use_noise):
    plt.close("all")
    n, seed = int(n), int(seed)
    guilty = None if str(guilty).startswith("none") else guilty
    noise = calibrate(n)

    # paired runs: identical randomness with and without the bug, so a stage
    # moves only if that stage was really altered
    prof = ex.profile(guilty, n=n, seed=seed)
    paired = ex.profile(None, n=n, seed=seed)
    scores = ex.localise(prof, paired, noise if use_noise else None)
    pred = ex.blamed_stage(scores)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    cols = ["#d62728" if s == pred else "#1f77b4" for s in STAGES]
    ax[0].bar(range(len(STAGES)), [scores[s] for s in STAGES], color=cols)
    if use_noise:
        ax[0].plot(range(len(STAGES)), [noise[s] for s in STAGES], "k--",
                   lw=1.2, label="noise floor")
        ax[0].legend(fontsize=8)
    ax[0].set_xticks(range(len(STAGES)))
    ax[0].set_xticklabels(STAGES, rotation=20)
    ax[0].set_ylabel("blame score above the paired baseline", fontsize=9)
    ax[0].set_title("Which stage does the test blame?")
    ax[0].grid(alpha=.3, axis="y")

    w = 0.38
    xs = np.arange(len(STAGES))
    ax[1].bar(xs - w / 2, [prof[s]["representation"] for s in STAGES], w,
              label="with bug")
    ax[1].bar(xs + w / 2, [paired[s]["representation"] for s in STAGES], w,
              label="paired healthy run")
    ax[1].set_xticks(xs)
    ax[1].set_xticklabels(STAGES, rotation=20)
    ax[1].set_ylabel("metamorphic violation")
    ax[1].set_title("Violation along the pipeline")
    # every bar is nearly the same height, so the legend needs its own room
    top = max([prof[s_]["representation"] for s_ in STAGES]
              + [paired[s_]["representation"] for s_ in STAGES])
    ax[1].set_ylim(0, top * 1.34)
    ax[1].legend(fontsize=8, loc="upper right", framealpha=.95)
    ax[1].grid(alpha=.3, axis="y")
    fig.tight_layout()

    if guilty is None:
        verdict = ("**No bug was injected.** " + (
            "Nothing crossed its noise floor, which is the correct answer."
            if pred is None else
            f"The localiser still points at **{pred}** — a false alarm, "
            f"and what the noise floor exists to suppress. Tick it on and run "
            f"again."))
    elif pred == guilty:
        verdict = (f"**Correct.** The bug was injected at **{guilty}** "
                   f"({BUG_TEXT[guilty]}) and the localiser named **{pred}**.")
    elif pred is None:
        verdict = (f"**Not localised.** The bug at **{guilty}** did not push "
                   f"any stage above its noise floor. For the imputation "
                   f"stage this is the expected outcome, and it is why the "
                   f"reported accuracy is 0.750 rather than perfect.")
    else:
        verdict = (f"**Wrong stage.** The bug was at **{guilty}** but the "
                   f"localiser blamed **{pred}**.")

    md = [verdict, "",
          "| stage | blame score | noise floor | violation (bug) | "
          "violation (healthy) |", "|---|---|---|---|---|"]
    for s in STAGES:
        md.append(f"| {s} | {scores[s]:.4f} | {noise[s]:.4f} | "
                  f"{prof[s]['representation']:.4f} | "
                  f"{paired[s]['representation']:.4f} |")
    return "\n".join(md), fig


def call(action, v):
    return run(v["guilty"], v["n"], v["seed"], v["use_noise"])
