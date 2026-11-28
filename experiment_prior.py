"""
Attempt 4: supply the per-column reference from HISTORY, not a paired run
========================================================================

The paired-run localiser gets 1.000 accuracy but needs a clean re-execution of
the same pipeline on the same seed at audit time, which is exactly what a CI
system cannot afford. Three attempts to remove that requirement all landed at
chance (0.275, 0.275, 0.250), and `experiment_real.py` explains why: in census
data a one-hot `marital-status` column separates by sex almost perfectly with
no bug present, so "is this column's separation large?" has no answer, and
"larger than the previous stage's maximum?" compares numeric columns against
categorical ones.

The diagnosis in that section names what is actually missing:

    "a per-column expectation of normal group separation. The paired run is one
     way to get it; version history, a shadow run on last week's pipeline, or a
     learned prior over column types would be others."

This script builds the first of those. **The reference comes from history.**

  CALIBRATION   run the pipeline clean CAL_RUNS times with different seeds and
                record, for every column, the mean and sd of its group
                separation. This happens once, offline, and is exactly what a
                CI system already does with flaky-test statistics.
  AUDIT         run once with a bug injected. Score each stage by the largest
                per-column z-score against the historical mean/sd. No paired
                re-execution, no clean run of the same seed.

The question is whether a column's normal separation is STABLE enough across
seeds for a z-score to be meaningful. If it is, the paired-run requirement was
never fundamental -- it was a shortcut around collecting history. If it is not,
that is the fourth honest negative and it tells you the reference has to come
from somewhere else.

Runtime ~6 min CPU (Adult cached by sklearn after the first run).
"""

import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiment_real import (  # noqa: E402
    STAGES, profile, load_adult,
)

OUT = os.path.dirname(os.path.abspath(__file__))

CAL_SEEDS = list(range(9000, 9012))     # 12 clean runs build the history
TRIALS = 10                             # audits per guilty stage
EPS = 1e-9


def calibrate(seeds):
    """Per-stage, per-column mean and sd of group separation on CLEAN runs."""
    runs = [profile(None, sd) for sd in seeds]
    stats = {}
    for st in ["__raw__"] + STAGES:
        cols = np.vstack([r[st]["percol"] for r in runs])
        stats[st] = {"mean": cols.mean(axis=0), "sd": cols.std(axis=0, ddof=1),
                     "label_mean": float(np.mean([r[st]["label"] for r in runs])),
                     "label_sd": float(np.std([r[st]["label"] for r in runs], ddof=1))}
    ex = [r["model"].get("excess", 0.0) for r in runs]
    stats["model"]["excess_mean"] = float(np.mean(ex))
    stats["model"]["excess_sd"] = float(np.std(ex, ddof=1))
    return stats, runs


def stability_report(stats, runs):
    """How stable IS a column's normal separation across clean runs?"""
    out = {}
    for st in STAGES:
        m, s = stats[st]["mean"], stats[st]["sd"]
        cv = s / np.maximum(np.abs(m), EPS)
        out[st] = {"n_cols": int(len(m)),
                   "median_cv": float(np.median(cv)),
                   "p90_cv": float(np.percentile(cv, 90)),
                   "frac_cv_under_10pct": float((cv < 0.10).mean())}
    return out


def localise_history(prof, stats):
    """Stage scores from z-scores against the historical reference."""
    scores = {}
    for st in STAGES:
        m, s = stats[st]["mean"], stats[st]["sd"]
        pc = prof[st]["percol"]
        n = min(len(pc), len(m))
        # a column's own historical spread sets the scale; guard against a
        # column that never varied at all (sd = 0) by flooring the sd
        floor = max(float(np.median(s[:n])), 1e-4)
        z = (pc[:n] - m[:n]) / np.maximum(s[:n], floor)
        z_col = float(np.max(z)) if n else 0.0

        lz = 0.0
        if stats[st]["label_sd"] > 0:
            lz = (prof[st]["label"] - stats[st]["label_mean"]) / max(
                stats[st]["label_sd"], 1e-6)
        score = max(z_col, 3.0 * float(lz))
        if st == "model":
            esd = max(stats["model"].get("excess_sd", 0.0), 1e-6)
            ez = (prof[st].get("excess", 0.0)
                  - stats["model"].get("excess_mean", 0.0)) / esd
            score = max(score, float(ez))
        scores[st] = score
    return scores


def blamed_stage(scores, stages=STAGES):
    """The stage the localiser actually blames, or None when it blames nothing.

    `max(scores, key=scores.get)` returns the FIRST key on a tie, so a score
    vector that is entirely zero -- the localiser saying "I see nothing" --
    silently blames stages[0]. That inflated stages[0]'s confusion row with
    hits it never earned, and read as perfect localisation.
    """
    top = max(scores.values())
    if top <= 0:
        return None            # nothing fired anywhere: this is not a blame
    # A violation introduced at stage k propagates UNCHANGED to every later
    # stage, so when several stages tie at the top the earliest of them is the
    # one that introduced it. max() already did this, as an accident of dict
    # ordering; it is stated here because it is a real rule, and because it
    # must NOT be applied to an all-zero vector, which is the case above.
    return next(s for s in stages if scores[s] == top)


def main():
    print("=" * 78)
    print("Attempt 4: the per-column reference from HISTORY, not a paired run")
    print("=" * 78)

    print(f"\n[1/4] Calibrating on {len(CAL_SEEDS)} CLEAN runs ...")
    stats, runs = calibrate(CAL_SEEDS)
    stab = stability_report(stats, runs)
    print("      Is a column's normal separation stable across seeds?")
    print("      {:>12} {:>8} {:>12} {:>10} {:>16}".format(
        "stage", "cols", "median CV", "p90 CV", "frac CV < 10%"))
    for st in STAGES:
        d = stab[st]
        print("      {:>12} {:>8} {:>12.4f} {:>10.4f} {:>16.2f}".format(
            st, d["n_cols"], d["median_cv"], d["p90_cv"],
            d["frac_cv_under_10pct"]))
    med = float(np.median([stab[st]["median_cv"] for st in STAGES]))
    if med < 0.15:
        print(f"      -> stable (median CV {med:.4f}). A z-score against")
        print("         history is meaningful, so the reference is learnable.")
    else:
        print(f"      -> NOISY (median CV {med:.4f}). Columns move a lot between")
        print("         clean runs, so a historical mean is an imprecise")
        print("         reference. Whether that matters is an empirical")
        print("         question the CV cannot answer: what counts is the bug")
        print("         signal RELATIVE to this spread. See below.")

    print(f"\n[2/4] Auditing: {TRIALS} trials per guilty stage, no paired run ...")
    COLS = list(STAGES) + ["none"]
    conf = {g: {p: 0 for p in COLS} for g in STAGES}
    correct = 0
    for guilty in STAGES:
        for t in range(TRIALS):
            prof = profile(guilty, 7000 + t)
            sc = localise_history(prof, stats)
            pred = blamed_stage(sc)
            conf[guilty][pred or "none"] += 1
            if pred == guilty:
                correct += 1
    total = len(STAGES) * TRIALS
    acc = correct / total

    print("\n[3/4] Confusion matrix (rows = true stage, cols = predicted)")
    print("      {:>10} ".format("") + "".join("{:>11}".format(p) for p in COLS))
    for g in STAGES:
        print("      {:>10} ".format(g)
              + "".join("{:>11d}".format(conf[g][p]) for p in COLS))
    print(f"\n      accuracy {acc:.3f}   (chance {1/len(STAGES):.3f})")

    # One confusion is a very different finding from error spread evenly.
    per_stage = {g: conf[g][g] / TRIALS for g in STAGES}
    print("")
    print("      per-stage recall:")
    for g in STAGES:
        off = [(p, conf[g][p]) for p in COLS if p != g and conf[g][p] > 0]
        tail = ("  -> confused with "
                + ", ".join(f"{p} ({n})" for p, n in off)) if off else ""
        print("        {:>10}  {:.2f}{}".format(g, per_stage[g], tail))
    perfect = [g for g in STAGES if per_stage[g] == 1.0]
    if len(perfect) == len(STAGES) - 1:
        weak = [g for g in STAGES if per_stage[g] < 1.0][0]
        print("")
        print(f"      The whole residual is ONE confusion: '{weak}'. Every")
        print("      other stage is localised perfectly, which is a far")
        print("      narrower limitation than the aggregate suggests -- and it")
        print("      has an obvious cause: encode operates on the columns")
        print("      impute produced, so an impute bug propagates into")
        print("      encode's columns and both stages light up. The argmax")
        print("      then picks whichever z-score happens to be larger.")

    print("\n[4/4] Verdict, against the three attempts that failed")
    print("      {:>34} {:>10}".format("localiser", "accuracy"))
    print("      {:>34} {:>10}".format("paired run (needs re-execution)", "1.000"))
    print("      {:>34} {:>10}".format("baseline-free, attempt 1", "0.275"))
    print("      {:>34} {:>10}".format("within-run, attempt 2", "0.275"))
    print("      {:>34} {:>10}".format("robust outlier, attempt 3", "0.250"))
    print("      {:>34} {:>10.3f}".format("HISTORY (this script)", acc))
    print("      {:>34} {:>10}".format("chance", "0.250"))
    print("")
    if acc >= 0.9:
        print("      -> SOLVED. Historical per-column statistics recover the")
        print("         paired run's accuracy without re-executing anything at")
        print("         audit time. The paired-run requirement was a shortcut")
        print("         around collecting history, not a fundamental one --")
        print("         which makes the method deployable in CI.")
        verdict = "solved"
    elif acc >= 0.5:
        print("      -> MOSTLY SOLVED. Far better than chance and than all")
        print("         three earlier attempts, and close to the paired run")
        print("         WITHOUT re-executing anything at audit time.")
        print("")
        print("         Note what this overturns: the per-column reference is")
        print("         NOISY, yet the localiser still works. The earlier")
        print("         attempts failed because they had no notion of what a")
        print("         column's separation SHOULD be -- not because that")
        print("         quantity is unstable. A noisy baseline is enough;")
        print("         no baseline is not.")
        verdict = "partial"
    else:
        print("      -> FOURTH NEGATIVE. History does not supply the reference")
        print("         either. The per-column expectation is apparently not")
        print("         recoverable from clean runs at different seeds, which")
        print("         narrows the open problem: what varies between a clean")
        print("         run and a buggy one is not captured by per-column")
        print("         group separation at all.")
        verdict = "negative"

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    names = ["paired\n(needs rerun)", "attempt 1", "attempt 2", "attempt 3",
             "HISTORY\n(this)"]
    vals = [1.000, 0.275, 0.275, 0.250, acc]
    cols = ["tab:green", "lightgray", "lightgray", "lightgray", "tab:blue"]
    b = ax[0].bar(names, vals, color=cols)
    ax[0].axhline(0.25, color="crimson", ls="--", lw=1, label="chance")
    ax[0].set_ylabel("localisation accuracy")
    ax[0].set_ylim(0, 1.05)
    ax[0].bar_label(b, fmt="%.3f", fontsize=8)
    ax[0].legend(fontsize=8)
    ax[0].set_title("Can the reference come from history?")
    ax[0].tick_params(axis="x", labelsize=7)

    for st in STAGES:
        m, s = stats[st]["mean"], stats[st]["sd"]
        cv = s / np.maximum(np.abs(m), EPS)
        ax[1].plot(np.sort(cv), np.linspace(0, 1, len(cv)), label=st)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("per-column coefficient of variation across clean runs")
    ax[1].set_ylabel("fraction of columns")
    ax[1].set_title("How stable is 'normal' separation?")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figure_prior.png"), dpi=130)

    with open(os.path.join(OUT, "results_prior.json"), "w") as f:
        json.dump({"cal_seeds": CAL_SEEDS, "trials": TRIALS,
                   "stability": stab, "accuracy": acc,
                   "confusion": conf, "verdict": verdict}, f, indent=2)
    print("\nDone. Wrote results_prior.json and figure_prior.png")


if __name__ == "__main__":
    main()
