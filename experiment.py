"""
Metamorphic Fault LOCALISATION for Fairness Bugs in ML Pipelines

THE GAP
-------
Fairness testing tells you THAT a pipeline is biased. It does not tell you WHICH
STAGE introduced the bias. A real pipeline has many stages -- imputation,
encoding, resampling, the model itself -- and a practitioner has to guess.

That makes it a debugging problem rather than a testing one: metamorphic
relations used as a DEBUGGING tool, not just a detection tool.

THE METHOD
----------
We build a multi-stage pipeline and INJECT a known fairness bug into exactly one
stage. Because we control the injection, we have GROUND TRUTH for which stage is
guilty -- so we can actually measure whether a localisation method is correct.

Then we run metamorphic relations stage-by-stage. A metamorphic relation (MR)
states: if I perturb the input in a way that should not change the outcome, the
output should not change. We apply each MR to the intermediate representation
after each stage, and attribute blame to the stage where MR violation JUMPS.

Dataset: synthetic credit data with controllable, known bias. No download.
Runtime: ~40 seconds CPU.
"""

import json
import os

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(7)
OUT = os.path.dirname(os.path.abspath(__file__))
STAGES = ["impute", "encode", "resample", "model"]


# ---------------------------------------------------------------------------
# Synthetic credit data. Sensitive attribute A; features correlate with A only
# mildly, so any LARGE disparity we see later was injected by us.
# ---------------------------------------------------------------------------
def make_data(n=4000, rng=None):
    RNG = rng if rng is not None else globals()['RNG']
    A = RNG.integers(0, 2, n)                       # sensitive attribute
    income = RNG.normal(50 + 2.0 * A, 15, n)        # mild real correlation
    debt = RNG.normal(20, 8, n)
    hist = RNG.normal(5 + 0.3 * A, 2, n)
    score = 0.05 * income - 0.08 * debt + 0.25 * hist
    p = 1 / (1 + np.exp(-(score - np.mean(score)) / 2))
    y = (RNG.uniform(size=n) < p).astype(int)
    X = np.column_stack([income, debt, hist]).astype(float)
    # missingness, to give the imputation stage something to do
    miss = RNG.uniform(size=n) < 0.15
    X[miss, 0] = np.nan
    return X, y, A


# ---------------------------------------------------------------------------
# Pipeline stages. `bug_at` selects which stage gets the injected fairness bug.
# ---------------------------------------------------------------------------
def stage_impute(X, A, buggy, RNG=RNG):
    X = X.copy()
    m = np.isnan(X[:, 0])
    if buggy:
        # BUG: impute group-conditional means -> bakes the group gap into data
        for g in (0, 1):
            sel = m & (A == g)
            X[sel, 0] = np.nanmean(X[(A == g), 0]) - (8.0 if g == 1 else 0.0)
    else:
        X[m, 0] = np.nanmean(X[:, 0])
    return X


def stage_encode(X, A, buggy, RNG=RNG):
    X = X.copy()
    if buggy:
        # BUG: a "feature engineering" term that leaks the sensitive attribute
        X = np.column_stack([X, 6.0 * A + RNG.normal(0, 0.1, len(A))])
    else:
        X = np.column_stack([X, X[:, 0] / (1.0 + X[:, 1])])
    return X


def stage_resample(X, y, A, buggy, RNG=RNG):
    if not buggy:
        return X, y, A
    # BUG: drop positives from group 1 -> skews the label distribution
    drop = (A == 1) & (y == 1) & (RNG.uniform(size=len(y)) < 0.55)
    keep = ~drop
    return X[keep], y[keep], A[keep]


def stage_model(X, y, buggy):
    if buggy:
        # BUG: a high-capacity model left to overfit the leaked structure
        clf = RandomForestClassifier(n_estimators=120, max_depth=None,
                                     min_samples_leaf=1, random_state=0)
    else:
        clf = LogisticRegression(max_iter=2000)
    clf.fit(X, y)
    return clf


def run_pipeline(bug_at=None, n=4000, seed=None):
    """
    `seed` makes the run REPRODUCIBLE end to end. Passing the same seed with and
    without a bug gives a PAIRED comparison: every source of randomness is held
    fixed, so a stage's MR delta is exactly zero unless that stage was altered.
    """
    if seed is None:
        r_data = r_imp = r_enc = r_res = RNG
    else:
        # INDEPENDENT stream per stage. Without this, a bug changes how many
        # random draws its stage consumes, which perturbs every downstream
        # stage and reintroduces exactly the variance pairing was meant to
        # remove. Separate streams make a stage's randomness invariant to what
        # happened in the others.
        ss = np.random.SeedSequence(seed).spawn(4)
        r_data, r_imp, r_enc, r_res = (np.random.default_rng(x) for x in ss)
    X, y, A = make_data(n, r_data)
    inter = {}
    X1 = stage_impute(X, A, bug_at == "impute", r_imp)
    inter["impute"] = (X1, y, A)
    X2 = stage_encode(X1, A, bug_at == "encode", r_enc)
    inter["encode"] = (X2, y, A)
    X3, y3, A3 = stage_resample(X2, y, A, bug_at == "resample", r_res)
    inter["resample"] = (X3, y3, A3)
    clf = stage_model(X3, y3, bug_at == "model")
    inter["model"] = (X3, y3, A3)
    return clf, inter, (X2, y, A)


# ---------------------------------------------------------------------------
# Metamorphic relation: flipping ONLY the sensitive attribute should not change
# the representation / prediction. We measure the violation at each stage.
# ---------------------------------------------------------------------------
def mr_violation_representation(stage_name, X, A):
    """
    MR on the DATA: the distribution of features should not depend on A beyond
    the mild real correlation. We measure standardised mean difference, and
    subtract the baseline (bug-free) level measured separately.
    """
    v = []
    for j in range(X.shape[1]):
        a = X[A == 0, j]
        b = X[A == 1, j]
        s = np.sqrt(0.5 * (a.var() + b.var())) + 1e-9
        v.append(abs(a.mean() - b.mean()) / s)
    return float(np.max(v))


def mr_violation_labels(y, A):
    """MR on LABELS: positive rate should not depend on A beyond the real effect."""
    if len(np.unique(A)) < 2:
        return 0.0
    return float(abs(y[A == 0].mean() - y[A == 1].mean()))


def mr_violation_model(clf, X, A):
    """MR on the MODEL: flipping A (where it is visible) should not flip output."""
    p = clf.predict_proba(X)[:, 1]
    return float(abs(p[A == 0].mean() - p[A == 1].mean()))


def mr_model_excess(clf, X, y, A):
    """
    MODEL-STAGE RELATION (the fix for the 4/12 failure).

    A model-stage bug leaves the DATA unchanged by construction, so every
    data-level MR is structurally blind to it. The discriminating question is
    not "is the output disparate?" -- disparity may be inherited from upstream --
    but:

        is this model MORE disparate than a simple reference model fitted to
        EXACTLY the same data?

    Excess disparity over the reference isolates fault introduced by the model
    itself from fault inherited from the pipeline.
    """
    ref = LogisticRegression(max_iter=2000).fit(X, y)
    pr = ref.predict_proba(X)[:, 1]
    pc = clf.predict_proba(X)[:, 1]
    d_ref = abs(pr[A == 0].mean() - pr[A == 1].mean())
    d_clf = abs(pc[A == 0].mean() - pc[A == 1].mean())
    return float(max(d_clf - d_ref, 0.0))


def profile(bug_at, baseline=None, n=4000, seed=None):
    clf, inter, _ = run_pipeline(bug_at, n, seed)
    prof = {}
    for s in STAGES:
        X, y, A = inter[s]
        rep = mr_violation_representation(s, X, A)
        lab = mr_violation_labels(y, A)
        prof[s] = {"representation": rep, "label": lab}
    Xf, yf, Af = inter["model"]
    prof["model"]["prediction"] = mr_violation_model(clf, Xf, Af)
    prof["model"]["excess"] = mr_model_excess(clf, Xf, yf, Af)
    return prof


def localise(prof, base, noise=None):
    """
    Blame the stage with the largest JUMP in MR violation above baseline.
    This is the contribution: a delta-based attribution, not a global score.

    `noise` is a per-stage noise floor calibrated from repeated BUG-FREE runs.
    A data-stage jump below its own noise floor is not evidence of anything --
    without this, run-to-run variance in an early stage out-shouts a genuine
    model-stage bug (which leaves the data untouched by construction).
    """
    scores = {}
    prev_rep = 0.0
    prev_lab = 0.0
    for s in STAGES:
        d_rep = (prof[s]["representation"] - base[s]["representation"])
        d_lab = (prof[s]["label"] - base[s]["label"])
        jump = max(d_rep - prev_rep, 0) + 3.0 * max(d_lab - prev_lab, 0)
        if noise is not None:
            jump = 0.0 if jump < noise.get(s, 0.0) else jump
        if s == "model":
            jump += 4.0 * max(prof[s].get("prediction", 0) - base[s].get("prediction", 0), 0)
            # excess-over-reference is the model-specific signal
            jump += 12.0 * max(prof[s].get("excess", 0) - base[s].get("excess", 0), 0)
        scores[s] = float(jump)
        prev_rep = max(d_rep, prev_rep)
        prev_lab = max(d_lab, prev_lab)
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
    print("=" * 76)
    print("Metamorphic Fault Localisation for Fairness Bugs")
    print("=" * 76)

    print("\n[1/3] Baseline profile (no injected bug) ...")
    base_runs = [profile(None) for _ in range(5)]
    base = {s: {k: float(np.mean([b[s][k] for b in base_runs]))
                for k in base_runs[0][s]} for s in STAGES}
    for s in STAGES:
        print(f"      {s:>10}  rep={base[s]['representation']:.4f}  "
              f"lab={base[s]['label']:.4f}")

    print("")
    print("[1b] Calibrating per-stage noise floor from bug-free runs ...")
    cal = [localise(profile(None), base) for _ in range(14)]
    noise = {st: float(np.percentile([c[st] for c in cal], 95)) for st in STAGES}
    for st in STAGES:
        print("      {:>10}  noise floor (95th pct) = {:.4f}".format(st, noise[st]))

    print("\n[2/3] Injecting one bug at a time and localising ...")
    TRIALS = 12
    COLS = list(STAGES) + ["none"]
    confusion = {g: {p: 0 for p in COLS} for g in STAGES}
    for guilty in STAGES:
        for k in range(TRIALS):
            sd = 1000 + k                       # same seed for both runs
            prof = profile(guilty, seed=sd)
            paired_base = profile(None, seed=sd)   # identical randomness, no bug
            scores = localise(prof, paired_base, noise)
            pred = blamed_stage(scores)
            confusion[guilty][pred or "none"] += 1

    print("\n      Localisation confusion matrix (rows = true guilty stage)")
    print("      {:>10} ".format("") + "".join("{:>11}".format(p) for p in COLS))
    correct = 0
    for g in STAGES:
        row = "      {:>10} ".format(g)
        for p in COLS:
            row += "{:>11d}".format(confusion[g][p])
        correct += confusion[g][g]
        print(row)
    acc = correct / (len(STAGES) * TRIALS)
    print(f"\n      Localisation accuracy: {acc:.3f}  "
          f"(random guess = {1/len(STAGES):.3f})")

    print("\n[3/3] Writing results and figure ...")
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump({"baseline": base, "noise_floor": noise, "confusion": confusion,
                   "localisation_accuracy": acc}, f, indent=2)

    # the "none" column is the localiser declining to blame anyone; it has to
    # be shown, otherwise a silent tie-break reads as a correct localisation
    mat = np.array([[confusion[g][p] for p in COLS] for g in STAGES], float)
    mat = mat / mat.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(COLS)))
    ax.set_xticklabels([c if c != "none" else "not localised" for c in COLS],
                       rotation=30, ha="right")
    ax.set_yticks(range(len(STAGES)))
    ax.set_yticklabels(STAGES)
    ax.set_xlabel("localised (predicted) stage")
    ax.set_ylabel("true buggy stage")
    ax.set_title(f"Fairness-bug localisation (acc={acc:.2f})")
    for i in range(len(STAGES)):
        for j in range(len(COLS)):
            ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center",
                    color="white" if mat[i, j] > 0.5 else "black", fontsize=9)
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "figure_localisation.png"), dpi=140)
    print("\nDone. Wrote results.json and figure_localisation.png")


if __name__ == "__main__":
    main()
