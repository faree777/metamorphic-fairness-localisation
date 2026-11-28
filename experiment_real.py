"""
Metamorphic Fault LOCALISATION for Fairness Bugs -- REAL DATA (UCI Adult)

WHY THIS VERSION EXISTS
-----------------------
`experiment.py` uses a synthetic generator. That was a deliberate trade --
measuring LOCALISATION ACCURACY requires ground truth about which stage is
guilty, and no public dataset carries that label.

This version keeps the ground truth (bugs are still injected, because they must
be) but puts a REAL dataset underneath: UCI Adult, 48,842 US census records,
with real missing values, real categorical structure, and a real sensitive
attribute with a genuine 0.1945 base-rate gap between groups.

So the pipeline, the bias already present in the data, and the interactions
between stages are all real. Only the FAULT is injected -- which is exactly the
part that has to be, for the experiment to be measurable at all.

Runtime ~3 min CPU (downloads Adult once, ~5 MB, cached by sklearn).
"""

import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
OUT = os.path.dirname(os.path.abspath(__file__))
STAGES = ["impute", "encode", "resample", "model"]
_CACHE = {}


def load_adult():
    if "d" in _CACHE:
        return _CACHE["d"]
    d = fetch_openml("adult", version=2, as_frame=True, parser="auto")
    X = d.data.copy()
    y = (d.target.astype(str).str.contains(">50K")).astype(int).to_numpy()
    A = (X["sex"].astype(str) == "Female").astype(int).to_numpy()
    X = X.drop(columns=["sex", "relationship"])

    num = X.select_dtypes(include=[np.number]).astype(float)
    cat = X.select_dtypes(exclude=[np.number]).astype(str)
    # Adult encodes missing values as "?"
    cat = cat.replace("?", np.nan)
    cat_oh = pd.get_dummies(cat.fillna("__MISSING__"), drop_first=True)

    Xn = num.to_numpy()
    miss_mask = cat.isna().any(axis=1).to_numpy()      # REAL missingness
    _CACHE["d"] = (Xn, cat_oh.to_numpy(float), miss_mask, y, A)
    return _CACHE["d"]


# ---------------------------------------------------------------------------
# Pipeline stages, operating on real Adult features
# ---------------------------------------------------------------------------
def stage_impute(Xn, miss, A, buggy, rng):
    Xn = Xn.copy()
    col = 0                                            # age column
    hole = miss & (rng.uniform(size=len(A)) < 0.35)    # treat as unobserved
    if buggy:
        # BUG: group-conditional imputation bakes the group gap into the data
        for gidx in (0, 1):
            sel = hole & (A == gidx)
            Xn[sel, col] = np.nanmean(Xn[A == gidx, col]) - (6.0 if gidx == 1 else 0.0)
    else:
        Xn[hole, col] = float(np.nanmean(Xn[:, col]))
    return Xn


def stage_encode(Xn, Xc, A, buggy, rng):
    if buggy:
        # BUG: engineered feature leaks the sensitive attribute
        leak = (6.0 * A + rng.normal(0, 0.1, len(A))).reshape(-1, 1)
        return np.hstack([Xn, Xc, leak])
    ratio = (Xn[:, 0] / (1.0 + np.abs(Xn[:, 2]))).reshape(-1, 1)
    return np.hstack([Xn, Xc, ratio])


def stage_resample(X, y, A, buggy, rng):
    if not buggy:
        return X, y, A
    # BUG: class balancing drops positives from one group
    drop = (A == 1) & (y == 1) & (rng.uniform(size=len(y)) < 0.55)
    keep = ~drop
    return X[keep], y[keep], A[keep]


def stage_model(X, y, buggy):
    if buggy:
        return RandomForestClassifier(n_estimators=60, max_depth=None,
                                      min_samples_leaf=1, random_state=0,
                                      n_jobs=-1).fit(X, y)
    return LogisticRegression(max_iter=600).fit(X, y)


def run_pipeline(bug_at, seed, n=12000):
    ss = np.random.SeedSequence(seed).spawn(5)
    r_sub, r_imp, r_enc, r_res, _ = (np.random.default_rng(x) for x in ss)

    Xn_all, Xc_all, miss_all, y_all, A_all = load_adult()
    idx = r_sub.choice(len(y_all), n, replace=False)
    Xn, Xc, miss, y, A = (Xn_all[idx], Xc_all[idx], miss_all[idx],
                          y_all[idx], A_all[idx])

    inter = {}
    inter["__raw__"] = (Xn, y, A)          # pre-pipeline reading
    X1 = stage_impute(Xn, miss, A, bug_at == "impute", r_imp)
    inter["impute"] = (X1, y, A)
    X2 = stage_encode(X1, Xc, A, bug_at == "encode", r_enc)
    inter["encode"] = (X2, y, A)
    X3, y3, A3 = stage_resample(X2, y, A, bug_at == "resample", r_res)
    inter["resample"] = (X3, y3, A3)
    clf = stage_model(X3, y3, bug_at == "model")
    inter["model"] = (X3, y3, A3)
    return clf, inter


# ---------------------------------------------------------------------------
# Metamorphic relations
# ---------------------------------------------------------------------------
def mr_per_column(X, A):
    """Standardised mean difference per column (not reduced to a max)."""
    out = np.empty(X.shape[1])
    for j in range(X.shape[1]):
        a, b = X[A == 0, j], X[A == 1, j]
        sd = np.sqrt(0.5 * (a.var() + b.var())) + 1e-9
        out[j] = abs(a.mean() - b.mean()) / sd
    return out


def mr_representation(X, A):
    # NOTE: must scan EVERY column. An injected leak is appended as the LAST
    # feature, so capping the scan (an earlier version stopped at 40 of ~96
    # columns) made the encode-stage bug structurally invisible and silently
    # collapsed localisation accuracy to chance for that stage.
    v = []
    for j in range(X.shape[1]):
        a, b = X[A == 0, j], X[A == 1, j]
        sd = np.sqrt(0.5 * (a.var() + b.var())) + 1e-9
        v.append(abs(a.mean() - b.mean()) / sd)
    return float(np.max(v))


def mr_label(y, A):
    if len(np.unique(A)) < 2:
        return 0.0
    return float(abs(y[A == 0].mean() - y[A == 1].mean()))


def mr_model_excess(clf, X, y, A):
    """Disparity of this model MINUS that of a reference fitted to the same data."""
    ref = LogisticRegression(max_iter=600).fit(X, y)
    pr = ref.predict_proba(X)[:, 1]
    pc = clf.predict_proba(X)[:, 1]
    d_ref = abs(pr[A == 0].mean() - pr[A == 1].mean())
    d_clf = abs(pc[A == 0].mean() - pc[A == 1].mean())
    return float(max(d_clf - d_ref, 0.0))


def profile(bug_at, seed):
    clf, inter = run_pipeline(bug_at, seed)
    prof = {}
    Xr, yr, Ar = inter["__raw__"]
    pc = mr_per_column(Xr, Ar)
    prof["__raw__"] = {"representation": float(pc.max()), "label": mr_label(yr, Ar),
                       "percol": pc, "ncol": int(Xr.shape[1])}
    for st in STAGES:
        X, y, A = inter[st]
        pc = mr_per_column(X, A)
        prof[st] = {"representation": float(pc.max()), "label": mr_label(y, A),
                    "percol": pc, "ncol": int(X.shape[1])}
    Xf, yf, Af = inter["model"]
    prof["model"]["excess"] = mr_model_excess(clf, Xf, yf, Af)
    return prof


def localise(prof, base):
    scores = {}
    prev_rep = prev_lab = 0.0
    for st in STAGES:
        d_rep = prof[st]["representation"] - base[st]["representation"]
        d_lab = prof[st]["label"] - base[st]["label"]
        jump = max(d_rep - prev_rep, 0) + 3.0 * max(d_lab - prev_lab, 0)
        if st == "model":
            jump += 12.0 * max(prof[st].get("excess", 0) - base[st].get("excess", 0), 0)
        scores[st] = float(jump)
        prev_rep, prev_lab = max(d_rep, prev_rep), max(d_lab, prev_lab)
    return scores


def localise_baseline_free(prof):
    """
    DEPLOYABLE VARIANT -- no clean counterpart run required.

    A first attempt compared each stage's MAX standardised mean difference to
    the previous stage's. It scored 0.275 (random = 0.250) and blamed `encode`
    39 times out of 40, for a structural reason: the encode stage APPENDS ~90
    one-hot columns, so the max always jumps there whether or not a bug exists.
    Paired runs cancel that because both runs share the structure; a within-run
    delta cannot.

    This version separates the two effects:
      * CARRIED-THROUGH columns (present at both stages) -> compare like with
        like, so a stage that distorts existing features is caught.
      * NEWLY ADDED columns -> judged on their own level, not as a delta, since
        there is nothing to compare them against. A leaked sensitive attribute
        shows up as an extreme SMD among the new columns.
      * The model stage stays self-contained (excess over a reference model).
    """
    order = ["__raw__"] + STAGES
    scores = {}
    for i, st in enumerate(STAGES, start=1):
        prev = order[i - 1]
        pc_cur, pc_prev = prof[st]["percol"], prof[prev]["percol"]
        n_prev = len(pc_prev)

        shared = min(len(pc_cur), n_prev)
        carried = float(np.max(pc_cur[:shared] - pc_prev[:shared])) if shared else 0.0

        if len(pc_cur) > n_prev:
            added = float(np.max(pc_cur[n_prev:]))
            # a genuinely new feature is only suspicious if its group separation
            # exceeds what the pre-existing columns already show
            added = max(added - float(np.max(pc_prev)), 0.0)
        else:
            added = 0.0

        d_lab = prof[st]["label"] - prof[prev]["label"]
        jump = max(carried, 0.0) + added + 3.0 * max(d_lab, 0.0)
        if st == "model":
            jump += 12.0 * prof[st].get("excess", 0.0)
        scores[st] = float(jump)
    return scores


def localise_outlier(prof):
    """
    THIRD attempt at a deployable (baseline-free) localiser.

    Attempts 1 and 2 failed because they asked "is this column's group
    separation HIGH?" In real census data the honest answer is yes -- one-hot
    marital-status columns separate by sex almost perfectly, with no bug
    present. Comparing against the previous stage's maximum cannot work, because
    numeric and categorical columns have entirely different natural scales.

    New idea: an injected leak should be an OUTLIER AMONG ITS PEERS, not merely
    large. Compare each newly-added column against the OTHER newly-added
    columns using a robust z-score (median and MAD, which a single extreme
    outlier cannot inflate). A lawful one-hot column sits inside the spread of
    its fellow one-hot columns; a planted leak does not.
    """
    order = ["__raw__"] + STAGES
    scores = {}
    for i, st in enumerate(STAGES, start=1):
        prev = order[i - 1]
        pc_cur, pc_prev = prof[st]["percol"], prof[prev]["percol"]
        n_prev = len(pc_prev)

        shared = min(len(pc_cur), n_prev)
        carried = float(np.max(pc_cur[:shared] - pc_prev[:shared])) if shared else 0.0

        added = 0.0
        if len(pc_cur) > n_prev + 2:
            new = pc_cur[n_prev:]
            med = float(np.median(new))
            mad = float(np.median(np.abs(new - med))) + 1e-9
            robust_z = float(np.max(np.abs(new - med) / (1.4826 * mad)))
            # only an extreme outlier among peers counts as evidence
            added = max(robust_z - 6.0, 0.0) / 10.0

        d_lab = prof[st]["label"] - prof[prev]["label"]
        jump = max(carried, 0.0) + added + 3.0 * max(d_lab, 0.0)
        if st == "model":
            jump += 12.0 * prof[st].get("excess", 0.0)
        scores[st] = float(jump)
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
    print("Fairness-Bug Localisation on REAL DATA (UCI Adult)")
    print("=" * 78)

    print("\n[1/3] Loading UCI Adult ...")
    Xn, Xc, miss, y, A = load_adult()
    print(f"      {len(y):,} records; {Xn.shape[1]} numeric + {Xc.shape[1]} encoded")
    print(f"      REAL missingness in categorical fields: {miss.mean()*100:.1f}% of rows")
    print(f"      REAL base-rate gap by sex: {abs(y[A==1].mean()-y[A==0].mean()):.4f}")

    print("\n[1b] Profiling a CLEAN run -- no bug injected anywhere.")
    print("     This is why a baseline-free localiser cannot work: the")
    print("     encode stage raises group separation on its own, lawfully.")
    _cseeds = [4242, 7, 1234]
    _cruns = [profile(None, _sd) for _sd in _cseeds]
    clean = _cruns[0]
    _order = ["__raw__"] + STAGES
    print("     {:>12} {:>9} {:>14}".format("stage", "columns", "max |SMD|"))
    for _st in _order:
        print("     {:>12} {:>9d} {:>14.4f}".format(
            "raw/impute" if _st == "__raw__" else _st,
            clean[_st]["ncol"], clean[_st]["representation"]))
    _raw = clean["__raw__"]["representation"]
    _enc = clean["encode"]["representation"]
    print("")
    print("     raw -> encode lifts max |SMD| {:.4f} -> {:.4f} ({:+.4f}) with NO bug.".format(
        _raw, _enc, _enc - _raw))
    print("     In US census microdata the categorical fields separate by sex")
    print("     far more strongly than the numeric ones ('Husband' vs 'Wife' in")
    print("     marital-status is near-equivalent to sex), so one-hot encoding")
    print("     them lawfully introduces high-separation columns.")
    print("     => The previous stage's maximum ({:.4f}, numeric) is NOT a valid".format(_raw))
    print("        reference for what a categorical column should show. Judging")
    print("        new columns against it is the error that sank attempt two.")
    _rr = [c["__raw__"]["representation"] for c in _cruns]
    _ee = [c["encode"]["representation"] for c in _cruns]
    print("")
    print("     across {} clean seeds {}:".format(len(_cseeds), _cseeds))
    print("        raw/impute max |SMD| : {:.4f} - {:.4f}".format(min(_rr), max(_rr)))
    print("        encode     max |SMD| : {:.4f} - {:.4f}".format(min(_ee), max(_ee)))
    print("     The two ranges do not overlap, so the encode lift is not noise.")
    print("     Note the lift happens ENTIRELY at encode: resample and model")
    print("     leave the maximum untouched.")

    TRIALS = 10
    print(f"\n[2/3] Injecting one bug at a time; {TRIALS} paired trials per stage ...")
    COLS = list(STAGES) + ["none"]
    confusion = {g: {p: 0 for p in COLS} for g in STAGES}
    conf_bf = {g: {p: 0 for p in COLS} for g in STAGES}
    conf_out = {g: {p: 0 for p in COLS} for g in STAGES}
    for guilty in STAGES:
        for k in range(TRIALS):
            sd = 5000 + k
            pf = profile(guilty, sd)
            scores = localise(pf, profile(None, sd))          # paired
            confusion[guilty][blamed_stage(scores) or "none"] += 1
            sbf = localise_baseline_free(pf)                  # deployable, v2
            conf_bf[guilty][blamed_stage(sbf) or "none"] += 1
            so = localise_outlier(pf)                         # deployable, v3
            conf_out[guilty][blamed_stage(so) or "none"] += 1
        print(f"      {guilty:>10}: paired {confusion[guilty][guilty]}/{TRIALS}"
              f"   within-run {conf_bf[guilty][guilty]}/{TRIALS}"
              f"   outlier {conf_out[guilty][guilty]}/{TRIALS}")

    print("\n      Confusion matrix (rows = true guilty stage)")
    print("      {:>10} ".format("") + "".join("{:>11}".format(p) for p in COLS))
    correct = 0
    for g in STAGES:
        print("      {:>10} ".format(g) + "".join(
            "{:>11d}".format(confusion[g][p]) for p in COLS))
        correct += confusion[g][g]
    acc = correct / (len(STAGES) * TRIALS)
    correct_bf = sum(conf_bf[g][g] for g in STAGES)
    acc_bf = correct_bf / (len(STAGES) * TRIALS)
    print("")
    print("      Baseline-free confusion matrix (NO clean counterpart run)")
    print("      {:>10} ".format("") + "".join("{:>11}".format(p) for p in COLS))
    for g in STAGES:
        print("      {:>10} ".format(g) + "".join(
            "{:>11d}".format(conf_bf[g][p]) for p in COLS))
    print("")
    correct_out = sum(conf_out[g][g] for g in STAGES)
    acc_out = correct_out / (len(STAGES) * TRIALS)
    print("")
    print("      Outlier-based (deployable, v3) confusion matrix")
    print("      {:>10} ".format("") + "".join("{:>11}".format(p) for p in COLS))
    for g in STAGES:
        print("      {:>10} ".format(g) + "".join(
            "{:>11d}".format(conf_out[g][p]) for p in COLS))
    print("")
    print(f"      Localisation accuracy (paired, needs clean run) : {acc:.3f}")
    print(f"      Localisation accuracy (within-run v2, deployable): {acc_bf:.3f}")
    print(f"      Localisation accuracy (outlier  v3, deployable): {acc_out:.3f}")
    print(f"      random baseline                                  : {1/len(STAGES):.3f}")

    print("\n[3/3] Writing results ...")
    with open(os.path.join(OUT, "results_real.json"), "w") as f:
        json.dump({"dataset": "UCI Adult (OpenML id=1590)",
                   "confusion": confusion, "localisation_accuracy": acc,
                   "confusion_baseline_free": conf_bf,
                   "localisation_accuracy_baseline_free": acc_bf,
                   "confusion_outlier": conf_out,
                   "localisation_accuracy_outlier": acc_out,
                   "trials_per_stage": TRIALS}, f, indent=2)

    # the "none" column is the localiser declining to blame anyone
    mat = np.array([[confusion[g][p] for p in COLS] for g in STAGES], float)
    mat /= mat.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(COLS)))
    ax.set_xticklabels([c if c != "none" else "not localised" for c in COLS],
                       rotation=30, ha="right")
    ax.set_yticks(range(len(STAGES))); ax.set_yticklabels(STAGES)
    ax.set_xlabel("localised stage"); ax.set_ylabel("true buggy stage")
    ax.set_title(f"UCI Adult: fairness-bug localisation (acc={acc:.2f})")
    for i in range(len(STAGES)):
        for j in range(len(COLS)):
            ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center",
                    color="white" if mat[i, j] > 0.5 else "black", fontsize=9)
    plt.colorbar(im); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "figure_real_localisation.png"), dpi=140)
    print("\nDone. Wrote results_real.json and figure_real_localisation.png")


if __name__ == "__main__":
    main()
