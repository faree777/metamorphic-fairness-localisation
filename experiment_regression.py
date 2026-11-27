"""
Does a Fairness Repair SURVIVE Routine Model Maintenance?
Fairness regression testing for the deployment pipeline.

WHY THIS AND NOT LOCALISATION
-----------------------------
Recent work already covers defect localisation and repair:
  * DICE  -- information-theoretic testing and debugging to discover and
             LOCALIZE fairness defects in DNNs (2025)
  * Attention Pruning -- fairness repair of language models (2025)
  * FairLint-DL -- IDE-native fairness debugging for deep learning (2026)
  * Fairness Testing through Extreme Value Theory (ICSE 2025)

So localisation is taken. But notice what all of these share: they treat the
repair as a ONE-TIME event. You find the defect, you fix it, you are done.

THE GAP
-------
Real models are not static. After a repair ships, the model gets:
  * FINE-TUNED on new data
  * QUANTISED for deployment
  * PRUNED to meet a latency budget
  * RETRAINED on a refreshed snapshot

Each is a routine, fairness-unaware maintenance operation. Nobody re-runs the
fairness repair afterwards, because the repair was "already done".

  Does the repair survive? Which operation breaks it? And can breakage be
  predicted cheaply enough to run in CI?

That is FAIRNESS REGRESSION TESTING, and it is a software-engineering question
rather than an ML one. It points where FairLint-DL points: tooling that runs
continuously inside a developer workflow, not a one-off audit.

Dataset: UCI Adult. Runtime ~3 min CPU.
"""

import json
import os
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
torch.manual_seed(0)
np.random.seed(0)
OUT = os.path.dirname(os.path.abspath(__file__))


def load_adult():
    d = fetch_openml("adult", version=2, as_frame=True, parser="auto")
    X = d.data.copy()
    y = (d.target.astype(str).str.contains(">50K")).astype(int).to_numpy()
    A = (X["sex"].astype(str) == "Female").astype(int).to_numpy()
    X = X.drop(columns=["sex", "relationship"])
    num = X.select_dtypes(include=[np.number]).fillna(0.0)
    cat = pd.get_dummies(X.select_dtypes(exclude=[np.number]).astype(str),
                         drop_first=True)
    M = np.hstack([num.to_numpy(float), cat.to_numpy(float)])
    return StandardScaler().fit_transform(M).astype(np.float32), y, A


class Net(nn.Module):
    def __init__(self, d, h=64):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, h), nn.ReLU(),
                               nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, x):
        return self.f(x).squeeze(-1)


def dp_gap(pred, A):
    if len(np.unique(A)) < 2:
        return 0.0
    return float(abs(pred[A == 0].mean() - pred[A == 1].mean()))


def acc(pred, y):
    return float((pred == y).mean())


def train(model, X, y, A, epochs=140, lr=3e-3, fair_w=0.0):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(X)
    yt = torch.tensor(y, dtype=torch.float32)
    At = torch.tensor(A, dtype=torch.float32)
    for _ in range(epochs):
        idx = torch.randint(0, len(Xt), (512,))
        xb, yb, ab = Xt[idx], yt[idx], At[idx]
        logit = model(xb)
        loss = bce(logit, yb)
        if fair_w > 0:
            p = torch.sigmoid(logit)
            m0, m1 = (ab == 0), (ab == 1)
            if m0.sum() > 2 and m1.sum() > 2:
                loss = loss + fair_w * (p[m0].mean() - p[m1].mean()).abs()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def predict(model, X, thr=0.5):
    return (torch.sigmoid(model(torch.tensor(X))).numpy() >= thr).astype(int)


# ---------------------------------------------------------------------------
# Routine, fairness-unaware maintenance operations
# ---------------------------------------------------------------------------
def op_finetune(model, X, y, A, steps=60):
    m = Net(X.shape[1]); m.load_state_dict(model.state_dict())
    return train(m, X, y, A, epochs=steps, lr=1e-3, fair_w=0.0)


def op_quantise(model, bits=8):
    m = Net(next(model.parameters()).shape[1] if False else 0) if False else None
    import copy
    m = copy.deepcopy(model)
    with torch.no_grad():
        for p in m.parameters():
            lo, hi = float(p.min()), float(p.max())
            scale = (hi - lo) / (2 ** bits - 1) if hi > lo else 1.0
            p.copy_(torch.round((p - lo) / scale) * scale + lo)
    return m


def op_prune(model, frac=0.3):
    import copy
    m = copy.deepcopy(model)
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() < 2:
                continue
            k = int(frac * p.numel())
            if k < 1:
                continue
            thr = torch.kthvalue(p.abs().flatten(), k).values
            p.mul_((p.abs() > thr).float())
    return m


def op_retrain(model, X, y, A):
    m = Net(X.shape[1])
    return train(m, X, y, A, epochs=140, fair_w=0.0)


# ---------------------------------------------------------------------------
# Cheap CI-time predictor of repair breakage
# ---------------------------------------------------------------------------
@torch.no_grad()
def group_logit_shift(before, after, X, A, n=4000):
    """
    CONTRIBUTION: a label-free, CI-cheap signal.

    Re-auditing fairness needs labels and a full evaluation pass. A CI check
    cannot afford that on every commit. This instead measures how much the
    model's mean LOGIT moved for each group, and takes the difference -- which
    needs no labels and one forward pass on a cached sample.

    If an operation shifts the two groups by different amounts, the calibration
    the repair depended on has moved.
    """
    idx = np.random.default_rng(0).choice(len(X), min(n, len(X)), replace=False)
    xb = torch.tensor(X[idx]); ab = A[idx]
    lb = before(xb).numpy(); la = after(xb).numpy()
    d = []
    for a in (0, 1):
        m = ab == a
        if m.sum() < 20:
            return 0.0
        d.append(float(la[m].mean() - lb[m].mean()))
    return float(abs(d[0] - d[1]))


def main():
    print("=" * 78)
    print("Does a fairness repair SURVIVE routine model maintenance?")
    print("=" * 78)

    X, y, A = load_adult()
    n = len(y)
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    tr, te = perm[: int(0.6 * n)], perm[int(0.6 * n):]
    Xtr, ytr, Atr = X[tr], y[tr], A[tr]
    Xte, yte, Ate = X[te], y[te], A[te]
    print(f"\n[1/4] UCI Adult: {n:,} records, {X.shape[1]} features")

    print("\n[2/4] Train a model, then REPAIR it (in-processing fairness term)")
    base = train(Net(X.shape[1]), Xtr, ytr, Atr, fair_w=0.0)
    p = predict(base, Xte)
    print(f"      unrepaired : acc {acc(p, yte):.4f}   DP gap {dp_gap(p, Ate):.4f}")

    repaired = train(Net(X.shape[1]), Xtr, ytr, Atr, fair_w=6.0)
    p = predict(repaired, Xte)
    base_dp = dp_gap(p, Ate)
    print(f"      REPAIRED   : acc {acc(p, yte):.4f}   DP gap {base_dp:.4f}")

    print("\n[3/4] Apply routine maintenance and re-measure the repair")
    ops = {
        "fine-tune (new data)": lambda m: op_finetune(m, Xtr, ytr, Atr),
        "quantise (8-bit)": lambda m: op_quantise(m, 8),
        "quantise (4-bit)": lambda m: op_quantise(m, 4),
        "prune 30%": lambda m: op_prune(m, 0.3),
        "prune 50%": lambda m: op_prune(m, 0.5),
        "retrain on refresh": lambda m: op_retrain(m, Xtr, ytr, Atr),
    }
    print("      {:>22} {:>10} {:>12} {:>14} {:>12}".format(
        "operation", "acc", "DP gap", "repair lost?", "CI signal"))
    rows = []
    for name, fn in ops.items():
        m2 = fn(repaired)
        p2 = predict(m2, Xte)
        dp2 = dp_gap(p2, Ate)
        lost = dp2 > base_dp * 2 + 0.01
        sig = group_logit_shift(repaired, m2, Xte, Ate)
        rows.append({"op": name, "acc": acc(p2, yte), "dp": dp2,
                     "dp_ratio": dp2 / max(base_dp, 1e-9),
                     "repair_lost": bool(lost), "ci_signal": sig})
        print("      {:>22} {:>10.4f} {:>12.4f} {:>14} {:>12.4f}".format(
            name, rows[-1]["acc"], dp2, "YES" if lost else "no", sig))

    broke = [r for r in rows if r["repair_lost"]]
    print(f"\n      {len(broke)}/{len(rows)} routine operations destroyed the repair")
    if broke:
        worst = max(broke, key=lambda r: r["dp"])
        print(f"      worst: '{worst['op']}' took DP gap "
              f"{base_dp:.4f} -> {worst['dp']:.4f} "
              f"({worst['dp_ratio']:.1f}x)")

    print("\n[4/4] Can the cheap CI signal predict breakage, without labels?")
    sigs_b = [r["ci_signal"] for r in rows if r["repair_lost"]]
    sigs_o = [r["ci_signal"] for r in rows if not r["repair_lost"]]
    if sigs_b and sigs_o:
        print(f"      mean signal when repair BROKE : {np.mean(sigs_b):.4f}")
        print(f"      mean signal when repair HELD  : {np.mean(sigs_o):.4f}")
        sep = min(sigs_b) > max(sigs_o)
        print(f"      perfectly separable by a threshold: {sep}")
        if sep:
            thr = (min(sigs_b) + max(sigs_o)) / 2
            print(f"      -> a CI check at signal > {thr:.4f} would have caught")
            print(f"         every break, using no labels and one forward pass")
    else:
        print("      not enough of both classes to assess separability")

    with open(os.path.join(OUT, "results_regression.json"), "w") as f:
        json.dump({"baseline_dp": base_dp, "operations": rows}, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    names = [r["op"] for r in rows]
    ax[0].bar(range(len(rows)), [r["dp"] for r in rows],
              color=["tab:red" if r["repair_lost"] else "tab:blue" for r in rows])
    ax[0].axhline(base_dp, ls="--", c="black", label=f"after repair ({base_dp:.3f})")
    ax[0].set_xticks(range(len(rows)))
    ax[0].set_xticklabels(names, rotation=30, ha="right", fontsize=7)
    ax[0].set_ylabel("DP gap after the operation")
    ax[0].set_title("Which maintenance breaks a fairness repair?")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3, axis="y")

    ax[1].scatter([r["ci_signal"] for r in rows], [r["dp"] for r in rows],
                  c=["tab:red" if r["repair_lost"] else "tab:blue" for r in rows],
                  s=70)
    for r in rows:
        ax[1].annotate(r["op"], (r["ci_signal"], r["dp"]), fontsize=6,
                       textcoords="offset points", xytext=(5, 4))
    ax[1].set_xlabel("label-free CI signal (group logit shift)")
    ax[1].set_ylabel("DP gap after operation")
    ax[1].set_title("Can CI predict the break without labels?")
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "figure_regression.png"), dpi=140)
    print("\nDone. Wrote results_regression.json and figure_regression.png")


if __name__ == "__main__":
    main()
