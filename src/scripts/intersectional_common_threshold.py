"""Intersectional error rates at ONE common cutoff (flag the top ~30% by score).

intersectional.py picks each model's cutoff by maximizing validation F1, so the two models flag
different shares of people and their error rates are not directly comparable. This script reads the
validation predictions that intersectional.py saved and recomputes the group error rates with the
same cutoff rule used everywhere else in the project (analysis.py): flag the top share of people
equal to the overall re-arrest rate, same cutoff for everyone.

Run from the project folder, after intersectional.py:
    python src/scripts/intersectional_common_threshold.py
Output: results/analysis/intersectional_group_metrics_common_threshold.csv
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
A = os.path.join(ROOT, "results", "analysis")
pred_path = os.path.join(A, "intersectional_validation_predictions.csv")
if not os.path.exists(pred_path):
    raise FileNotFoundError("Run src/scripts/intersectional.py first: " + pred_path)

d = pd.read_csv(pred_path)
y = d["Actual"].to_numpy()
N_BOOT, SEED, MIN_N = 1000, 42, 300
rng = np.random.default_rng(SEED)


def rates(yy, ff):
    neg, pos = (yy == 0).sum(), (yy == 1).sum()
    fpr = (ff & (yy == 0)).sum() / neg if neg else np.nan
    fnr = (~ff & (yy == 1)).sum() / pos if pos else np.nan
    return fpr, fnr


rows = []
for model, col in [("Logistic Regression", "LR_Probability"), ("HistGradientBoosting", "GB_Probability")]:
    p = d[col].to_numpy()
    thr = np.quantile(p, 1 - y.mean())          # flag the top ~30% overall
    flag = p >= thr
    for grouping in ["Race_Gender", "Age_Group"]:
        for g, idx in d.groupby(grouping).indices.items():
            yy, ff = y[idx], flag[idx]
            fpr, fnr = rates(yy, ff)
            boots = []
            for _ in range(N_BOOT):                 # resample within the group
                b = rng.integers(0, len(idx), len(idx))
                boots.append(rates(yy[b], ff[b]))
            boots = np.array(boots)
            rows.append(dict(
                Grouping=grouping, Group=g, Model=model, Group_Size=len(idx),
                Base_Rate=yy.mean(), Cutoff=thr, Flag_Rate=ff.mean(), FPR=fpr, FNR=fnr,
                FPR_CI_Lower=np.nanpercentile(boots[:, 0], 2.5), FPR_CI_Upper=np.nanpercentile(boots[:, 0], 97.5),
                FNR_CI_Lower=np.nanpercentile(boots[:, 1], 2.5), FNR_CI_Upper=np.nanpercentile(boots[:, 1], 97.5),
                Small_Group_Flag=len(idx) < MIN_N))

out = pd.DataFrame(rows)
out.to_csv(os.path.join(A, "intersectional_group_metrics_common_threshold.csv"), index=False)
pd.set_option("display.width", 200)
print(out[["Grouping", "Group", "Model", "Group_Size", "Flag_Rate", "FPR", "FNR"]].round(3).to_string(index=False))
