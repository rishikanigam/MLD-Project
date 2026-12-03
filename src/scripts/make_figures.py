import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
A = os.path.join(ROOT, "results", "analysis"); F = os.path.join(ROOT, "results", "figures")
os.makedirs(F, exist_ok=True)
BLUE, ORANGE, INK, MUTE, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTE, "xtick.color": MUTE,
                     "ytick.color": MUTE, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "figure.dpi": 100})
def first_existing(*names):
    for n in names:
        if os.path.exists(os.path.join(A, n)): return os.path.join(A, n)
    raise FileNotFoundError(f"none of {names} in {A}; run src/fixes.py first")
test = pd.read_csv(first_existing("q3_fixes_test_FINAL_with_boosters.csv", "q3_fixes_test_FINAL.csv"))
c = pd.read_csv(os.path.join(ROOT, "data", "cleaned_data.csv"))
sp = c["ID"].map(pd.read_csv(os.path.join(ROOT, "results/split_ids.csv")).set_index("ID")["split"])
g = c["Race"] + "_" + c["Gender"]; y = c["Recidivism_Arrest_Year1"].astype(int)
rate = y[sp == "train"].groupby(g[sp == "train"]).mean()
naive_auc = roc_auc_score(y[sp == "test"], g[sp == "test"].map(rate))
base = test[test.Method == "baseline + global threshold"]
fig, ax = plt.subplots(figsize=(7.4, 3.8)); w = .36
models = [m for m in ["Logistic Regression", "HistGradientBoosting", "XGBoost", "CatBoost"] if m in set(base.Model)]
for i, (fs, col) in enumerate([("release-time only", BLUE), ("all features (leaky)", ORANGE)]):
    v = [base[(base.Model == m) & (base.Features == fs)].AUC.iloc[0] for m in models]
    b = ax.bar(np.arange(len(models)) + (i - .5) * w, v, w - .03, color=col, label=fs)
    for r, val in zip(b, v): ax.text(r.get_x() + r.get_width() / 2, val + .008, f"{val:.3f}", ha="center", fontsize=9)
ax.axhline(naive_auc, ls="--", c=MUTE, lw=1, label=f"group-average baseline ({naive_auc:.2f})")
ax.set_xticks(range(len(models))); ax.set_xticklabels([m.replace("HistGradientBoosting", "Hist. grad. boosting").replace("Logistic Regression", "Logistic reg.") for m in models]); ax.set_ylim(.5, .99); ax.set_ylabel("Test ROC-AUC")
ax.set_title("Supervision-period variables lift AUC by 0.11-0.18", loc="left", fontsize=11)
ax.legend(frameon=False, loc="upper center", ncol=3, fontsize=8); plt.tight_layout(); plt.savefig(os.path.join(F, "fig1_leakage_auc.png"), dpi=200); plt.close()
panels = [("release-time only", "Logistic Regression", "baseline + global threshold", "Release-time features\n(logistic regression)"),
          ("all features (leaky)", "HistGradientBoosting", "baseline + global threshold", "All features (leaky)\none global threshold"),
          ("all features (leaky)", "HistGradientBoosting", "baseline + equal-FPR thresholds", "All features (leaky)\nequal-FPR thresholds")]
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.8), sharey=True)
for ax, (fs, m, me, t) in zip(axs, panels):
    r = test[(test.Features == fs) & (test.Model == m) & (test.Method == me)].iloc[0]
    for j, (grp, col) in enumerate([("BLACK", BLUE), ("WHITE", ORANGE)]):
        vals = [r[f"FPR_{grp}"], r[f"FNR_{grp}"]]
        bars = ax.bar(np.arange(2) + (j - .5) * .36, vals, .33, color=col, label=grp.title())
        for b_, v in zip(bars, vals): ax.text(b_.get_x() + b_.get_width() / 2, v + .01, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(range(2)); ax.set_xticklabels(["False-positive\nrate", "False-negative\nrate"]); ax.set_title(t, fontsize=10, loc="left")
    ax.set_ylim(0, .65)
axs[0].set_ylabel("Rate (test set)"); axs[0].legend(frameon=False, title=None, loc="upper left")
plt.tight_layout(); plt.savefig(os.path.join(F, "fig2_error_rates_by_race.png"), dpi=200); plt.close()
cal = pd.read_csv(first_existing("q3_calibration_by_race_test_with_boosters.csv", "q3_calibration_by_race_test.csv"))
fig, ax = plt.subplots(figsize=(4.6, 4.2)); ax.plot([0, .6], [0, .6], c=MUTE, lw=1, ls="--")
for grp, col in [("BLACK", BLUE), ("WHITE", ORANGE)]:
    d = cal[cal.race == grp]; ax.plot(d.mean_pred, d.observed, "-o", c=col, lw=2, ms=6, mec="white", mew=1.5, label=grp.title())
ax.set_xlabel("Mean predicted risk (quintile)"); ax.set_ylabel("Observed re-arrest rate"); ax.set_xlim(0, .6); ax.set_ylim(0, .6)
ax.set_title("Calibration is similar for both races", loc="left", fontsize=11); ax.legend(frameon=False, loc="upper left")
plt.tight_layout(); plt.savefig(os.path.join(F, "fig3_calibration_by_race.png"), dpi=200); plt.close()
print("naive test AUC", round(naive_auc, 3))
ex = lambda n: pd.read_csv(os.path.join(A, n))
C = ex("extras_C_leakage_sources.csv"); C = C[C.Setup.str.startswith("+")].copy()
C["label"] = C.Setup.str.replace("+ ", "", regex=False).str.replace(" only", "", regex=False)
C = C.sort_values("gain_vs_release_time")
fig, ax = plt.subplots(figsize=(6.6, 3.2))
b = ax.barh(C.label, C.gain_vs_release_time, color=[ORANGE if l == "employment" else BLUE for l in C.label], height=.55)
for r, v in zip(b, C.gain_vs_release_time): ax.text(v + .003, r.get_y() + r.get_height() / 2, f"+{v:.3f}", va="center", fontsize=9)
ax.set_xlim(0, .15); ax.set_xlabel("Gain in validation AUC over release-time features (0.711)"); ax.grid(axis="y", visible=False)
ax.set_title("Employment variables drive most of the leakage", loc="left", fontsize=11)
plt.tight_layout(); plt.savefig(os.path.join(F, "fig4_leakage_sources.png"), dpi=200); plt.close()
B = ex("extras_B_simple_vs_complex.csv"); B = B[~B.Model.str.startswith("Decision")].iloc[::-1]
lab = {"Logistic reg, 3 features": "Logistic reg, 3 features", "Logistic reg, 6 features": "Logistic reg, 6 features",
       "Logistic reg, 10 features": "Logistic reg, 10 features",
       "Logistic reg, all release-time features": "Logistic reg, 68 features",
       "Gradient boosting, all release-time features": "Gradient boosting, 68 features"}
fig, ax = plt.subplots(figsize=(6.6, 3.2)); yy = np.arange(len(B))
ax.errorbar(B.Test_AUC, yy, xerr=[B.Test_AUC - B.Test_AUC_lo, B.Test_AUC_hi - B.Test_AUC], fmt="o", c=BLUE, ms=7, mec="white", mew=1.5, lw=2, capsize=3)
for yv_, v, hi in zip(yy, B.Test_AUC, B.Test_AUC_hi): ax.text(hi + .002, yv_, f"{v:.3f}", va="center", fontsize=9)
ax.set_yticks(yy); ax.set_yticklabels([lab[m] for m in B.Model]); ax.grid(axis="y", visible=False)
ax.set_xlabel("Test ROC-AUC (95% bootstrap CI)"); ax.set_xlim(.64, .73)
ax.set_title("Three features get most of the way there", loc="left", fontsize=11)
plt.tight_layout(); plt.savefig(os.path.join(F, "fig5_simple_vs_complex.png"), dpi=200); plt.close()
T = ex("extras_C_timing_check.csv"); T = T[T.Variable.isin(["Percent_Days_Employed", "Jobs_Per_Year", "Program_Attendances"])]
fig, ax = plt.subplots(figsize=(6.0, 3.8)); xs = ["Year 1\n(everyone)", "Year 2\n(not arrested Y1)", "Year 3\n(not arrested Y1, Y2)"]
cols = {"Percent_Days_Employed": BLUE, "Jobs_Per_Year": ORANGE, "Program_Attendances": "#00b894"}
for _, r in T.iterrows():
    v = [r.AUC_for_Year1_all, r.AUC_for_Year2_among_not_arrested_Y1, r.AUC_for_Year3_among_not_arrested_Y1_Y2]
    ax.plot(xs, v, "-o", c=cols[r.Variable], lw=2, ms=6, mec="white", mew=1.5, label=r.Variable.replace("_", " "))
ax.axhline(.5, ls="--", c=MUTE, lw=1); ax.set_ylim(.48, .72); ax.set_ylabel("AUC of the single variable")
ax.set_title("Their signal fades after Year 1", loc="left", fontsize=11); ax.legend(frameon=False, loc="upper right")
plt.tight_layout(); plt.savefig(os.path.join(F, "fig6_leakage_timing.png"), dpi=200); plt.close()
G = ex("extras_A_gap_confidence_intervals_test.csv").iloc[::-1]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, (k, t) in zip(axs, [("FPR", "False-positive-rate gap"), ("FNR", "False-negative-rate gap")]):
    yy = np.arange(len(G)); v = G[f"{k}_gap_BminusW"].values
    ax.errorbar(v, yy, xerr=[v - G[f"{k}_lo"].values, G[f"{k}_hi"].values - v], fmt="o", c=BLUE, ms=7, mec="white", mew=1.5, lw=2, capsize=3)
    ax.axvline(0, c=MUTE, lw=1, ls="--"); ax.set_title(t + " (Black minus White)", loc="left", fontsize=10); ax.grid(axis="y", visible=False)
    ax.set_xlim(-.16, .16)
axs[0].set_yticks(yy); axs[0].set_yticklabels(G.Setup.str.replace(" | ", "\n", regex=False).str.replace("\n", ", ", n=1), fontsize=8)
axs[0].set_yticklabels([s.replace(" | ", ", ") for s in G.Setup], fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(F, "fig7_gap_confidence_intervals.png"), dpi=200); plt.close()
S = ex("test_seven_models.csv").sort_values("Test_ROC_AUC")
fig, ax = plt.subplots(figsize=(6.8, 3.9)); yy = np.arange(len(S))
ax.errorbar(S.Test_ROC_AUC, yy, xerr=[S.Test_ROC_AUC - S.Test_AUC_lo, S.Test_AUC_hi - S.Test_ROC_AUC], fmt="o", c=BLUE,
            ms=7, mec="white", mew=1.5, lw=2, capsize=3, label="Test (95% CI)")
ax.plot(S.Val_ROC_AUC, yy, "D", c=ORANGE, ms=6, mec="white", mew=1, label="Validation")
ax.set_yticks(yy); ax.set_yticklabels(S.Model); ax.grid(axis="y", visible=False)
ax.set_xlabel("ROC-AUC"); ax.set_xlim(.65, .73); ax.legend(frameon=False, loc="lower right", fontsize=8)
ax.set_title("All seven models are within about 0.015 AUC on the test set", loc="left", fontsize=11)
plt.tight_layout(); plt.savefig(os.path.join(F, "fig8_seven_models_test.png"), dpi=200); plt.close()
