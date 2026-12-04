"""Test-set versions of the Q1 leakage analyses (leakage sources, timing check, light winning-trick stacking).

extras.py and winner_light.py report these on the validation set. The report and slides quote TEST-set
numbers, so this script refits the same models on the training rows only and scores the test rows once.
Writes (results/analysis): extras_C_leakage_sources_test.csv, extras_C_timing_check_test.csv, q1_winning_trick_light_test.csv
Writes (results/figures):  fig4_leakage_sources_test.png, fig6_leakage_timing_test.png
Needs: data/cleaned_data.csv, data/model_inputs.csv, results/split_ids.csv (run data.ipynb first).
"""
import os, re, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier as HGBC, HistGradientBoostingRegressor as HGBR
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss

warnings.filterwarnings("ignore")
SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "results", "analysis"); FIG = os.path.join(ROOT, "results", "figures")
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)

GROUPS = {
    "employment": ["Percent_Days_Employed", "Jobs_Per_Year", "Employment_Exempt"],
    "drug tests": ["Avg_Days_per_DrugTest", "DrugTests_THC_Positive", "DrugTests_Cocaine_Positive",
                   "DrugTests_Meth_Positive", "DrugTests_Other_Positive"],
    "violations": ["Violations_ElectronicMonitoring", "Violations_Instruction", "Violations_FailToReport",
                   "Violations_MoveWithoutPermission"],
    "programs / residence / delinquency": ["Program_Attendances", "Program_UnexcusedAbsences",
                                           "Residence_Changes", "Delinquency_Reports"],
}
LEAKAGE = sum(GROUPS.values(), [])

clean = pd.read_csv(os.path.join(ROOT, "data", "cleaned_data.csv"))
X_all = pd.read_csv(os.path.join(ROOT, "data", "model_inputs.csv"))
split = pd.read_csv(os.path.join(ROOT, "results", "split_ids.csv")).set_index("ID")["split"]
sp = clean["ID"].map(split).values
y = clean["Recidivism_Arrest_Year1"].astype(int).values
tr, te = sp == "train", sp == "test"
def cols_of(base): return [c for c in X_all if re.sub(r"__missing$", "", c) in base]
leak_cols = cols_of(LEAKAGE)
X_free = X_all.drop(columns=leak_cols)

HG = lambda: HGBC(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=SEED)
LR = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=3000, random_state=SEED))
yt = y[te]
BI = np.random.default_rng(0).integers(0, te.sum(), (1000, te.sum()))

# 1. leakage sources on the test set
def run(X):
    p = HG().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    b = [roc_auc_score(yt[i], p[i]) for i in BI]
    return roc_auc_score(yt, p), np.percentile(b, 2.5), np.percentile(b, 97.5)
rows = []; base = run(X_free); rows.append(("release-time only",) + base)
for n, g in GROUPS.items(): rows.append((f"+ {n} only",) + run(pd.concat([X_free, X_all[cols_of(g)]], axis=1)))
rows.append(("all four groups",) + run(X_all))
for n, g in GROUPS.items(): rows.append((f"all groups EXCEPT {n}",) + run(X_all.drop(columns=cols_of(g))))
src = pd.DataFrame(rows, columns=["Setup", "AUC_test", "AUC_lo", "AUC_hi"]); src["gain_vs_release_time"] = src.AUC_test - base[0]
src.to_csv(os.path.join(OUT, "extras_C_leakage_sources_test.csv"), index=False); print(src.round(4).to_string(index=False))

# 2. timing check on the test rows
y1, y2, y3 = (clean[f"Recidivism_Arrest_Year{k}"].astype(int).values for k in (1, 2, 3))
def solo(v, target, keep):
    v = pd.Series(v)[keep]; v = v.fillna(v.median()).values
    a = roc_auc_score(target[keep], v); return max(a, 1 - a)
rows = []
for c in ["Percent_Days_Employed", "Jobs_Per_Year", "Program_Attendances", "Avg_Days_per_DrugTest"]:
    v = X_all[c].values
    rows.append(dict(Variable=c, AUC_for_Year1_all=solo(v, y1, te),
                     AUC_for_Year2_among_not_arrested_Y1=solo(v, y2, te & (y1 == 0)),
                     AUC_for_Year3_among_not_arrested_Y1_Y2=solo(v, y3, te & (y1 == 0) & (y2 == 0)),
                     mean_if_arrested_Y1=np.nanmean(v[te & (y1 == 1)]), mean_if_not_arrested_Y1=np.nanmean(v[te & (y1 == 0)])))
tim = pd.DataFrame(rows); tim.to_csv(os.path.join(OUT, "extras_C_timing_check_test.csv"), index=False); print(tim.round(4).to_string(index=False))

# 3. light winning-trick stacking, test set (layer 1 fitted on train only; out-of-fold for train rows)
Xtr, Xte = X_free[tr].reset_index(drop=True), X_free[te].reset_index(drop=True)
targets = [(c, "clf", clean[c].astype(float).values) for c in ["Recidivism_Arrest_Year2", "Recidivism_Arrest_Year3", "Recidivism_Within_3years"]]
for c in leak_cols:
    v = X_all[c].values.astype(float)
    if c.endswith("__missing"): targets.append((c, "clf", v))
    else: targets.append((c, "clf" if set(np.unique(v[~np.isnan(v)])) <= {0.0, 1.0} else "reg", v))
def fp(kind, Xa, ya, Xb):
    ok = ~np.isnan(ya)
    if kind == "clf":
        if len(np.unique(ya[ok])) < 2: return np.full(len(Xb), ya[ok].mean())
        return HGBC(max_iter=120, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0, random_state=SEED).fit(Xa[ok], ya[ok].astype(int)).predict_proba(Xb)[:, 1]
    return HGBR(max_iter=120, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0, random_state=SEED).fit(Xa[ok], ya[ok]).predict(Xb)
kf = KFold(5, shuffle=True, random_state=SEED)
Ltr, Lte = pd.DataFrame(index=range(len(Xtr))), pd.DataFrame(index=range(len(Xte)))
for name, kind, vec in targets:
    vt = vec[tr]; oof = np.zeros(len(Xtr))
    for a, b in kf.split(Xtr.values): oof[b] = fp(kind, Xtr.values[a], vt[a], Xtr.values[b])
    Ltr["L1_" + name] = oof; Lte["L1_" + name] = fp(kind, Xtr.values, vt, Xte.values)
Xtr_s, Xte_s = pd.concat([Xtr, Ltr], axis=1), pd.concat([Xte, Lte], axis=1)
rows = []
for name, mk in [("Logistic Regression", LR), ("HistGradientBoosting", HG)]:
    p0 = mk().fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]; p1 = mk().fit(Xtr_s, y[tr]).predict_proba(Xte_s)[:, 1]
    d = [roc_auc_score(yt[i], p1[i]) - roc_auc_score(yt[i], p0[i]) for i in BI]
    rows.append(dict(Model=name, AUC_release=roc_auc_score(yt, p0), AUC_trick=roc_auc_score(yt, p1), dAUC=roc_auc_score(yt, p1) - roc_auc_score(yt, p0),
                     dAUC_lo=np.percentile(d, 2.5), dAUC_hi=np.percentile(d, 97.5), Brier_release=brier_score_loss(yt, p0), Brier_trick=brier_score_loss(yt, p1)))
trk = pd.DataFrame(rows); trk.to_csv(os.path.join(OUT, "q1_winning_trick_light_test.csv"), index=False); print(trk.round(4).to_string(index=False))

# 4. figures for the report and slides
INK, MUT, GRID, BLUE, ORG, GRN = "#1a1a1a", "#666666", "#e6e6e6", "#247de0", "#f47530", "#00b894"
def style(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUT); ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True)
g = sorted([(k[2:-5], r.gain_vs_release_time) for k, r in src.set_index("Setup").iterrows() if k.startswith("+ ")], key=lambda x: x[1])
fig, ax = plt.subplots(figsize=(6.6, 3.2), dpi=200); style(ax); ax.grid(axis="y", visible=False)
ax.barh([a for a, _ in g], [b for _, b in g], color=[ORG if a == "employment" else BLUE for a, _ in g], height=.55)
for i, (a, b) in enumerate(g): ax.text(b + .003, i, f"+{b:.3f}", va="center", color=INK, fontsize=9)
ax.set_xlim(0, .16); ax.set_title("Employment variables drive most of the leakage", loc="left", color=INK, fontsize=11)
ax.set_xlabel(f"Gain in test AUC over release-time features ({base[0]:.3f})", color=MUT, fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig4_leakage_sources_test.png")); plt.close()
t = tim.set_index("Variable")
fig, ax = plt.subplots(figsize=(6, 3.8), dpi=200); style(ax)
for v, c, l in [("Percent_Days_Employed", BLUE, "Percent Days Employed"), ("Jobs_Per_Year", ORG, "Jobs Per Year"), ("Program_Attendances", GRN, "Program Attendances")]:
    ax.plot([0, 1, 2], t.loc[v, ["AUC_for_Year1_all", "AUC_for_Year2_among_not_arrested_Y1", "AUC_for_Year3_among_not_arrested_Y1_Y2"]].values, marker="o", color=c, lw=2, label=l, mec="white")
ax.axhline(.5, color=MUT, ls="--", lw=1); ax.set_ylim(.48, .72); ax.set_xlim(-.3, 2.4)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["Year 1\n(everyone)", "Year 2\n(not arrested Y1)", "Year 3\n(not arrested Y1, Y2)"], fontsize=8)
ax.set_ylabel("Test AUC of the single variable", color=MUT, fontsize=9)
ax.set_title("Their signal fades after Year 1", loc="left", color=INK, fontsize=11); ax.legend(frameon=False, fontsize=8.5, loc="upper right")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig6_leakage_timing_test.png")); plt.close()
print("done")
