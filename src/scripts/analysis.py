import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

warnings.filterwarnings("ignore")
SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data")
SPLIT = os.path.join(ROOT, "results", "split_ids.csv")
OUT = os.path.join(ROOT, "results", "analysis")
os.makedirs(OUT, exist_ok=True)

LEAKAGE = [
    "Avg_Days_per_DrugTest", "DrugTests_THC_Positive", "DrugTests_Cocaine_Positive",
    "DrugTests_Meth_Positive", "DrugTests_Other_Positive",
    "Percent_Days_Employed", "Jobs_Per_Year", "Employment_Exempt",
    "Program_Attendances", "Program_UnexcusedAbsences", "Residence_Changes",
    "Delinquency_Reports",
    "Violations_ElectronicMonitoring", "Violations_Instruction",
    "Violations_FailToReport", "Violations_MoveWithoutPermission",
]

clean = pd.read_csv(os.path.join(DATA, "cleaned_data.csv"))
X_all = pd.read_csv(os.path.join(DATA, "model_inputs.csv"))
assert len(clean) == len(X_all)
split = pd.read_csv(SPLIT).set_index("ID")["split"]
sp = clean["ID"].map(split).values
y = clean["Recidivism_Arrest_Year1"].astype(int).values
race = clean["Race"].values
gender = clean["Gender"].values

leak_cols = [c for c in X_all.columns
             if re.sub(r"__missing$", "", c) in LEAKAGE]
X_free = X_all.drop(columns=leak_cols)
print(f"all features: {X_all.shape[1]} | leak-free: {X_free.shape[1]} | removed: {len(leak_cols)}")

tr, va = sp == "train", sp == "val"


def make_models():
    m = {
        "Logistic Regression": lambda: make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(max_iter=3000, random_state=SEED)),
        "HistGradientBoosting": lambda: HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=SEED),
    }
    try:
        from xgboost import XGBClassifier
        m["XGBoost"] = lambda: XGBClassifier(
            n_estimators=350, max_depth=5, learning_rate=0.05, subsample=0.85,
            colsample_bytree=0.85, random_state=SEED, n_jobs=-1)
    except ImportError:
        print("xgboost not installed - skipped")
    try:
        from catboost import CatBoostClassifier
        m["CatBoost"] = lambda: CatBoostClassifier(
            iterations=400, depth=6, learning_rate=0.05, random_seed=SEED,
            verbose=False, allow_writing_files=False)
    except ImportError:
        print("catboost not installed - skipped")
    return m


MODELS = make_models()

grp = pd.Series(race + "_" + gender)
rate = pd.Series(y[tr]).groupby(grp[tr].values).mean()
p_naive = grp[va].map(rate).values
p_const = np.full(va.sum(), y[tr].mean())

preds = {}
for fs_name, X in [("all features", X_all), ("leak-free", X_free)]:
    for name, mk in MODELS.items():
        mdl = mk().fit(X[tr], y[tr])
        preds[(name, fs_name)] = mdl.predict_proba(X[va])[:, 1]
        print("fit", name, fs_name)

yv, rv, gv = y[va], race[va], gender[va]


def boot_auc(p, n=300, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(yv), (n, len(yv)))
    return np.array([roc_auc_score(yv[i], p[i]) for i in idx])


rows = [
    dict(Model="Overall base rate (no features)", Features="-", AUC=0.5,
         Brier=brier_score_loss(yv, p_const), LogLoss=log_loss(yv, p_const)),
    dict(Model="Group-average baseline (Race x Gender)", Features="-",
         AUC=roc_auc_score(yv, p_naive), Brier=brier_score_loss(yv, p_naive),
         LogLoss=log_loss(yv, p_naive)),
]
boots = {}
for (name, fs), p in preds.items():
    b = boot_auc(p)
    boots[(name, fs)] = b
    rows.append(dict(Model=name, Features=fs, AUC=roc_auc_score(yv, p),
                     AUC_lo=np.percentile(b, 2.5), AUC_hi=np.percentile(b, 97.5),
                     Brier=brier_score_loss(yv, p), LogLoss=log_loss(yv, p)))
q1 = pd.DataFrame(rows)
q1.to_csv(os.path.join(OUT, "q1_leakage_comparison.csv"), index=False)

gap = []
for name in MODELS:
    d = boots[(name, "all features")] - boots[(name, "leak-free")]
    gap.append(dict(Model=name,
                    AUC_gap=roc_auc_score(yv, preds[(name, "all features")]) -
                            roc_auc_score(yv, preds[(name, "leak-free")]),
                    gap_lo=np.percentile(d, 2.5), gap_hi=np.percentile(d, 97.5)))
pd.DataFrame(gap).to_csv(os.path.join(OUT, "q1_auc_gap.csv"), index=False)

solo = []
for c in leak_cols:
    if c.endswith("__missing"):
        continue
    v = X_all.loc[va, c].fillna(X_all.loc[tr, c].median()).values
    a = roc_auc_score(yv, v)
    solo.append(dict(Feature=c, SoloAUC=max(a, 1 - a), Direction="+" if a >= .5 else "-"))
pd.DataFrame(solo).sort_values("SoloAUC", ascending=False).to_csv(
    os.path.join(OUT, "q1_leak_feature_solo_auc.csv"), index=False)


def group_metrics(p, mask_name, thr):
    out = []
    flag = p >= thr
    for g in sorted(set(rv)):
        m = rv == g
        yy, ff, pp = yv[m], flag[m], p[m]
        tp = (ff & (yy == 1)).sum()
        fp = (ff & (yy == 0)).sum()
        fn = (~ff & (yy == 1)).sum()
        tn = (~ff & (yy == 0)).sum()
        out.append(dict(
            Group=g, N=int(m.sum()), BaseRate=yy.mean(), FlagRate=ff.mean(),
            FPR=fp / (fp + tn), FNR=fn / (fn + tp), PPV=tp / max(tp + fp, 1),
            AUC=roc_auc_score(yy, pp), MeanPred=pp.mean(), Brier=brier_score_loss(yy, pp)))
    return pd.DataFrame(out)


fair = []
for (name, fs), p in preds.items():
    thr = np.quantile(p, 1 - yv.mean())
    g = group_metrics(p, "race", thr)
    g.insert(0, "Features", fs)
    g.insert(0, "Model", name)
    fair.append(g)
fair = pd.concat(fair, ignore_index=True)
fair.to_csv(os.path.join(OUT, "q2_fairness_by_race.csv"), index=False)

gm = []
for (name, fs), p in preds.items():
    thr = np.quantile(p, 1 - yv.mean())
    flag = p >= thr
    for g in sorted(set(gv)):
        m = gv == g
        yy, ff = yv[m], flag[m]
        gm.append(dict(Model=name, Features=fs, Group=g, N=int(m.sum()), BaseRate=yy.mean(),
                       FlagRate=ff.mean(), FPR=(ff & (yy == 0)).sum() / (yy == 0).sum(),
                       FNR=(~ff & (yy == 1)).sum() / (yy == 1).sum(),
                       AUC=roc_auc_score(yy, p[m])))
pd.DataFrame(gm).to_csv(os.path.join(OUT, "q2_fairness_by_gender.csv"), index=False)


def calib(p, nb=8):
    q = pd.qcut(p, nb, duplicates="drop", labels=False)
    return pd.DataFrame({"bin": q, "p": p, "y": yv, "race": rv}) \
        .groupby(["race", "bin"]).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size")).reset_index()


fig, ax = plt.subplots(1, 2, figsize=(11, 4))
names = list(MODELS)
w = 0.38
for i, fs in enumerate(["all features", "leak-free"]):
    aucs = [roc_auc_score(yv, preds[(n, fs)]) for n in names]
    lo = [aucs[j] - np.percentile(boots[(n, fs)], 2.5) for j, n in enumerate(names)]
    hi = [np.percentile(boots[(n, fs)], 97.5) - aucs[j] for j, n in enumerate(names)]
    ax[0].bar(np.arange(len(names)) + (i - .5) * w, aucs, w, yerr=[lo, hi], label=fs, capsize=3)
ax[0].axhline(roc_auc_score(yv, p_naive), ls="--", c="gray", label="group-average baseline")
ax[0].set_xticks(range(len(names)))
ax[0].set_xticklabels(names, rotation=15)
ax[0].set_ylim(0.5, 0.8)
ax[0].set_ylabel("Validation AUC")
ax[0].legend()
ax[0].set_title("Q1: effect of supervision-period features")

best = ("Logistic Regression", "leak-free")
f = fair[(fair.Model == best[0]) & (fair.Features == best[1])].set_index("Group")
f[["FPR", "FNR"]].plot.bar(ax=ax[1], rot=0)
ax[1].set_title(f"Q2: error rates by race ({best[0]}, leak-free)")
ax[1].set_ylabel("rate")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "q1_q2_summary.png"), dpi=150)

pd.set_option("display.width", 200)
print("\n=== Q1 ===\n", q1.round(4).to_string(index=False))
print("\n=== AUC gap (all - leak-free) ===\n", pd.DataFrame(gap).round(4).to_string(index=False))
print("\n=== solo AUC of leak features ===\n",
      pd.DataFrame(solo).sort_values("SoloAUC", ascending=False).round(3).head(10).to_string(index=False))
print("\n=== Q2 by race ===\n", fair.round(3).to_string(index=False))
