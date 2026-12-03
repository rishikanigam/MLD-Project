import os
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGBC
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score

warnings.filterwarnings("ignore")
SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "results", "analysis")
os.makedirs(OUT, exist_ok=True)

LEAKAGE = [
    "Avg_Days_per_DrugTest", "DrugTests_THC_Positive", "DrugTests_Cocaine_Positive",
    "DrugTests_Meth_Positive", "DrugTests_Other_Positive", "Percent_Days_Employed",
    "Jobs_Per_Year", "Employment_Exempt", "Program_Attendances", "Program_UnexcusedAbsences",
    "Residence_Changes", "Delinquency_Reports", "Violations_ElectronicMonitoring",
    "Violations_Instruction", "Violations_FailToReport", "Violations_MoveWithoutPermission",
]

clean = pd.read_csv(os.path.join(ROOT, "data", "cleaned_data.csv"))
X_all = pd.read_csv(os.path.join(ROOT, "data", "model_inputs.csv"))
split = pd.read_csv(os.path.join(ROOT, "results", "split_ids.csv")).set_index("ID")["split"]
sp = clean["ID"].map(split).values
y = clean["Recidivism_Arrest_Year1"].astype(int).values
race = clean["Race"].values
leak_cols = [c for c in X_all if re.sub(r"__missing$", "", c) in LEAKAGE]
FEATS = {"release-time only": X_all.drop(columns=leak_cols), "all features (leaky)": X_all}
tr, va, te = sp == "train", sp == "val", sp == "test"
races = sorted(set(race))

MODEL_NAMES = ["Logistic Regression", "HistGradientBoosting"]
try:
    from xgboost import XGBClassifier
    MODEL_NAMES.append("XGBoost")
except ImportError:
    XGBClassifier = None
try:
    from catboost import CatBoostClassifier
    MODEL_NAMES.append("CatBoost")
except ImportError:
    CatBoostClassifier = None

SUFFIX = "_with_boosters" if len(MODEL_NAMES) > 2 else ""
print("models:", MODEL_NAMES)


def make(name):
    if name == "Logistic Regression":
        return make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(max_iter=3000, random_state=SEED)
        )
    if name == "XGBoost":
        return XGBClassifier(
            n_estimators=350, max_depth=5, learning_rate=0.05, subsample=0.85,
            colsample_bytree=0.85, eval_metric="logloss", random_state=SEED, n_jobs=-1
        )
    if name == "CatBoost":
        return CatBoostClassifier(
            iterations=400, depth=6, learning_rate=0.05, random_seed=SEED,
            verbose=False, allow_writing_files=False
        )
    return HGBC(
        max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
        l2_regularization=1.0, random_state=SEED
    )


def fit(name, X, w=None):
    m = make(name)
    if w is None:
        return m.fit(X[tr], y[tr])
    if name == "Logistic Regression":
        return m.fit(X[tr], y[tr], logisticregression__sample_weight=w)
    return m.fit(X[tr], y[tr], sample_weight=w)


def reweigh():
    n = tr.sum()
    r, yy = race[tr], y[tr]
    w = np.zeros(n)
    for g in races:
        for c in (0, 1):
            cell = (r == g) & (yy == c)
            w[cell] = ((r == g).mean() * (yy == c).mean()) / max(cell.mean(), 1e-9)
    return w


W = reweigh()


def global_thr(p_val):
    return np.quantile(p_val, 1 - y[va].mean())


def group_thr(p_val, target_fpr):
    t = {}
    for g in races:
        m = race[va] == g
        neg = p_val[m][y[va][m] == 0]
        t[g] = np.quantile(neg, 1 - target_fpr)
    return t


def evaluate(p, mask, thr_by_group):
    yy, rr = y[mask], race[mask]
    flag = np.array([p[i] >= thr_by_group[rr[i]] for i in range(len(p))])
    out = dict(
        AUC=roc_auc_score(yy, p), Brier=brier_score_loss(yy, p),
        Accuracy=accuracy_score(yy, flag), FlagRate=flag.mean()
    )
    for g in races:
        m = rr == g
        out[f"FPR_{g}"] = (flag[m] & (yy[m] == 0)).sum() / (yy[m] == 0).sum()
        out[f"FNR_{g}"] = (~flag[m] & (yy[m] == 1)).sum() / (yy[m] == 1).sum()
        out[f"PPV_{g}"] = (flag[m] & (yy[m] == 1)).sum() / max(flag[m].sum(), 1)
        out[f"MeanPred_{g}"] = p[m].mean()
        out[f"BaseRate_{g}"] = yy[m].mean()
    out["FPR_gap"] = abs(out[f"FPR_{races[0]}"] - out[f"FPR_{races[1]}"])
    out["FNR_gap"] = abs(out[f"FNR_{races[0]}"] - out[f"FNR_{races[1]}"])
    return out


rows_val, rows_test = [], []
for fs, X in FEATS.items():
    for name in MODEL_NAMES:
        for rw in (False, True):
            m = fit(name, X, W if rw else None)
            pv, pt = m.predict_proba(X[va])[:, 1], m.predict_proba(X[te])[:, 1]
            g = global_thr(pv)
            one = {r: g for r in races}
            f_all = ((pv >= g) & (y[va] == 0)).sum() / (y[va] == 0).sum()
            gt = group_thr(pv, f_all)
            for thr_name, thr in [("global threshold", one), ("equal-FPR thresholds", gt)]:
                label = ("reweighing" if rw else "baseline") + " + " + thr_name
                meta = dict(Features=fs, Model=name, Method=label)
                rows_val.append({**meta, **evaluate(pv, va, thr)})
                rows_test.append({**meta, **evaluate(pt, te, thr)})

val = pd.DataFrame(rows_val)
test = pd.DataFrame(rows_test)
val.to_csv(os.path.join(OUT, f"q3_fixes_validation{SUFFIX}.csv"), index=False)
test.to_csv(os.path.join(OUT, f"q3_fixes_test_FINAL{SUFFIX}.csv"), index=False)

cols = [
    "Features", "Model", "Method", "AUC", "Brier", "Accuracy", "FPR_BLACK",
    "FPR_WHITE", "FPR_gap", "FNR_BLACK", "FNR_WHITE", "FNR_gap"
]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print("=== VALIDATION ===\n", val[cols].round(3).to_string(index=False))
print("\n=== TEST (scored once, thresholds from validation) ===\n", test[cols].round(3).to_string(index=False))

X = FEATS["release-time only"]
m = fit("Logistic Regression", X)
pt = m.predict_proba(X[te])[:, 1]
cal = pd.DataFrame({"p": pt, "y": y[te], "race": race[te]})
cal["bin"] = pd.qcut(cal["p"], 5, labels=False, duplicates="drop")
c = cal.groupby(["race", "bin"]).agg(
    mean_pred=("p", "mean"), observed=("y", "mean"), n=("y", "size")
).reset_index()
c.to_csv(os.path.join(OUT, f"q3_calibration_by_race_test{SUFFIX}.csv"), index=False)
print("\n=== calibration by race (test, leak-free LR) ===\n", c.round(3).to_string(index=False))
