import os
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.ensemble import HistGradientBoostingClassifier as HGBC, HistGradientBoostingRegressor as HGBR
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss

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
    "Violations_Instruction", "Violations_FailToReport", "Violations_MoveWithoutPermission"
]

clean = pd.read_csv(os.path.join(ROOT, "data", "cleaned_data.csv"))
X_all = pd.read_csv(os.path.join(ROOT, "data", "model_inputs.csv"))
split = pd.read_csv(os.path.join(ROOT, "results", "split_ids.csv")).set_index("ID")["split"]
sp = clean["ID"].map(split).values
y = clean["Recidivism_Arrest_Year1"].astype(int).values
race = clean["Race"].values
leak_cols = [c for c in X_all if re.sub(r"__missing$", "", c) in LEAKAGE]
X = X_all.drop(columns=leak_cols)
tr, va = sp == "train", sp == "val"
Xtr, Xva = X[tr].reset_index(drop=True), X[va].reset_index(drop=True)

targets = []
for c in ["Recidivism_Arrest_Year2", "Recidivism_Arrest_Year3", "Recidivism_Within_3years"]:
    targets.append((c, "clf", clean[c].astype(float).values))
for c in leak_cols:
    v = X_all[c].values.astype(float)
    if c.endswith("__missing"):
        targets.append((c, "clf", v))
    else:
        binary = set(np.unique(v[~np.isnan(v)])) <= {0.0, 1.0}
        targets.append((c, "clf" if binary else "reg", v))
print(f"{len(targets)} layer-1 targets")


def fit_predict(kind, Xa, ya, Xb):
    ok = ~np.isnan(ya)
    if kind == "clf":
        if len(np.unique(ya[ok])) < 2:
            return np.full(len(Xb), ya[ok].mean())
        m = HGBC(max_iter=120, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0, random_state=SEED)
        return m.fit(Xa[ok], ya[ok].astype(int)).predict_proba(Xb)[:, 1]
    m = HGBR(max_iter=120, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0, random_state=SEED)
    return m.fit(Xa[ok], ya[ok]).predict(Xb)


kf = KFold(5, shuffle=True, random_state=SEED)
L1_tr = pd.DataFrame(index=range(len(Xtr)))
L1_va = pd.DataFrame(index=range(len(Xva)))
Xtr_v, Xva_v = Xtr.values, Xva.values
for name, kind, vec in targets:
    vt = vec[tr]
    oof = np.zeros(len(Xtr))
    for a, b in kf.split(Xtr_v):
        oof[b] = fit_predict(kind, Xtr_v[a], vt[a], Xtr_v[b])
    L1_tr["L1_" + name] = oof
    L1_va["L1_" + name] = fit_predict(kind, Xtr_v, vt, Xva_v)
    print("layer1", name, kind)


def models():
    return {
        "Logistic Regression": lambda: make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(max_iter=3000, random_state=SEED)
        ),
        "HistGradientBoosting": lambda: HGBC(
            max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=SEED
        ),
    }


ytr, yv, rv = y[tr], y[va], race[va]
Xtr_s = pd.concat([Xtr, L1_tr], axis=1)
Xva_s = pd.concat([Xva, L1_va], axis=1)


def boot(p, q, n=300):
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(yv), (n, len(yv)))
    dA = [roc_auc_score(yv[i], q[i]) - roc_auc_score(yv[i], p[i]) for i in idx]
    dB = [brier_score_loss(yv[i], p[i]) - brier_score_loss(yv[i], q[i]) for i in idx]
    return np.percentile(dA, [2.5, 97.5]), np.percentile(dB, [2.5, 97.5])


rows, fair = [], []
for name, mk in models().items():
    p0 = mk().fit(Xtr, ytr).predict_proba(Xva)[:, 1]
    p1 = mk().fit(Xtr_s, ytr).predict_proba(Xva_s)[:, 1]
    (aLo, aHi), (bLo, bHi) = boot(p0, p1)
    for lab, p in [("release-time only", p0), ("+ winning-trick layer 1", p1)]:
        rows.append(dict(Model=name, Features=lab, AUC=roc_auc_score(yv, p), Brier=brier_score_loss(yv, p)))
        thr = np.quantile(p, 1 - yv.mean())
        fl = p >= thr
        for g in sorted(set(rv)):
            m = rv == g
            fair.append(dict(
                Model=name, Features=lab, Group=g,
                FPR=(fl[m] & (yv[m] == 0)).sum() / (yv[m] == 0).sum(),
                FNR=(~fl[m] & (yv[m] == 1)).sum() / (yv[m] == 1).sum(),
                AUC=roc_auc_score(yv[m], p[m])
            ))
    rows[-1].update(
        dAUC=rows[-1]["AUC"] - rows[-2]["AUC"], dAUC_lo=aLo, dAUC_hi=aHi,
        dBrier_better=rows[-2]["Brier"] - rows[-1]["Brier"],
        dBrier_lo=bLo, dBrier_hi=bHi
    )

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "q1_winning_trick_light.csv"), index=False)
pd.DataFrame(fair).to_csv(os.path.join(OUT, "q2_fairness_winning_trick_light.csv"), index=False)
pd.set_option("display.width", 220)
print(res.round(4).to_string(index=False))
print(pd.DataFrame(fair).round(3).to_string(index=False))
