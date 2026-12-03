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
from sklearn.metrics import brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore")
SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "results", "analysis")
os.makedirs(OUT, exist_ok=True)

LEAKAGE = [
    "Avg_Days_per_DrugTest", "DrugTests_THC_Positive", "DrugTests_Cocaine_Positive",
    "DrugTests_Meth_Positive", "DrugTests_Other_Positive", "Percent_Days_Employed",
    "Jobs_Per_Year", "Employment_Exempt", "Program_Attendances",
    "Program_UnexcusedAbsences", "Residence_Changes", "Delinquency_Reports",
    "Violations_ElectronicMonitoring", "Violations_Instruction",
    "Violations_FailToReport", "Violations_MoveWithoutPermission",
]

clean = pd.read_csv(os.path.join(ROOT, "data", "cleaned_data.csv"))
X_all = pd.read_csv(os.path.join(ROOT, "data", "model_inputs.csv"))
split = pd.read_csv(os.path.join(ROOT, "results", "split_ids.csv")).set_index("ID")["split"]
sp = clean["ID"].map(split).values
y = clean["Recidivism_Arrest_Year1"].astype(int).values
race = clean["Race"].values
X_free = X_all.drop(columns=[c for c in X_all if re.sub(r"__missing$", "", c) in LEAKAGE])
tr, va, te = sp == "train", sp == "val", sp == "test"

MODELS = {
    "Logistic Regression": lambda: make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=3000, random_state=SEED),
    ),
    "HistGradientBoosting": lambda: HGBC(
        max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
        l2_regularization=1.0, random_state=SEED,
    ),
}

try:
    from xgboost import XGBClassifier

    MODELS["XGBoost"] = lambda: XGBClassifier(
        n_estimators=350, max_depth=5, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85, eval_metric="logloss",
        random_state=SEED, n_jobs=-1,
    )
except ImportError:
    pass

try:
    from catboost import CatBoostClassifier

    MODELS["CatBoost"] = lambda: CatBoostClassifier(
        iterations=400, depth=6, learning_rate=0.05,
        random_seed=SEED, verbose=False, allow_writing_files=False,
    )
except ImportError:
    pass


def nijfm(yy, p, rr):
    brier = brier_score_loss(yy, p)
    flag = np.round(p, 4) >= 0.5
    fpr = {}
    for g in ("BLACK", "WHITE"):
        m = (rr == g) & (yy == 0)
        fpr[g] = flag[m].mean()
    gap = abs(fpr["BLACK"] - fpr["WHITE"])
    return dict(
        Brier=brier,
        FPR_BLACK_at_0p5=fpr["BLACK"],
        FPR_WHITE_at_0p5=fpr["WHITE"],
        FPR_gap=gap,
        NIJFM=(1 - brier) * (1 - gap),
        AUC=roc_auc_score(yy, p),
    )


rows = []
for fs, X in [("release-time only", X_free), ("all features (leaky)", X_all)]:
    for name, mk in MODELS.items():
        m = mk().fit(X[tr], y[tr])
        for part, mask in (("validation", va), ("test", te)):
            p = m.predict_proba(X[mask])[:, 1]
            rows.append(dict(Features=fs, Model=name, Set=part, **nijfm(y[mask], p, race[mask])))

res = pd.DataFrame(rows)
suffix = "_with_boosters" if len(MODELS) > 2 else ""
res.to_csv(os.path.join(OUT, f"nij_fairness_metric{suffix}.csv"), index=False)
pd.set_option("display.width", 220)
print(res.round(4).to_string(index=False))
