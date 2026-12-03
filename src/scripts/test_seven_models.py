import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, brier_score_loss,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "results", "analysis")
os.makedirs(OUT, exist_ok=True)

d = joblib.load(os.path.join(ROOT, "results", "model_data.joblib"))
Xtr = d["X_train"].copy()
Xva = d["X_val"].reindex(columns=Xtr.columns)
Xte = d["X_test"].reindex(columns=Xtr.columns)
ytr, yva, yte = (d[k].astype(int).values for k in ("y_train", "y_val", "y_test"))
rva, rte = d["race_val"].values, d["race_test"].values
scale_pos_weight = (ytr == 0).sum() / (ytr == 1).sum()


def pipe(clf, scale=False):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps + [("classifier", clf)])


mlp = lambda layers: pipe(
    MLPClassifier(
        hidden_layer_sizes=layers, activation="relu", solver="adam",
        alpha=0.001, batch_size=128, learning_rate_init=0.001,
        max_iter=250, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=15, random_state=SEED,
    ),
    scale=True,
)

MODELS = {
    "Logistic Regression": lambda: pipe(
        LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=SEED,
            solver="lbfgs",
        ),
        scale=True,
    ),
    "HistGradientBoosting": lambda: pipe(
        HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.08, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=SEED,
        )
    ),
    "Random Forest": lambda: pipe(
        RandomForestClassifier(
            n_estimators=350, max_depth=None, min_samples_split=4,
            min_samples_leaf=2, class_weight="balanced",
            random_state=SEED, n_jobs=-1,
        )
    ),
    "MLP 2 Hidden Layers": lambda: mlp((128, 64)),
    "MLP 3 Hidden Layers": lambda: mlp((128, 64, 32)),
}

try:
    from xgboost import XGBClassifier

    MODELS["XGBoost"] = lambda: XGBClassifier(
        n_estimators=350, max_depth=5, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85,
        objective="binary:logistic", eval_metric="logloss",
        scale_pos_weight=scale_pos_weight, random_state=SEED, n_jobs=-1,
    )
except ImportError:
    print("xgboost not installed - XGBoost skipped")

try:
    from catboost import CatBoostClassifier

    MODELS["CatBoost"] = lambda: CatBoostClassifier(
        iterations=400, depth=6, learning_rate=0.05,
        loss_function="Logloss", eval_metric="AUC",
        class_weights=[1.0, scale_pos_weight], random_seed=SEED,
        verbose=False, allow_writing_files=False, thread_count=-1,
    )
except ImportError:
    print("catboost not installed - CatBoost skipped")


def metrics(y, p, pred):
    return dict(
        Accuracy=accuracy_score(y, pred),
        Precision=precision_score(y, pred, zero_division=0),
        Recall=recall_score(y, pred, zero_division=0),
        F1=f1_score(y, pred, zero_division=0),
        ROC_AUC=roc_auc_score(y, p),
        Brier=brier_score_loss(y, p),
    )


rng = np.random.default_rng(0)
idx = rng.integers(0, len(yte), (500, len(yte)))
rows, race_rows = [], []

for name, mk in MODELS.items():
    t0 = time.time()
    m = mk().fit(Xtr, ytr)
    pv, pt = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
    predv, predt = m.predict(Xva), m.predict(Xte)
    mv, mt = metrics(yva, pv, predv), metrics(yte, pt, predt)
    aucs = [roc_auc_score(yte[i], pt[i]) for i in idx]

    rows.append(dict(
        Model=name,
        **{f"Val_{k}": v for k, v in mv.items()},
        **{f"Test_{k}": v for k, v in mt.items()},
        Test_AUC_lo=np.percentile(aucs, 2.5),
        Test_AUC_hi=np.percentile(aucs, 97.5),
    ))

    for g in ("BLACK", "WHITE"):
        mm = rte == g
        race_rows.append(dict(
            Model=name, Group=g, N=int(mm.sum()),
            FPR=((predt == 1) & (yte == 0) & mm).sum() / ((yte == 0) & mm).sum(),
            FNR=((predt == 0) & (yte == 1) & mm).sum() / ((yte == 1) & mm).sum(),
            AUC=roc_auc_score(yte[mm], pt[mm]),
        ))
    print(f"done {name} ({time.time() - t0:.1f}s)")

res = pd.DataFrame(rows).sort_values("Test_ROC_AUC", ascending=False).reset_index(drop=True)
byrace = pd.DataFrame(race_rows)
res.to_csv(os.path.join(OUT, "test_seven_models.csv"), index=False)
byrace.to_csv(os.path.join(OUT, "test_seven_models_by_race.csv"), index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(res[[
    "Model", "Val_ROC_AUC", "Test_ROC_AUC", "Test_AUC_lo", "Test_AUC_hi",
    "Test_Brier", "Test_Accuracy", "Test_Recall", "Test_F1",
]].round(4).to_string(index=False))
print(byrace.round(3).to_string(index=False))
