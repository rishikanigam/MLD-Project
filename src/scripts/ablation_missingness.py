"""Compare the contribution of supervision feature values and missing indicators."""

import os
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
c = pd.read_csv(os.path.join(ROOT, "data/cleaned_data.csv"))
X = pd.read_csv(os.path.join(ROOT, "data/model_inputs.csv"))
s = pd.read_csv(os.path.join(ROOT, "results/split_ids.csv")).set_index("ID")["split"]
sp = c["ID"].map(s).values
y = c["Recidivism_Arrest_Year1"].astype(int).values

L = [
    "Avg_Days_per_DrugTest", "DrugTests_THC_Positive", "DrugTests_Cocaine_Positive",
    "DrugTests_Meth_Positive", "DrugTests_Other_Positive", "Percent_Days_Employed",
    "Jobs_Per_Year", "Employment_Exempt", "Program_Attendances",
    "Program_UnexcusedAbsences", "Residence_Changes", "Delinquency_Reports",
    "Violations_ElectronicMonitoring", "Violations_Instruction",
    "Violations_FailToReport", "Violations_MoveWithoutPermission",
]

base = [col for col in X if re.sub("__missing$", "", col) not in L]
vals = [col for col in X if col in L]
miss = [col for col in X if col.endswith("__missing") and col[:-9] in L]
print("missing flags:", miss)

tr, va = sp == "train", sp == "val"


def f(cols):
    m = H(
        max_iter=250,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=1,
        random_state=42,
    ).fit(X.loc[tr, cols], y[tr])
    return roc_auc_score(y[va], m.predict_proba(X.loc[va, cols])[:, 1])


for n, cols in [
    ("leak-free", base),
    ("+ values only", base + vals),
    ("+ missing flags only", base + miss),
    ("+ both", base + vals + miss),
]:
    print(f"{n:25s} {f(cols):.4f}")

for m in miss:
    print(
        m,
        "rearrest rate if missing %.3f vs observed %.3f (n_missing=%d)"
        % (y[X[m] == 1].mean(), y[X[m] == 0].mean(), X[m].sum()),
    )
