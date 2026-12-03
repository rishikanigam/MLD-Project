import os, re, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGBC
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))                
OUT = os.path.join(ROOT, "results", "analysis")

LEAKAGE = ["Avg_Days_per_DrugTest", "DrugTests_THC_Positive", "DrugTests_Cocaine_Positive",
           "DrugTests_Meth_Positive", "DrugTests_Other_Positive", "Percent_Days_Employed",
           "Jobs_Per_Year", "Employment_Exempt", "Program_Attendances", "Program_UnexcusedAbsences",
           "Residence_Changes", "Delinquency_Reports", "Violations_ElectronicMonitoring",
           "Violations_Instruction", "Violations_FailToReport", "Violations_MoveWithoutPermission"]
GROUPS = {
    "employment": ["Percent_Days_Employed", "Jobs_Per_Year", "Employment_Exempt"],
    "drug tests": ["Avg_Days_per_DrugTest", "DrugTests_THC_Positive", "DrugTests_Cocaine_Positive",
                   "DrugTests_Meth_Positive", "DrugTests_Other_Positive"],
    "violations": ["Violations_ElectronicMonitoring", "Violations_Instruction", "Violations_FailToReport",
                   "Violations_MoveWithoutPermission"],
    "programs / residence / delinquency": ["Program_Attendances", "Program_UnexcusedAbsences",
                                           "Residence_Changes", "Delinquency_Reports"],
}
def cols_of(base): return [c for c in X_all if re.sub(r"__missing$", "", c) in base]

clean = pd.read_csv(os.path.join(ROOT, "data", "cleaned_data.csv"))
X_all = pd.read_csv(os.path.join(ROOT, "data", "model_inputs.csv"))
split = pd.read_csv(os.path.join(ROOT, "results", "split_ids.csv")).set_index("ID")["split"]
sp = clean["ID"].map(split).values
y = clean["Recidivism_Arrest_Year1"].astype(int).values
race = clean["Race"].values
X_free = X_all.drop(columns=cols_of(LEAKAGE))
tr, va, te = sp == "train", sp == "val", sp == "test"
races = ["BLACK", "WHITE"]

LR = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=3000, random_state=SEED))
HG = lambda: HGBC(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=SEED)
def fit(mk, X, target=None, mask=None):
    mask = tr if mask is None else mask
    t = y if target is None else target
    return mk().fit(X[mask], t[mask])
def prob(m, X, mask): return m.predict_proba(X[mask])[:, 1]

def boot_idx(n, B=1000, seed=0): return np.random.default_rng(seed).integers(0, n, (B, n))

                                                                                                    
def gap_row(label, X, mk, equal_fpr):
    m = fit(mk, X); pv, pt = prob(m, X, va), prob(m, X, te)
    g = np.quantile(pv, 1 - y[va].mean())
    thr = {r: g for r in races}
    if equal_fpr:
        f = ((pv >= g) & (y[va] == 0)).sum() / (y[va] == 0).sum()
        for r in races:
            mm = race[va] == r; thr[r] = np.quantile(pv[mm][y[va][mm] == 0], 1 - f)
    yt, rt = y[te], race[te]
    flag = np.array([pt[i] >= thr[rt[i]] for i in range(len(pt))])
    def stats(idx):
        out = []
        for r in races:
            mm = idx[rt[idx] == r]; yy, ff = yt[mm], flag[mm]
            out += [(ff & (yy == 0)).sum() / (yy == 0).sum(), (~ff & (yy == 1)).sum() / (yy == 1).sum()]
        return out
    full = stats(np.arange(len(yt)))
    B = np.array([stats(i) for i in boot_idx(len(yt), 1000)])
    fpr_gap, fnr_gap = B[:, 0] - B[:, 2], B[:, 1] - B[:, 3]                          
    auc = [roc_auc_score(yt[i], pt[i]) for i in boot_idx(len(yt), 300, 1)]
    return dict(Setup=label, AUC=roc_auc_score(yt, pt), AUC_lo=np.percentile(auc, 2.5), AUC_hi=np.percentile(auc, 97.5),
                FPR_gap_BminusW=full[0] - full[2], FPR_lo=np.percentile(fpr_gap, 2.5), FPR_hi=np.percentile(fpr_gap, 97.5),
                FNR_gap_BminusW=full[1] - full[3], FNR_lo=np.percentile(fnr_gap, 2.5), FNR_hi=np.percentile(fnr_gap, 97.5))
A = pd.DataFrame([
    gap_row("release-time | logistic reg | global thr", X_free, LR, False),
    gap_row("release-time | grad boosting | global thr", X_free, HG, False),
    gap_row("leaky | logistic reg | global thr", X_all, LR, False),
    gap_row("leaky | logistic reg | equal-FPR thr", X_all, LR, True),
    gap_row("leaky | grad boosting | global thr", X_all, HG, False),
    gap_row("leaky | grad boosting | equal-FPR thr", X_all, HG, True)])
A["FPR_gap_significant"] = (A.FPR_lo > 0) | (A.FPR_hi < 0)
A["FNR_gap_significant"] = (A.FNR_lo > 0) | (A.FNR_hi < 0)
A.to_csv(os.path.join(OUT, "extras_A_gap_confidence_intervals_test.csv"), index=False)

                                                                            
S3 = ["Age_at_Release", "Prior_Arrest_Episodes_Felony", "Gang_Affiliated"]
S6 = S3 + ["Prison_Years", "Condition_MH_SA", "Prior_Revocations_Parole"]
S10 = S6 + ["Prior_Arrest_Episodes_Misd", "Prior_Arrest_Episodes_Violent", "Prior_Arrest_Episodes_Property",
            "Prior_Conviction_Episodes_Felony"]
rows = []
def add(label, X, mk):
    m = fit(mk, X); pt = prob(m, X, te); pv = prob(m, X, va)
    b = [roc_auc_score(y[te][i], pt[i]) for i in boot_idx(te.sum(), 300, 2)]
    rows.append(dict(Model=label, n_features=X.shape[1], Val_AUC=roc_auc_score(y[va], pv), Test_AUC=roc_auc_score(y[te], pt),
                     Test_AUC_lo=np.percentile(b, 2.5), Test_AUC_hi=np.percentile(b, 97.5)))
    return m
add("Logistic reg, 3 features", X_all[S3], LR); add("Logistic reg, 6 features", X_all[S6], LR)
add("Logistic reg, 10 features", X_all[S10], LR)
tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, random_state=SEED)
mt = tree.fit(SimpleImputer(strategy="median").fit(X_all.loc[tr, S10]).transform(X_all.loc[tr, S10]), y[tr])
imp = SimpleImputer(strategy="median").fit(X_all.loc[tr, S10])
pv = mt.predict_proba(imp.transform(X_all.loc[va, S10]))[:, 1]; pt = mt.predict_proba(imp.transform(X_all.loc[te, S10]))[:, 1]
b = [roc_auc_score(y[te][i], pt[i]) for i in boot_idx(te.sum(), 300, 2)]
rows.append(dict(Model="Decision tree, depth 3 (10 features)", n_features=10, Val_AUC=roc_auc_score(y[va], pv),
                 Test_AUC=roc_auc_score(y[te], pt), Test_AUC_lo=np.percentile(b, 2.5), Test_AUC_hi=np.percentile(b, 97.5)))
add("Logistic reg, all release-time features", X_free, LR); add("Gradient boosting, all release-time features", X_free, HG)
B = pd.DataFrame(rows); B.to_csv(os.path.join(OUT, "extras_B_simple_vs_complex.csv"), index=False)
open(os.path.join(OUT, "extras_B_tree_rules.txt"), "w").write(export_text(mt, feature_names=S10))

                                                                                                
rows = []
def auc_val(X): return roc_auc_score(y[va], prob(fit(HG, X), X, va))
base_auc = auc_val(X_free)
rows.append(dict(Setup="release-time only", AUC_val=base_auc))
for name, g in GROUPS.items():
    rows.append(dict(Setup=f"+ {name} only", AUC_val=auc_val(pd.concat([X_free, X_all[cols_of(g)]], axis=1))))
all_auc = auc_val(X_all); rows.append(dict(Setup="all four groups", AUC_val=all_auc))
for name, g in GROUPS.items():
    rows.append(dict(Setup=f"all groups EXCEPT {name}", AUC_val=auc_val(X_all.drop(columns=cols_of(g)))))
C = pd.DataFrame(rows); C["gain_vs_release_time"] = C.AUC_val - base_auc
C.to_csv(os.path.join(OUT, "extras_C_leakage_sources.csv"), index=False)

                                                                                                                             
y1, y2, y3 = (clean[f"Recidivism_Arrest_Year{k}"].astype(int).values for k in (1, 2, 3))
def solo(v, target, keep):
    v = pd.Series(v)[keep].fillna(pd.Series(v).median()).values
    a = roc_auc_score(target[keep], v); return max(a, 1 - a)
trows = []
for c in ["Percent_Days_Employed", "Jobs_Per_Year", "Program_Attendances", "Avg_Days_per_DrugTest"]:
    v = X_all[c].values
    trows.append(dict(Variable=c,
        AUC_for_Year1_all=solo(v, y1, np.ones(len(y1), bool)),
        AUC_for_Year2_among_not_arrested_Y1=solo(v, y2, y1 == 0),
        AUC_for_Year3_among_not_arrested_Y1_Y2=solo(v, y3, (y1 == 0) & (y2 == 0)),
        mean_if_arrested_Y1=np.nanmean(v[y1 == 1]), mean_if_not_arrested_Y1=np.nanmean(v[y1 == 0])))
pd.DataFrame(trows).to_csv(os.path.join(OUT, "extras_C_timing_check.csv"), index=False)

                                                                           
yr = (race == "BLACK").astype(int)
rows = []
m = fit(HG, X_free, yr); pv, pt = prob(m, X_free, va), prob(m, X_free, te)
rows.append(dict(Item="Predict race from release-time features (grad boosting)", Val_AUC=roc_auc_score(yr[va], pv), Test_AUC=roc_auc_score(yr[te], pt)))
noP = X_free.drop(columns=[c for c in X_free if c.startswith("Residence_PUMA")])
m2 = fit(HG, noP, yr)
rows.append(dict(Item="Predict race WITHOUT PUMA columns", Val_AUC=roc_auc_score(yr[va], prob(m2, noP, va)), Test_AUC=roc_auc_score(yr[te], prob(m2, noP, te))))
pi = permutation_importance(m, X_free[va], yr[va], scoring="roc_auc", n_repeats=3, random_state=SEED)
top = pd.Series(pi.importances_mean, index=X_free.columns).sort_values(ascending=False).head(10)
D2 = top.rename("AUC_drop_when_shuffled").reset_index().rename(columns={"index": "Feature"})
D2.to_csv(os.path.join(OUT, "extras_D_race_predictors_top10.csv"), index=False)
for name, mk in [("Logistic Regression", LR), ("Gradient boosting", HG)]:
    for lab, X in [("with PUMA", X_free), ("without PUMA", noP)]:
        mm = fit(mk, X); pt = prob(mm, X, te); pv = prob(mm, X, va)
        g = np.quantile(pv, 1 - y[va].mean()); fl = pt >= g; yy, rr = y[te], race[te]
        fpr = {r: (fl[rr == r] & (yy[rr == r] == 0)).sum() / (yy[rr == r] == 0).sum() for r in races}
        rows.append(dict(Item=f"Outcome model: {name}, {lab}", Test_AUC=roc_auc_score(yy, pt),
                         Test_FPR_BLACK=fpr["BLACK"], Test_FPR_WHITE=fpr["WHITE"], Test_FPR_gap=fpr["BLACK"] - fpr["WHITE"]))
D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, "extras_D_race_proxies.csv"), index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("=== A. gaps with 95% CI (test) ===\n", A.round(3).to_string(index=False))
print("\n=== B. simple vs complex ===\n", B.round(3).to_string(index=False))
print("\n=== C. leakage sources (val) ===\n", C.round(3).to_string(index=False))
print("\n=== C. timing ===\n", pd.DataFrame(trows).round(3).to_string(index=False))
print("\n=== D. proxies ===\n", D.round(3).to_string(index=False)); print(D2.round(4).to_string(index=False))
print("\n=== tree rules ===\n", export_text(mt, feature_names=S10))
