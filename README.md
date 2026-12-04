# Can We Trust Recidivism Prediction? Leakage and Fairness in the NIJ Recidivism Forecasting Challenge

This project audits machine-learning models that predict whether a person released on parole will be re-arrested within one year. It asks whether the accuracy of a winning solution is real, whether the models treat Black and White parolees fairly, and what can be done about the gaps.

## 1. What this project is about

Our starting point is the winning solution of the NIJ Recidivism Forecasting Challenge. We ask three questions:

1. **Does the winning trick really help?** Is some of the accuracy coming from information that would not be available when a real prediction is made (leakage)?
2. **Which groups does the model get wrong?** We compare error rates for Black and White parolees.
3. **What changes make a better, fairer model?** We test reweighing and group-specific decision thresholds, and we report what they cost in accuracy.

To answer them, we train and compare a group-average baseline, logistic regression, gradient boosting, XGBoost, CatBoost, random forest and two neural networks on one fixed data split, and we build a light version of the winners' multi-target stacking approach. The test set is used once, at the end.

## 2. Why it matters

- Parole and sentencing decisions increasingly rely on risk scores. A model that looks accurate but is unfair, or whose accuracy depends on information not available at decision time, can keep people locked up or under supervision for the wrong reasons.
- Audits such as ProPublica's analysis of COMPAS found that error rates differed by race. Fairness criteria (equal error rates, equal calibration) generally cannot all hold when the groups' base rates differ, so choices have to be made and explained.
- The challenge's combined score could be gamed: one team found that variables recorded *during supervision* carry information about the outcome. Our project measures how much of a model's accuracy is real, whom its mistakes fall on, and what can be changed.

## 3. Dataset

- **Source:** NIJ Recidivism Forecasting Challenge 2021, full dataset. Georgia parolees released from prison. Link: <https://nij.ojp.gov/sites/nij/files/media/document/nij-challenge2021_full_dataset.csv>
- **Size:** 25,835 people, 54 columns (`data/ml_project.csv`).
- **Target:** `Recidivism_Arrest_Year1` (re-arrested within one year of release). About 30% of people are positive. The file also has Year 2, Year 3 and 3-year outcomes.
- **Features:** demographics (age at release, gender), residence area, criminal history (prior arrests, convictions, revocations), prison term, supervision risk score and level, and conditions such as mental-health or substance-abuse requirements.
- **Race:** this file contains only `BLACK` and `WHITE`, so the fairness analysis compares those two groups.
- **Column names:** four columns in the raw file are named `_v1` to `_v4`. By position in the NIJ codebook they are `_v1` = `Prior_Arrest_Episodes_PPViolationCharges`, `_v2` = `Prior_Conviction_Episodes_PPViolationCharges`, `_v3` = `Prior_Conviction_Episodes_DomesticViolenceCharges` and `_v4` = `Prior_Conviction_Episodes_GunCharges`. The result tables keep the short names.
- **Two kinds of features.** *Release-time features* are known when a person leaves prison. Sixteen *supervision-period variables* (employment, drug tests, violations, program attendance, residence changes, delinquency reports) are recorded afterwards. The official Year 1 challenge test file contains none of them, so we treat them as leakage when used as inputs. We use them in two ways: as inputs (the "leaky" setting, for comparison) and as extra training targets (the winners' trick).
- **Split:** one fixed 60/20/20 train/validation/test split, stratified by Year 1 outcome and race, saved in `results/split_ids.csv` (15,501 / 5,167 / 5,167 people).

## 4. Key findings

| Question | Result |
|---|---|
| Does leakage inflate accuracy? | Test AUC is about **0.69-0.70** with release-time features for every model. Adding the supervision-period variables lifts it to **0.81 (logistic regression) and 0.86-0.87 (gradient boosting, XGBoost, CatBoost)**. |
| Where does the leakage come from? | Mostly employment variables: adding them alone raises validation AUC from 0.711 to 0.835. Their signal is concentrated in Year 1 (AUC 0.68 for Year 1, 0.56 for Year 2 among people not arrested in Year 1), so they are partly consequences of an early arrest. |
| Does the winners' stacking trick help? | Almost not at all when used legitimately (validation AUC +0.001 to +0.003). |
| Does model choice matter? | No. All seven models reach test AUC 0.680-0.696 with overlapping 95% intervals. A 10-feature logistic regression gets 0.690. |
| Are errors fair across races? | With release-time features the model is well calibrated for both races and the false-positive gap (Black minus White) is small: +0.026 and +0.030 for logistic regression and gradient boosting (borderline significant). With the leaky features it is +0.06 to +0.07 and clearly significant. |
| What can be done? | Race-specific thresholds that equalize false-positive rates close that gap on the test set at almost no accuracy cost, but they widen the false-negative gap. Reweighing alone changes little. |
| Which other groups does the model get wrong? | Age matters most. At one common cutoff (flag the top 30%), logistic regression's false-positive rate falls from 0.33 for ages 18-22 to 0.04 for 48 and older, while the false-negative rate rises from 0.32 to 0.92. White women are missed most (false-negative rate 0.86). The Black-vs-White comparison among men depends on the cutoff: Black men's false-positive rate is higher at each model's F1-maximizing cutoff, but lower at the common cutoff (Black minus White −0.036, 95% CI −0.066 to −0.003 for logistic regression; −0.012, CI −0.043 to 0.018 for gradient boosting). All on validation. |
| Do the gaps differ for Year 2 and Year 3? | Year 2 false-positive gap (Black minus White, test) is +0.057 for both models and clearly above zero. Year 3 gaps are small and include zero. These models rank people poorly (test AUC 0.53-0.58), so the gaps describe weak models. |
| Does the NIJ challenge metric catch this? | Barely. At its 0.5 cutoff the metric penalizes only the false-positive gap, so leaky models with larger gaps still score higher. |

The written discussion of these results is in `report/`. All numbers come from the CSV files in `results/analysis/`. Test numbers use models trained on the training rows only, with thresholds chosen on validation, and the test set scored once.

## 5. Project structure

```
MLD-Project/
├── README.md
├── .gitignore
├── data/
│   ├── ml_project.csv          raw NIJ dataset
│   ├── cleaned_data.csv        cleaned data (made by data.ipynb)
│   └── model_inputs.csv        model-ready feature matrix, 91 columns (made by data.ipynb)
├── src/
│   ├── notebooks/
│   │   ├── data.ipynb          cleaning, fixed split, leakage list, feature matrices (run this first)
│   │   ├── model.ipynb         seven models on validation
│   │   └── year2_year3.ipynb   Year 2 and Year 3 re-arrest models and Black-White gaps (test set)
│   └── scripts/
│       ├── analysis.py             Q1/Q2: baseline, leakage comparison, error rates by race
│       ├── ablation_missingness.py leakage in values or in missingness?
│       ├── winner_light.py         light multi-target stacking (winning approach)
│       ├── fixes.py                Q3: reweighing and equal-FPR thresholds, final test results
│       ├── nij_metric.py           NIJ fairness-and-accuracy metric
│       ├── test_seven_models.py    test-set scores for the seven notebook models
│       ├── extras.py               confidence intervals, simple models, leakage sources, race proxies
│       ├── test_set_leakage.py     test-set versions of the leakage sources, timing check and stacking (Figures 4 and 5 in the report)
│       ├── intersectional.py       error rates by race x gender and by age group, permutation importance
│       ├── intersectional_common_threshold.py   the same group error rates at one common cutoff
│       └── make_figures.py         report figures
├── report/
│   ├── results_discussions.md  written discussion of Q1, Q2 and Q3
│   ├── Limitations.md          limitations of the study
│   └── B4_NIJ_leakage_audit.md the 16 supervision-period variables checked against the NIJ codebook
└── results/                        everything the code produces
    ├── split_ids.csv           the fixed split (made once by data.ipynb, then reused)
    ├── model_data.joblib       packaged train/validation/test matrices (made by data.ipynb)
    ├── model_evaluation/       per-model validation plots and the seven-model table (made by model.ipynb)
    ├── analysis/               all result tables (CSV/TXT)
    └── figures/                figures 1-8 for the report
```

## 6. How to run the project

### Step 1: Requirements
Python 3.10 or newer is recommended (we ran the scripts on 3.13; the notebooks also ran on 3.9) and a terminal. The raw data (`data/ml_project.csv`) is in the repository, so no download is needed.

### Step 2: Create an environment and install packages
From the project folder:
```
cd MLD-Project
python3 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install pandas numpy scikit-learn matplotlib joblib seaborn xgboost catboost jupyter
```
On a Mac, if XGBoost reports a missing `libomp`, run `brew install libomp` and try again. Without XGBoost and CatBoost the scripts still run on the other models, and say which models they skipped.

### Step 3: Build the data and the split (run this first)
Start Jupyter from the notebooks folder and run the data notebook:
```
cd src/notebooks
jupyter notebook
```
Open `data.ipynb` and choose Kernel, then Restart & Run All. It writes `data/cleaned_data.csv`, `data/model_inputs.csv`, `results/split_ids.csv` (15,501 / 5,167 / 5,167 people) and `results/model_data.joblib`. Every script below needs these files. If `results/split_ids.csv` already exists it is reused, so everyone gets the same train, validation and test rows.

### Step 4: Run the analysis scripts
Run these from the **project folder** (`MLD-Project`, not from `src/`), in this order:
```
python src/scripts/analysis.py                 # Q1/Q2: baseline, release-time vs all features, error rates by race (validation)
python src/scripts/ablation_missingness.py     # leakage: values or missingness?
python src/scripts/winner_light.py             # light version of the winning stacking approach (a few minutes)
python src/scripts/fixes.py                    # Q3: fixes, and the final test-set results
python src/scripts/nij_metric.py               # NIJ fairness-and-accuracy score
python src/scripts/test_seven_models.py        # test-set scores for the seven notebook models
python src/scripts/extras.py                   # confidence intervals, simple models, leakage sources, race proxies (a few minutes)
python src/scripts/test_set_leakage.py          # test-set leakage sources, timing and stacking, plus their two figures (a few minutes)
python src/scripts/intersectional.py           # error rates by race x gender and age group, permutation importance (validation)
python src/scripts/intersectional_common_threshold.py   # same group error rates at one common cutoff (run after intersectional.py)
python src/scripts/make_figures.py             # figures 1-8
```
Each script writes its tables to `results/analysis/` and `make_figures.py` writes images to `results/figures/`. `fixes.py` and `nij_metric.py` write `*_with_boosters.csv` files when XGBoost and CatBoost are installed. Run `fixes.py` and `extras.py` before `make_figures.py`, and `intersectional.py` before `intersectional_common_threshold.py`.

### Step 5 (optional): The other two notebooks
`src/notebooks/year2_year3.ipynb` (Restart & Run All) trains Year 2 and Year 3 models and writes the Black-White gap tables `year2_year3_*.csv` to `results/analysis/` (it needs Step 3 only). Then open `src/notebooks/model.ipynb` and choose Kernel, then Restart & Run All. It trains the seven models on the training rows and writes the validation table and plots to `results/model_evaluation/` (it also saves the fitted models to `saved_models/`, which is not tracked by git and can be deleted). None of the scripts depend on these notebooks.

### Step 6: Read the results
- Start with this README's findings table, then the figures in `results/figures/`.
- The written discussion is in `report/results_discussions.md` and `report/Limitations.md`.
- Detailed numbers: `results/analysis/*.csv`. The final test-set tables are `q3_fixes_test_FINAL_with_boosters.csv`, `test_seven_models.csv` and `nij_fairness_metric_with_boosters.csv`.

### Troubleshooting
| Problem | Fix |
|---|---|
| `FileNotFoundError` for `split_ids.csv`, `model_data.joblib` or a data file | Run `data.ipynb` first (Step 3), and run the scripts from the project folder. |
| Notebook cannot find `../../data` | Start Jupyter from `src/notebooks/`, or open the notebook from there. |
| "xgboost not installed" or "catboost not installed" | Install them (Step 2). The scripts still run on the other models. |
| `make_figures.py` cannot find a CSV | Run `fixes.py` and `extras.py` first. |
| `intersectional_common_threshold.py` cannot find the predictions file | Run `intersectional.py` first. |
| Slightly different numbers in the last decimals for XGBoost or CatBoost | Expected across machines and library versions. Logistic regression and gradient boosting reproduce exactly. |

## 7. How we keep the evaluation honest

- One fixed split, created once and shared by every script and notebook.
- Models are chosen and thresholds tuned on the validation set only. The test set is scored once at the end.
- Confidence intervals come from 300-1,000 bootstrap resamples of the evaluation rows.
- For comparison across models we use AUC. Several notebook models (logistic regression, random forest, XGBoost, CatBoost) are trained with class weighting, which distorts their probabilities, so their Brier score and F1 are not comparable with the unweighted models.
- Error rates by race compare models at one common threshold (flag the top 30% by score), not at each model's own default.
- `intersectional.py` picks each model's cutoff by maximizing validation F1, so the two models flag different shares of people. `intersectional_common_threshold.py` repeats the group error rates at the common cutoff, and the report states which rule each number uses. Some group differences change sign between the two rules.

## 8. Limitations

- The label is *re-arrest*, not reoffending. Differences in policing can raise the measured base rate for one group, and no model fix can repair that.
- The data covers Black and White parolees in one state, with one split. Results may differ elsewhere.
- Whether the 16 supervision-period variables are leakage is a judgment about the codebook. The official Year 1 challenge test file, which does not contain them, supports it.
- Our version of the winners' approach is a light one (one stacking layer with gradient boosting), not their full ensemble.
- Fairness is measured with error rates and calibration; other definitions exist and cannot all be satisfied at once.

## 9. References

- Angwin, J., Larson, J., Mattu, S., and Kirchner, L. (2016). Machine Bias. ProPublica.
- NIJ's Recidivism Forecasting Challenge: Contextualizing results. *Crime Science* (2021). <https://crimesciencejournal.biomedcentral.com/articles/10.1186/s40163-021-00152-x>
- Team TrueFit. Winning-solution write-up and code for the NIJ Recidivism Forecasting Challenge (multi-target stacking).
- Kleinberg, J., Mullainathan, S., and Raghavan, M. (2016). Inherent trade-offs in the fair determination of risk scores.
- Chouldechova, A. (2017). Fair prediction with disparate impact: a study of bias in recidivism prediction instruments.
