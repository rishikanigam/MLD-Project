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
- **Two kinds of features.** *Release-time features* are known when a person leaves prison. Sixteen *supervision-period variables* (employment, drug tests, violations, program attendance, residence changes, delinquency reports) are recorded afterwards. The official Year 1 challenge test file contains none of them, so we treat them as leakage when used as inputs. We use them in two ways: as inputs (the "leaky" setting, for comparison) and as extra training targets (the winners' trick).
- **Split:** one fixed stratified 60/20/20 train/validation/test split, saved in `src/results/split_ids.csv` (15,501 / 5,167 / 5,167 people).

## 4. Key findings

| Question | Result |
|---|---|
| Does leakage inflate accuracy? | Test AUC is about **0.69-0.70** with release-time features for every model. Adding the supervision-period variables lifts it to **0.81 (logistic regression) and 0.86-0.87 (gradient boosting, XGBoost, CatBoost)**. |
| Where does the leakage come from? | Mostly employment variables: adding them alone raises validation AUC from 0.711 to 0.835. Their signal is concentrated in Year 1 (AUC 0.68 for Year 1, 0.56 for Year 2 among people not arrested in Year 1), so they are partly consequences of an early arrest. |
| Does the winners' stacking trick help? | Almost not at all when used legitimately (validation AUC +0.001 to +0.003). |
| Does model choice matter? | No. All seven models reach test AUC 0.680-0.696 with overlapping 95% intervals. A 10-feature logistic regression gets 0.690. |
| Are errors fair across races? | With release-time features the model is well calibrated for both races and the false-positive gap (Black minus White) is small: +0.026 and +0.030 for logistic regression and gradient boosting (borderline significant). With the leaky features it is +0.06 to +0.07 and clearly significant. |
| What can be done? | Race-specific thresholds that equalize false-positive rates close that gap on the test set at almost no accuracy cost, but they widen the false-negative gap. Reweighing alone changes little. |
| Does the NIJ challenge metric catch this? | Barely. At its 0.5 cutoff the metric penalizes only the false-positive gap, so leaky models with larger gaps still score higher. |

All numbers come from the CSV files in `src/results/analysis/`. Test numbers use models trained on the training rows only, with thresholds chosen on validation, and the test set scored once.

## 5. Project structure

```
MLD-Project-main/
├── README.md
├── data/
│   ├── ml_project.csv          raw NIJ dataset
│   ├── cleaned_data.csv        cleaned data (made by data.ipynb)
│   └── model_inputs.csv        model-ready feature matrix, 91 columns (made by data.ipynb)
└── src/
    ├── data.ipynb              cleaning, split, leakage list, feature matrices
    ├── code.ipynb              first look at the raw data
    ├── model.ipynb             seven models on validation
    ├── analysis.py             Q1/Q2: baseline, leakage comparison, error rates by race
    ├── ablation_missingness.py leakage in values or in missingness?
    ├── winner_light.py         light multi-target stacking (winning approach)
    ├── fixes.py                Q3: reweighing and equal-FPR thresholds, final test results
    ├── nij_metric.py           NIJ fairness-and-accuracy metric
    ├── test_seven_models.py    test-set scores for the seven notebook models
    ├── extras.py               confidence intervals, simple models, leakage sources, race proxies
    ├── make_figures.py         report figures
    └── results/
        ├── split_ids.csv       the fixed split (do not regenerate)
        ├── model_data.joblib   packaged train/validation/test matrices for the notebooks
        ├── model_evaluation/   per-model validation plots and the seven-model table
        ├── analysis/           all result tables (CSV/TXT)
        └── figures/            figures 1-8 for the report
```

## 6. How to run the project

### Step 1: Requirements
Python 3.10 or newer (we used 3.13) and a terminal. The data and the fixed split are already in the folder, so no download is needed.

### Step 2: Create an environment and install packages
From the project folder:
```
cd MLD-Project-main
python3 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install pandas numpy scikit-learn matplotlib joblib seaborn xgboost catboost jupyter
```
On a Mac, if XGBoost reports a missing `libomp`, run `brew install libomp` and try again. Without XGBoost and CatBoost the scripts still run on the other models, and say which models they skipped.

### Step 3 (optional): Rebuild the cleaned data
`cleaned_data.csv`, `model_inputs.csv` and `src/results/model_data.joblib` are included. To regenerate them, open `src/data.ipynb` and run all cells (see Step 5 for how to start Jupyter). The fixed split in `src/results/split_ids.csv` is reused, so everyone gets the same train, validation and test rows.

### Step 4: Run the analysis scripts
Run these from the **project folder** (not from `src/`), in this order:
```
python src/analysis.py                 # Q1/Q2: baseline, release-time vs all features, error rates by race (validation)
python src/ablation_missingness.py     # leakage: values or missingness?
python src/winner_light.py             # light version of the winning stacking approach (a few minutes)
python src/fixes.py                    # Q3: fixes, and the final test-set results
python src/nij_metric.py               # NIJ fairness-and-accuracy score
python src/test_seven_models.py        # test-set scores for the seven notebook models
python src/extras.py                   # confidence intervals, simple models, leakage sources, race proxies (a few minutes)
python src/make_figures.py             # figures 1-8
```
Each script writes its tables to `src/results/analysis/` and `make_figures.py` writes images to `src/results/figures/`. `fixes.py` and `nij_metric.py` write `*_with_boosters.csv` files when XGBoost and CatBoost are installed. Run `fixes.py` before `make_figures.py`.

### Step 5: Run the notebooks
The notebooks must be run from the `src/` folder, because they look for `../data` and `results/`:
```
cd src
jupyter notebook
```
Open `model.ipynb` and choose Kernel, then Restart & Run All. It trains the seven models on the training rows and writes the validation table and plots to `src/results/model_evaluation/` (it also saves the fitted models to `src/saved_models/`, which can be deleted).

### Step 6: Read the results
- Start with this README's findings table, then the figures in `src/results/figures/`.
- Detailed numbers: `src/results/analysis/*.csv`. The final test-set tables are `q3_fixes_test_FINAL_with_boosters.csv`, `test_seven_models.csv` and `nij_fairness_metric_with_boosters.csv`.

### Troubleshooting
| Problem | Fix |
|---|---|
| `FileNotFoundError` for a data or results file | Run the scripts from the project folder, and the notebooks from `src/`. |
| "xgboost not installed" or "catboost not installed" | Install them (Step 2). The scripts still run on the other models. |
| `make_figures.py` cannot find a CSV | Run `fixes.py` and `extras.py` first. |
| Slightly different numbers in the last decimals for XGBoost or CatBoost | Expected across machines and library versions. Logistic regression and gradient boosting reproduce exactly. |

## 7. How we keep the evaluation honest

- One fixed split, created once and shared by every script and notebook.
- Models are chosen and thresholds tuned on the validation set only. The test set is scored once at the end.
- Confidence intervals come from 300-1,000 bootstrap resamples of the evaluation rows.
- For comparison across models we use AUC. Several notebook models (logistic regression, random forest, XGBoost, CatBoost) are trained with class weighting, which distorts their probabilities, so their Brier score and F1 are not comparable with the unweighted models.
- Error rates by race compare models at one common threshold (flag the top 30% by score), not at each model's own default.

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
