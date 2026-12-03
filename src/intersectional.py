
# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

from sklearn.metrics import (
    roc_auc_score,
    brier_score_loss,
    precision_recall_curve,
    f1_score
)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "ml_project.csv"

SPLIT_PATH = (
    ROOT / "src" / "results" / "split_ids.csv"
)

MODEL_DATA_PATH = (
    ROOT / "src" / "results" / "model_data.joblib"
)

OUTPUT_DIR = (
    ROOT / "src" / "results" / "analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


# ============================================================
# 3. LOAD DATA
# ============================================================

print("\n" + "=" * 60)
print("PERSON B: INTERSECTIONAL FAIRNESS ANALYSIS")
print("=" * 60)

print("\n========== LOADING DATA ==========")

df = pd.read_csv(DATA_PATH)

split_ids = pd.read_csv(SPLIT_PATH)

model_data = joblib.load(MODEL_DATA_PATH)

print("Original dataset:", df.shape)
print("Split IDs:", split_ids.shape)

print("Available model data keys:")
print(model_data.keys())


# ============================================================
# 4. VERIFY FIXED SPLIT
# ============================================================

required_split_columns = {"ID", "split"}

if not required_split_columns.issubset(split_ids.columns):
    raise ValueError(
        "split_ids.csv must contain ID and split columns."
    )

if df["ID"].duplicated().any():
    raise ValueError("Duplicate IDs in original dataset.")

if split_ids["ID"].duplicated().any():
    raise ValueError("Duplicate IDs in split file.")

if set(df["ID"]) != set(split_ids["ID"]):
    raise ValueError(
        "Original dataset IDs and split IDs do not match."
    )

df = df.merge(
    split_ids,
    on="ID",
    how="inner",
    validate="one_to_one",
    sort=False
)

print("\nSplit distribution:")
print(df["split"].value_counts())


# ============================================================
# 5. CREATE DEMOGRAPHIC GROUPS
# ============================================================

print("\n========== DEMOGRAPHIC GROUPS ==========")

df["Race_Gender"] = (
    df["Race"].astype(str).str.upper().str.strip()
    + "_"
    + df["Gender"].astype(str).str.upper().str.strip()
)

df["Age_Group"] = (
    df["Age_at_Release"].astype(str).str.strip()
)

print("\nRace × Gender:")
print(df["Race_Gender"].value_counts())

print("\nAge groups:")
print(df["Age_Group"].value_counts())


# ============================================================
# 6. LOAD MODEL FEATURES AND TARGETS
# ============================================================

print("\n========== MODEL DATA ==========")

X_train = model_data["X_train"].copy()
X_val = model_data["X_val"].copy()

y_train = model_data["y_train"].astype(int).copy()
y_val = model_data["y_val"].astype(int).copy()

X_test = model_data["X_test"].copy()

# Ensure feature columns have identical order.

X_val = X_val.reindex(columns=X_train.columns)
X_test = X_test.reindex(columns=X_train.columns)

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts().sort_index())


# ============================================================
# 7. DEMOGRAPHIC ALIGNMENT VERIFICATION
# ============================================================

print("\n========== DEMOGRAPHIC ALIGNMENT ==========")

train_demo = (
    df[df["split"] == "train"]
    .reset_index(drop=True)
)

val_demo = (
    df[df["split"] == "val"]
    .reset_index(drop=True)
)

test_demo = (
    df[df["split"] == "test"]
    .reset_index(drop=True)
)

# Check observation counts.

assert len(train_demo) == len(X_train)
assert len(val_demo) == len(X_val)
assert len(test_demo) == len(X_test)

# Check race alignment.

for split_name, demo, race_labels in [
    ("train", train_demo, model_data["race_train"]),
    ("val", val_demo, model_data["race_val"]),
    ("test", test_demo, model_data["race_test"])
]:

    demographic_race = (
        demo["Race"]
        .reset_index(drop=True)
        .astype(str)
        .str.upper()
        .str.strip()
    )

    model_race = (
        race_labels
        .reset_index(drop=True)
        .astype(str)
        .str.upper()
        .str.strip()
    )

    assert demographic_race.equals(model_race), (
        f"Race alignment failed for {split_name}"
    )


# Check target alignment.


# Check target alignment.

print("\nChecking target alignment...")

# Original CSV uses Yes/No labels.
# Model data uses 1/0 labels.

target_mapping = {
    "NO": 0,
    "YES": 1
}

for split_name, demo, target in [
    ("train", train_demo, y_train),
    ("val", val_demo, y_val)
]:

    original_target = (
        demo["Recidivism_Arrest_Year1"]
        .astype(str)
        .str.upper()
        .str.strip()
        .map(target_mapping)
    )

    if original_target.isna().any():
        raise ValueError(
            f"Unknown target labels in {split_name}"
        )

    original_target = (
        original_target.astype(int).reset_index(drop=True)
    )

    model_target = (
        target.astype(int).reset_index(drop=True)
    )

    assert original_target.equals(model_target), (
        f"Target alignment failed for {split_name}"
    )

    print(f"{split_name}: target alignment verified!")

print("All target alignment checks passed!")

print("Training demographics aligned:", len(train_demo))
print("Validation demographics aligned:", len(val_demo))
print("Test demographics aligned:", len(test_demo))

print("Race alignment verified!")
print("Target alignment verified!")


# ============================================================
# 8. NUMERICAL STABILITY CHECK
# ============================================================

print("\n========== NUMERICAL STABILITY CHECK ==========")

# Check non-numeric features.

non_numeric = (
    X_train.select_dtypes(exclude=np.number).columns.tolist()
)

print("Non-numeric columns:", non_numeric)

if non_numeric:
    raise ValueError(
        "Non-numeric features found. Inspect preprocessing."
    )


# Check infinite values.

numeric_train = X_train.select_dtypes(include=np.number)

infinite_columns = numeric_train.columns[
    np.isinf(numeric_train.to_numpy()).any(axis=0)
].tolist()

print("Columns with infinite values:", infinite_columns)

if infinite_columns:
    raise ValueError(
        "Infinite values found in training features."
    )


# Check missing values.

print("\nColumns with missing values:")

missing = X_train.isna().sum()

print(missing[missing > 0])


# Fit preprocessing separately for diagnostics.

diagnostic_imputer = SimpleImputer(strategy="median")

X_imputed = diagnostic_imputer.fit_transform(X_train)

diagnostic_scaler = StandardScaler()

X_scaled = diagnostic_scaler.fit_transform(X_imputed)

print("\nImputed data finite:",
      np.isfinite(X_imputed).all())

print("Scaled data finite:",
      np.isfinite(X_scaled).all())

print("Scaled maximum absolute value:",
      np.max(np.abs(X_scaled)))

print("Scaled minimum value:",
      np.min(X_scaled))

print("Scaled maximum value:",
      np.max(X_scaled))

if not np.isfinite(X_scaled).all():
    raise ValueError(
        "Non-finite values after preprocessing."
    )

print("\nNumerical diagnostic completed.")


# ============================================================
# 9. MODEL 1: LOGISTIC REGRESSION
# ============================================================

print("\n========== LOGISTIC REGRESSION ==========")

lr_model = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),

    (
        "scaler",
        StandardScaler()
    ),

    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=SEED,
            solver="lbfgs"
        )
    )
])

start_time = time.time()

lr_model.fit(X_train, y_train)

lr_classifier = lr_model.named_steps["classifier"]

print("\nLogistic Regression diagnostics:")
print("Converged:", lr_classifier.n_iter_)
print("Coefficient values finite:", np.isfinite(lr_classifier.coef_).all())
print("Intercept finite:", np.isfinite(lr_classifier.intercept_).all())
print("Maximum absolute coefficient:", np.max(np.abs(lr_classifier.coef_)))

lr_training_time = time.time() - start_time

lr_val_prob = lr_model.predict_proba(X_val)[:, 1]

lr_auc = roc_auc_score(
    y_val,
    lr_val_prob
)

lr_brier = brier_score_loss(
    y_val,
    lr_val_prob
)

print("Training time:", round(lr_training_time, 3))
print("Validation AUC:", round(lr_auc, 4))
print("Validation Brier:", round(lr_brier, 4))

print(
    "LR predicted probabilities finite:",
    np.isfinite(lr_val_prob).all()
)

if not np.isfinite(lr_val_prob).all():
    raise ValueError(
        "Logistic Regression generated invalid probabilities."
    )


# ============================================================
# 10. MODEL 2: HISTOGRAM GRADIENT BOOSTING
# ============================================================

print("\n========== HISTOGRAM GRADIENT BOOSTING ==========")

gb_model = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),

    (
        "classifier",
        HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=SEED
        )
    )
])

start_time = time.time()

gb_model.fit(X_train, y_train)

gb_training_time = time.time() - start_time

gb_val_prob = gb_model.predict_proba(X_val)[:, 1]

gb_auc = roc_auc_score(
    y_val,
    gb_val_prob
)

gb_brier = brier_score_loss(
    y_val,
    gb_val_prob
)

print("Training time:", round(gb_training_time, 3))
print("Validation AUC:", round(gb_auc, 4))
print("Validation Brier:", round(gb_brier, 4))

print(
    "GB predicted probabilities finite:",
    np.isfinite(gb_val_prob).all()
)

if not np.isfinite(gb_val_prob).all():
    raise ValueError(
        "Gradient Boosting generated invalid probabilities."
    )




# ============================================================
# 11. SELECT GLOBAL CLASSIFICATION THRESHOLDS
# ============================================================

def find_best_threshold(y_true, y_prob):
    """Choose the probability threshold that maximizes validation F1."""
    precision, recall, thresholds = precision_recall_curve(
        y_true, y_prob
    )

    # The final precision/recall pair has no corresponding threshold.
    if len(thresholds) == 0:
        raise ValueError("No thresholds were returned for threshold selection.")

    denominator = precision[:-1] + recall[:-1]
    f1_scores = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0
    )

    best_index = int(np.argmax(f1_scores))
    return float(thresholds[best_index]), float(f1_scores[best_index])


print("\n========== VALIDATION THRESHOLD SELECTION ==========")

# One global threshold per model; no demographic-specific thresholds.
lr_threshold, lr_best_f1 = find_best_threshold(y_val, lr_val_prob)
gb_threshold, gb_best_f1 = find_best_threshold(y_val, gb_val_prob)

print(f"Logistic Regression threshold: {lr_threshold:.4f}")
print(f"Logistic Regression best validation F1: {lr_best_f1:.4f}")
print(f"Gradient Boosting threshold: {gb_threshold:.4f}")
print(f"Gradient Boosting best validation F1: {gb_best_f1:.4f}")

# Convert probabilities into predicted labels using each model's
# validation-selected global threshold.
lr_val_pred = (lr_val_prob >= lr_threshold).astype(int)
gb_val_pred = (gb_val_prob >= gb_threshold).astype(int)

# Verify the reported F1 values against the generated predictions.
assert np.isclose(f1_score(y_val, lr_val_pred), lr_best_f1)
assert np.isclose(f1_score(y_val, gb_val_pred), gb_best_f1)


# ============================================================
# 12. MODEL COMPARISON
# ============================================================

print("\n========== MODEL COMPARISON ==========")

comparison = pd.DataFrame([
    {
        "Model": "Logistic Regression",
        "Validation_AUC": lr_auc,
        "Validation_Brier": lr_brier,
        "Validation_Threshold": lr_threshold,
        "Validation_F1_at_Threshold": lr_best_f1,
        "Training_Time": lr_training_time
    },
    {
        "Model": "HistGradientBoosting",
        "Validation_AUC": gb_auc,
        "Validation_Brier": gb_brier,
        "Validation_Threshold": gb_threshold,
        "Validation_F1_at_Threshold": gb_best_f1,
        "Training_Time": gb_training_time
    }
])

print(comparison.to_string(index=False))

comparison.to_csv(
    OUTPUT_DIR / "intersectional_model_comparison.csv",
    index=False
)


# ============================================================
# 13. SAVE VALIDATION PREDICTIONS
# ============================================================

print("\n========== SAVING VALIDATION PREDICTIONS ==========")

prediction_df = pd.DataFrame({
    "ID": val_demo["ID"].to_numpy(),

    "Race": val_demo["Race"].to_numpy(),

    "Gender": val_demo["Gender"].to_numpy(),

    "Race_Gender": val_demo["Race_Gender"].to_numpy(),

    "Age_Group": val_demo["Age_Group"].to_numpy(),

    "Actual": y_val.to_numpy(),

    "LR_Probability": lr_val_prob,

    "LR_Prediction": lr_val_pred,

    "GB_Probability": gb_val_prob,

    "GB_Prediction": gb_val_pred
})

prediction_path = (
    OUTPUT_DIR / "intersectional_validation_predictions.csv"
)

prediction_df.to_csv(
    prediction_path,
    index=False
)

print("Saved:", prediction_path)



# ============================================================
# 14. INTERSECTIONAL GROUP METRICS + BOOTSTRAP CONFIDENCE INTERVALS
# ============================================================

print("\n========== INTERSECTIONAL FAIRNESS METRICS ==========")

N_BOOTSTRAP = 1000
SMALL_GROUP_THRESHOLD = 300
BOOTSTRAP_CI_LEVEL = 0.95

rng = np.random.default_rng(SEED)


def safe_divide(numerator, denominator):
    """Return NaN when a rate has no valid denominator."""
    if denominator == 0:
        return np.nan
    return numerator / denominator


def calculate_rates(actual, predicted, probability):
    """Calculate group-level classification and calibration metrics."""
    actual = np.asarray(actual, dtype=int)
    predicted = np.asarray(predicted, dtype=int)
    probability = np.asarray(probability, dtype=float)

    positives = actual == 1
    negatives = actual == 0

    tp = int(np.sum((predicted == 1) & positives))
    fn = int(np.sum((predicted == 0) & positives))
    fp = int(np.sum((predicted == 1) & negatives))
    tn = int(np.sum((predicted == 0) & negatives))

    observed_rate = float(np.mean(actual)) if len(actual) else np.nan
    mean_predicted = float(np.mean(probability)) if len(probability) else np.nan

    return {
        "Group_Size": int(len(actual)),
        "Base_Rate": observed_rate,
        "Flag_Rate": float(np.mean(predicted)) if len(predicted) else np.nan,
        "FPR": safe_divide(fp, fp + tn),
        "FNR": safe_divide(fn, fn + tp),
        "Mean_Predicted": mean_predicted,
        "Observed_Rate": observed_rate,
        "Calibration_Gap": mean_predicted - observed_rate
    }


def bootstrap_rate_intervals(actual, predicted, probability,
                             n_bootstrap=N_BOOTSTRAP,
                             ci_level=BOOTSTRAP_CI_LEVEL):
    """Percentile bootstrap CIs for FPR, FNR, flag rate and calibration gap.

    Rows are resampled with replacement within each demographic group.
    This estimates uncertainty conditional on the observed validation group.
    """
    actual = np.asarray(actual, dtype=int)
    predicted = np.asarray(predicted, dtype=int)
    probability = np.asarray(probability, dtype=float)
    n = len(actual)

    samples = {
        "FPR": [],
        "FNR": [],
        "Flag_Rate": [],
        "Calibration_Gap": []
    }

    for _ in range(n_bootstrap):
        indices = rng.integers(0, n, size=n)
        rates = calculate_rates(
            actual[indices], predicted[indices], probability[indices]
        )
        for metric in samples:
            value = rates[metric]
            if np.isfinite(value):
                samples[metric].append(value)

    alpha = 1.0 - ci_level
    intervals = {}
    for metric, values in samples.items():
        if len(values) == 0:
            intervals[f"{metric}_CI_Lower"] = np.nan
            intervals[f"{metric}_CI_Upper"] = np.nan
        else:
            intervals[f"{metric}_CI_Lower"] = float(
                np.quantile(values, alpha / 2)
            )
            intervals[f"{metric}_CI_Upper"] = float(
                np.quantile(values, 1 - alpha / 2)
            )

    return intervals


# Keep group order readable and consistent in the output and figure.
race_gender_order = [
    group for group in ["BLACK_M", "BLACK_F", "WHITE_M", "WHITE_F"]
    if group in prediction_df["Race_Gender"].unique()
]

age_order_preferred = [
    "18-22", "23-27", "28-32", "33-37",
    "38-42", "43-47", "48 or older"
]
age_groups_present = set(prediction_df["Age_Group"].astype(str))
age_order = [g for g in age_order_preferred if g in age_groups_present]
age_order += sorted(age_groups_present - set(age_order))

model_specs = [
    ("Logistic Regression", "LR_Probability", "LR_Prediction"),
    ("HistGradientBoosting", "GB_Probability", "GB_Prediction")
]

all_metric_rows = []

for grouping_name, grouping_column, group_order in [
    ("Race_Gender", "Race_Gender", race_gender_order),
    ("Age_Group", "Age_Group", age_order)
]:
    for group_value in group_order:
        group_df = prediction_df[
            prediction_df[grouping_column].astype(str) == str(group_value)
        ].copy()

        for model_name, probability_column, prediction_column in model_specs:
            actual = group_df["Actual"].to_numpy(dtype=int)
            predicted = group_df[prediction_column].to_numpy(dtype=int)
            probability = group_df[probability_column].to_numpy(dtype=float)

            point_metrics = calculate_rates(actual, predicted, probability)
            ci_metrics = bootstrap_rate_intervals(
                actual, predicted, probability
            )

            row = {
                "Grouping": grouping_name,
                "Group": str(group_value),
                "Model": model_name,
                **point_metrics,
                **ci_metrics,
                "Small_Group_Flag": len(group_df) < SMALL_GROUP_THRESHOLD,
                "Interpretation_Note": (
                    "Small group: interpret cautiously (n < 300)"
                    if len(group_df) < SMALL_GROUP_THRESHOLD
                    else ""
                )
            }
            all_metric_rows.append(row)

metrics_df = pd.DataFrame(all_metric_rows)

# Make sure all expected groups were represented and the metrics are valid.
if metrics_df.empty:
    raise ValueError("No intersectional group metrics were generated.")

metrics_path = OUTPUT_DIR / "intersectional_group_metrics.csv"
metrics_df.to_csv(metrics_path, index=False)

print("\nGroup metrics saved:", metrics_path)
print("\nRace × gender metrics:")
print(
    metrics_df[metrics_df["Grouping"] == "Race_Gender"]
    [["Group", "Model", "Group_Size", "Base_Rate", "Flag_Rate",
      "FPR", "FPR_CI_Lower", "FPR_CI_Upper", "FNR",
      "FNR_CI_Lower", "FNR_CI_Upper", "Mean_Predicted",
      "Observed_Rate", "Small_Group_Flag"]]
    .round(4)
    .to_string(index=False)
)

print("\nAge-group metrics:")
print(
    metrics_df[metrics_df["Grouping"] == "Age_Group"]
    [["Group", "Model", "Group_Size", "Base_Rate", "Flag_Rate",
      "FPR", "FPR_CI_Lower", "FPR_CI_Upper", "FNR",
      "FNR_CI_Lower", "FNR_CI_Upper", "Mean_Predicted",
      "Observed_Rate", "Small_Group_Flag"]]
    .round(4)
    .to_string(index=False)
)


# ============================================================
# 15. ONE FIGURE: FPR AND FNR WITH 95% BOOTSTRAP CIs
# ============================================================

print("\n========== CREATING INTERSECTIONAL FIGURE ==========")

fig, axes = plt.subplots(2, 2, figsize=(16, 11), sharey=True)
plot_configs = [
    (0, 0, "Race_Gender", "Logistic Regression", race_gender_order),
    (0, 1, "Race_Gender", "HistGradientBoosting", race_gender_order),
    (1, 0, "Age_Group", "Logistic Regression", age_order),
    (1, 1, "Age_Group", "HistGradientBoosting", age_order)
]

for row_idx, col_idx, grouping, model_name, group_order in plot_configs:
    ax = axes[row_idx, col_idx]
    subset = metrics_df[
        (metrics_df["Grouping"] == grouping)
        & (metrics_df["Model"] == model_name)
    ].set_index("Group").reindex(group_order)

    x = np.arange(len(group_order))
    offset = 0.18
    metric_styles = [
        ("FPR", -offset, "FPR_CI_Lower", "FPR_CI_Upper", "FPR"),
        ("FNR", offset, "FNR_CI_Lower", "FNR_CI_Upper", "FNR")
    ]

    for metric, x_offset, lower_col, upper_col, label in metric_styles:
        values = subset[metric].to_numpy(dtype=float)
        lower = subset[lower_col].to_numpy(dtype=float)
        upper = subset[upper_col].to_numpy(dtype=float)
        yerr = np.vstack([
            np.maximum(values - lower, 0),
            np.maximum(upper - values, 0)
        ])
        ax.errorbar(
            x + x_offset,
            values,
            yerr=yerr,
            marker="o",
            linestyle="none",
            capsize=3,
            label=label
        )

    # Mark groups below the assignment's approximate n=300 guideline.
    for position, (_, metric_row) in enumerate(subset.iterrows()):
        if bool(metric_row["Small_Group_Flag"]):
            ax.axvspan(position - 0.42, position + 0.42,
                       alpha=0.10, color="grey")

    ax.set_xticks(x)
    ax.set_xticklabels(group_order, rotation=35, ha="right")
    ax.set_title(f"{grouping.replace('_', ' × ')} — {model_name}")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

fig.suptitle(
    "Intersectional Error Rates on Validation Set\n"
    "Points show estimates; bars show 95% within-group bootstrap CIs",
    fontsize=14
)
fig.tight_layout(rect=[0, 0, 1, 0.94])

figure_path = OUTPUT_DIR / "intersectional_error_rates.png"
fig.savefig(figure_path, dpi=200, bbox_inches="tight")
plt.close(fig)

print("Figure saved:", figure_path)


# ============================================================
# 16. B2: PERMUTATION FEATURE IMPORTANCE
# ============================================================

print("\n========== B2: FEATURE IMPORTANCE ==========")


def calculate_permutation_importance(model, model_name):

    result = permutation_importance(
        model,
        X_val,
        y_val,
        scoring="roc_auc",
        n_repeats=10,
        random_state=SEED,
        n_jobs=1
    )

    importance_df = pd.DataFrame({
        "Feature": X_val.columns,
        "Importance_Mean": result.importances_mean,
        "Importance_Std": result.importances_std
    })

    importance_df = importance_df.sort_values(
        "Importance_Mean",
        ascending=False
    ).reset_index(drop=True)

    importance_df["Rank"] = np.arange(
        1, len(importance_df) + 1
    )

    importance_df["Model"] = model_name

    return importance_df


# Calculate importance for both models

lr_importance = calculate_permutation_importance(
    lr_model,
    "Logistic Regression"
)

gb_importance = calculate_permutation_importance(
    gb_model,
    "HistGradientBoosting"
)


# Combine results

all_importance = pd.concat(
    [lr_importance, gb_importance],
    ignore_index=True
)


# Save all feature importance results

importance_path = (
    OUTPUT_DIR / "permutation_feature_importance.csv"
)

all_importance.to_csv(
    importance_path,
    index=False
)

print("Saved:", importance_path)


# Display top 15 features for each model

for model_name, importance_df in [
    ("Logistic Regression", lr_importance),
    ("HistGradientBoosting", gb_importance)
]:

    print(f"\nTop 15 features: {model_name}")

    print(
        importance_df[
            [
                "Rank",
                "Feature",
                "Importance_Mean",
                "Importance_Std"
            ]
        ].head(15).to_string(index=False)
    )


# ============================================================
# CREATE TOP 15 FEATURE IMPORTANCE FIGURE
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(16, 9))

for ax, importance_df, model_name in [
    (axes[0], lr_importance, "Logistic Regression"),
    (axes[1], gb_importance, "HistGradientBoosting")
]:

    top15 = importance_df.head(15).sort_values(
        "Importance_Mean"
    )

    ax.barh(
        top15["Feature"],
        top15["Importance_Mean"],
        xerr=top15["Importance_Std"]
    )

    ax.set_title(model_name)
    ax.set_xlabel("Permutation Importance (ROC-AUC decrease)")
    ax.set_ylabel("Feature")

plt.tight_layout()

importance_figure_path = (
    OUTPUT_DIR / "permutation_feature_importance.png"
)

plt.savefig(
    importance_figure_path,
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print(
    "\nFeature importance figure saved:",
    importance_figure_path
)

print("\nB2 FEATURE IMPORTANCE COMPLETED")

# ============================================================
# 17. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("B1 INTERSECTIONAL FAIRNESS ANALYSIS COMPLETED")
print("=" * 60)

print("\nModels trained:")
print("1. Logistic Regression")
print("2. HistGradientBoosting")

print("\nValidation observations:", len(val_demo))

print("\nOutput files:")
print("- intersectional_model_comparison.csv")
print("- intersectional_validation_predictions.csv")
print("- intersectional_group_metrics.csv")
print("- intersectional_error_rates.png")

print("\nThresholds were selected using validation F1 maximization.")
print("The same global threshold is used for every demographic group")
print("within each model; no group-specific thresholds were selected.")
print("\nTest set has NOT been evaluated.")

print("\nBootstrap: 1,000 within-group resamples; percentile 95% CIs.")
print("Groups with fewer than 300 validation observations are flagged.")

