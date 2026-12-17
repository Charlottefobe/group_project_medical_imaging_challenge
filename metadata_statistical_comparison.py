
from pathlib import Path
from itertools import combinations
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = ROOT / "outputs" / "metadata_statistical_comparison"

N_BOOTSTRAP = 10000
SEED = 2026
ALPHA = 0.05

MODEL_PATHS = {
    "CatBoost": (
        ROOT / "outputs/metadata_phase5/final_predictions.csv"
    ),
    "Logistic regression": (
        ROOT / "outputs/metadata_logistic_final/final_predictions.csv"
    ),
    "XGBoost": (
        ROOT / "outputs/metadata_xgboost_final/final_predictions.csv"
    ),
}

EXPECTED_PAUC = {
    "CatBoost": 0.150254,
    "Logistic regression": 0.148945,
    "XGBoost": 0.143160,
}


# ============================================================
# 2. ISIC PARTIAL AUC
# ============================================================

def calculate_pauc(y_true, y_pred, sample_weight=None):

    max_fpr = 0.2

    standardized_pauc = roc_auc_score(
        1 - y_true,
        1 - y_pred,
        max_fpr=max_fpr,
        sample_weight=sample_weight,
    )

    min_area = 0.5 * max_fpr ** 2
    max_area = max_fpr

    pauc = min_area + (
        (standardized_pauc - 0.5)
        / 0.5
        * (max_area - min_area)
    )

    return pauc


# ============================================================
# 3. LOAD AND ALIGN PREDICTIONS
# ============================================================

print("\nLoading final metadata predictions...")

predictions = {}

for model_name, path in MODEL_PATHS.items():

    assert path.is_file(), f"File not found: {path}"

    df = pd.read_csv(path)

    required_columns = {
        "isic_id",
        "patient_id",
        "target",
        "probability",
    }

    assert required_columns.issubset(df.columns), (
        f"Missing columns in {model_name}: "
        f"{required_columns - set(df.columns)}"
    )

    assert not df["isic_id"].duplicated().any()
    assert df["isic_id"].notna().all()
    assert df["patient_id"].notna().all()
    assert df["target"].isin([0, 1]).all()

    assert np.isfinite(df["probability"]).all()
    assert df["probability"].between(0, 1).all()

    df = df.sort_values("isic_id").reset_index(drop=True)

    predictions[model_name] = df

    print(f"Loaded {model_name}: {len(df)} lesions")


# ============================================================
# 4. VERIFY IDENTICAL VALIDATION SETS
# ============================================================

reference = predictions["CatBoost"]

for model_name, df in predictions.items():

    for column in ["isic_id", "patient_id", "target"]:

        assert np.array_equal(
            reference[column].to_numpy(),
            df[column].to_numpy(),
        ), f"{column} mismatch for {model_name}"

y_true = reference["target"].to_numpy(dtype=int)

patient_ids = reference["patient_id"].to_numpy()

unique_patients, patient_index = np.unique(
    patient_ids,
    return_inverse=True,
)

n_patients = len(unique_patients)

assert len(reference) == 71164
assert y_true.sum() == 83
assert n_patients == 207

print("\nValidation set verified:")
print(f"Lesions: {len(reference)}")
print(f"Malignant lesions: {y_true.sum()}")
print(f"Patients: {n_patients}")

model_names = list(MODEL_PATHS)

scores = {
    name: predictions[name]["probability"].to_numpy()
    for name in model_names
}


# ============================================================
# 5. ORIGINAL MODEL PERFORMANCE
# ============================================================

observed_pauc = {}

print("\nOriginal pAUC values:")

for name in model_names:

    observed_pauc[name] = calculate_pauc(
        y_true,
        scores[name],
    )

    print(f"{name}: {observed_pauc[name]:.6f}")

    assert np.isclose(
        observed_pauc[name],
        EXPECTED_PAUC[name],
        atol=1e-5,
        rtol=0,
    ), f"Unexpected pAUC for {name}"


# ============================================================
# 6. PAIRED PATIENT-LEVEL BOOTSTRAP
# ============================================================

rng = np.random.default_rng(SEED)

bootstrap_scores = np.empty(
    (N_BOOTSTRAP, len(model_names))
)

valid_iterations = 0
skipped_iterations = 0

print("\nStarting paired patient-level bootstrap...")

while valid_iterations < N_BOOTSTRAP:

    # Sample patients with replacement
    sampled_patients = rng.integers(
        0,
        n_patients,
        size=n_patients,
    )

    # Number of times each patient was sampled
    patient_counts = np.bincount(
        sampled_patients,
        minlength=n_patients,
    )

    # Assign the same multiplicity to all lesions
    # belonging to the same patient
    lesion_weights = patient_counts[patient_index]

    included = lesion_weights > 0

    # Skip samples without both classes
    if np.unique(y_true[included]).size < 2:
        skipped_iterations += 1
        continue

    # Use exactly the same bootstrap sample
    # for all three models
    for j, name in enumerate(model_names):

        bootstrap_scores[valid_iterations, j] = (
            calculate_pauc(
                y_true[included],
                scores[name][included],
                sample_weight=lesion_weights[included],
            )
        )

    valid_iterations += 1

    if valid_iterations % 500 == 0:
        print(
            f"Bootstrap: {valid_iterations}/{N_BOOTSTRAP}",
            flush=True,
        )


# ============================================================
# 7. PAIRWISE HYPOTHESIS TESTS
# ============================================================

results = []

for i, j in combinations(range(len(model_names)), 2):

    model_a = model_names[i]
    model_b = model_names[j]

    observed_difference = (
        observed_pauc[model_a]
        - observed_pauc[model_b]
    )

    bootstrap_differences = (
        bootstrap_scores[:, i]
        - bootstrap_scores[:, j]
    )

    # Pointwise 95% percentile bootstrap CI
    ci_lower, ci_upper = np.percentile(
        bootstrap_differences,
        [2.5, 97.5],
    )

    # Center bootstrap distribution under H0
    null_differences = (
        bootstrap_differences
        - observed_difference
    )

    # Approximate two-sided bootstrap p-value
    p_value = (
        1 + np.sum(
            np.abs(null_differences)
            >= abs(observed_difference)
        )
    ) / (N_BOOTSTRAP + 1)

    results.append({
        "model_A": model_a,
        "model_B": model_b,
        "pauc_A": observed_pauc[model_a],
        "pauc_B": observed_pauc[model_b],
        "delta_pauc": observed_difference,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_value": p_value,
    })

results_df = pd.DataFrame(results)


# ============================================================
# 8. HOLM MULTIPLE TESTING CORRECTION
# ============================================================

def holm_correction(p_values):

    p_values = np.asarray(p_values, dtype=float)

    m = len(p_values)

    order = np.argsort(p_values)

    sorted_p = p_values[order]

    adjusted_sorted = sorted_p * (
        m - np.arange(m)
    )

    adjusted_sorted = np.maximum.accumulate(
        adjusted_sorted
    )

    adjusted_sorted = np.minimum(
        adjusted_sorted,
        1.0,
    )

    adjusted = np.empty(m)
    adjusted[order] = adjusted_sorted

    return adjusted


results_df["p_value_holm"] = holm_correction(
    results_df["p_value"].to_numpy()
)

results_df["significant"] = (
    results_df["p_value_holm"] <= ALPHA
)


# ============================================================
# 9. SAVE RESULTS
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

results_df.to_csv(
    OUTPUT_DIR / "pairwise_comparisons.csv",
    index=False,
)

bootstrap_df = pd.DataFrame(
    bootstrap_scores,
    columns=model_names,
)

bootstrap_df.to_csv(
    OUTPUT_DIR / "bootstrap_results.csv",
    index=False,
)

summary_df = pd.DataFrame([
    {
        "model": name,
        "pauc": observed_pauc[name],
        "ci_lower": np.percentile(
            bootstrap_scores[:, j], 2.5
        ),
        "ci_upper": np.percentile(
            bootstrap_scores[:, j], 97.5
        ),
    }
    for j, name in enumerate(model_names)
])

summary_df.to_csv(
    OUTPUT_DIR / "model_summary.csv",
    index=False,
)

configuration = {
    "seed": SEED,
    "n_bootstrap": N_BOOTSTRAP,
    "skipped_iterations": skipped_iterations,
    "alpha": ALPHA,
    "n_patients": n_patients,
    "n_lesions": len(reference),
    "n_malignant": int(y_true.sum()),
    "metric": "ISIC pAUC",
    "bootstrap_unit": "patient",
    "paired": True,
    "alternative": "two-sided",
    "p_value_method": "centered bootstrap",
    "confidence_interval": "pointwise percentile",
    "multiple_testing_correction": "Holm",
    "n_comparisons": len(results_df),
    "model_paths": {
        name: str(path.relative_to(ROOT))
        for name, path in MODEL_PATHS.items()
    },
}

with open(
    OUTPUT_DIR / "configuration.json",
    "w",
) as f:
    json.dump(configuration, f, indent=4)


# ============================================================
# 10. DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("FINAL METADATA MODEL COMPARISON")
print("=" * 70)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\nSignificant comparisons after Holm correction:")

significant = results_df[
    results_df["significant"]
]

if significant.empty:
    print("No statistically significant differences detected.")
else:
    for _, row in significant.iterrows():
        print(
            f"{row['model_A']} vs. {row['model_B']}: "
            f"adjusted p = {row['p_value_holm']:.6f}"
        )

print(f"\nResults saved in: {OUTPUT_DIR}")
