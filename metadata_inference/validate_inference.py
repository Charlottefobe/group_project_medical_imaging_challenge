
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from metadata_inference import predict_metadata


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(r"C:\Data\isic-2024-challenge")

REFERENCE_PATHS = {
    "logistic_regression":
        ROOT / "outputs/metadata_logistic_final/final_predictions.csv",

    "catboost":
        ROOT / "outputs/metadata_phase5/final_predictions.csv",

    "xgboost":
        ROOT / "outputs/metadata_xgboost_final/final_predictions.csv"
}

EXPECTED_PAUC = {
    "logistic_regression": 0.148945,
    "catboost": 0.150254,
    "xgboost": 0.143160
}


# ==========================================
# 2. PAUC METRIC
# ==========================================

def calculate_pauc(y_true, probabilities):

    max_fpr = 0.2

    standardized_pauc = roc_auc_score(
        1 - y_true,
        1 - probabilities,
        max_fpr=max_fpr
    )

    min_area = 0.5 * max_fpr ** 2
    max_area = max_fpr

    return (
        min_area
        + (standardized_pauc - 0.5)
        / 0.5
        * (max_area - min_area)
    )


# ==========================================
# 3. LOAD ORIGINAL VALIDATION PREDICTIONS
# ==========================================

references = {
    name: pd.read_csv(path)
    for name, path in REFERENCE_PATHS.items()
}

reference = references["catboost"]

assert len(reference) == 71164
assert reference["isic_id"].is_unique

print("Original predictions loaded successfully.")


# ==========================================
# 4. RECONSTRUCT ORIGINAL VALIDATION SET
# ==========================================

metadata = pd.read_csv(
    DATA_DIR / "train-metadata.csv",
    low_memory=False
)

sgkf = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, val_idx = next(
    sgkf.split(
        metadata,
        metadata["target"],
        groups=metadata["patient_id"]
    )
)

validation = metadata.iloc[val_idx].reset_index(
    drop=True
)

assert len(validation) == 71164
assert validation["patient_id"].nunique() == 207
assert int(validation["target"].sum()) == 83
assert validation["isic_id"].is_unique

assert set(validation["isic_id"]) == set(
    reference["isic_id"]
)

assert not (
    set(metadata.iloc[train_idx]["patient_id"])
    & set(validation["patient_id"])
)

print("\nVALIDATION SET")
print("Lesions:", len(validation))
print("Patients:", validation["patient_id"].nunique())
print("Malignant:", validation["target"].sum())

print("Original validation set verified!")


# ==========================================
# 5. RUN INFERENCE
# ==========================================

print("\nRUNNING METADATA INFERENCE")

predictions = predict_metadata(
    validation.drop(columns=["target"])
)


# ==========================================
# 6. COMPARE WITH ORIGINAL PREDICTIONS
# ==========================================

results = []

for model_name, original in references.items():

    assert original["isic_id"].is_unique
    assert len(original) == len(validation)

    assert set(original["isic_id"]) == set(
        validation["isic_id"]
    )

    comparison = validation[
        ["isic_id", "patient_id", "target"]
    ].merge(
        original[
            ["isic_id", "patient_id", "target", "probability"]
        ],
        on="isic_id",
        suffixes=("_current", "_original"),
        validate="one_to_one"
    )

    assert (
        comparison["target_current"]
        == comparison["target_original"]
    ).all()

    assert (
        comparison["patient_id_current"]
        == comparison["patient_id_original"]
    ).all()

    comparison = comparison.merge(
        predictions[["isic_id", model_name]],
        on="isic_id",
        validate="one_to_one"
    )

    old = comparison["probability"].to_numpy()
    new = comparison[model_name].to_numpy()
    y = comparison["target_current"].to_numpy()

    assert np.isfinite(old).all()
    assert np.isfinite(new).all()

    difference = np.abs(old - new)

    old_pauc = calculate_pauc(y, old)
    new_pauc = calculate_pauc(y, new)

    predictions_match = np.allclose(
        old,
        new,
        rtol=1e-6,
        atol=1e-7
    )

    pauc_match = (
        abs(old_pauc - new_pauc) <= 1e-6
    )

    reference_match = (
        abs(old_pauc - EXPECTED_PAUC[model_name])
        <= 1e-6
    )

    results.append({
        "model": model_name,
        "original_pauc": old_pauc,
        "inference_pauc": new_pauc,
        "pauc_difference": new_pauc - old_pauc,
        "max_abs_difference": difference.max(),
        "mean_abs_difference": difference.mean(),
        "predictions_match": predictions_match,
        "pauc_match": pauc_match,
        "reference_match": reference_match
    })


# ==========================================
# 7. FINAL VALIDATION REPORT
# ==========================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 70)
print("INFERENCE VALIDATION RESULTS")
print("=" * 70)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.12f}"
    )
)

success = (
    results_df["predictions_match"].all()
    and results_df["pauc_match"].all()
    and results_df["reference_match"].all()
)

if success:

    print("\nALL VALIDATION CHECKS PASSED!")
    print("Original metadata predictions reproduced.")

else:

    print("\nVALIDATION CHECK FAILED!")
    print("Investigate differences before Kaggle submission.")
    raise SystemExit(1)
