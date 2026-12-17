from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score, average_precision_score
from catboost import CatBoostClassifier

from dataset import read_metadata, split_metadata, analyze_metadata


DATA_DIR = Path(r"C:\Data\isic-2024-challenge")
OUTPUT_DIR = Path("outputs/catboost_final")

SEED = 42
EPS = 1e-8
MODE = "cross_validation"


# ==========================================
# 1. LOAD METADATA
# ==========================================

metadata = read_metadata(
    DATA_DIR / "train-metadata.csv",
    training=True
)

test_metadata = read_metadata(
    DATA_DIR / "test-metadata.csv",
    training=False
)

# Original split, identical to CNN baseline
train_df, val_df = split_metadata(
    metadata,
    seed=SEED
)

print("\nFINAL DATA SPLIT")

print("\nTraining samples:", len(train_df))
print("Validation samples:", len(val_df))

print("\nTraining class distribution:")
print(train_df["target"].value_counts())

print("\nValidation class distribution:")
print(val_df["target"].value_counts())

# Verify patient-level separation
overlap = set(train_df["patient_id"]) & set(val_df["patient_id"])

assert len(overlap) == 0, "Patient overlap detected!"

print("\nPatient overlap:", len(overlap))


# ==========================================
# 2. ORIGINAL FEATURES
# ==========================================

# Reproduce feature selection from internal experiments
internal_train_df, _ = split_metadata(
    train_df,
    seed=SEED
)

report = analyze_metadata(internal_train_df)

original_features = [
    col for col in report["parameter"]
    if col in test_metadata.columns
]

print("\nOriginal features:", len(original_features))


# ==========================================
# 3. FEATURE ENGINEERING
# ==========================================

def extract_new_features(df):

    df = df.copy()

    # --------------------------------------
    # A. GEOMETRICAL FEATURES
    # --------------------------------------

    df["fe_circularity"] = (
        4 * np.pi * df["tbp_lv_areaMM2"]
        / (df["tbp_lv_perimeterMM"] ** 2 + EPS)
    )

    df["fe_aspect_ratio"] = (
        df["tbp_lv_minorAxisMM"]
        / (df["clin_size_long_diam_mm"] + EPS)
    )

    df["fe_relative_area"] = (
        df["tbp_lv_areaMM2"]
        / (
            np.pi
            * (df["clin_size_long_diam_mm"] / 2) ** 2
            + EPS
        )
    )

    geometry_features = [
        "fe_circularity",
        "fe_aspect_ratio",
        "fe_relative_area"
    ]

    # --------------------------------------
    # B. COLOR FEATURES
    # --------------------------------------

    df["fe_total_color_contrast"] = np.sqrt(
        df["tbp_lv_deltaA"] ** 2
        + df["tbp_lv_deltaB"] ** 2
        + df["tbp_lv_deltaL"] ** 2
    )

    df["fe_chromatic_contrast"] = np.sqrt(
        df["tbp_lv_deltaA"] ** 2
        + df["tbp_lv_deltaB"] ** 2
    )

    df["fe_relative_luminance_variation"] = (
        df["tbp_lv_stdL"]
        / (df["tbp_lv_L"].abs() + EPS)
    )

    df["fe_luminance_variation_ratio"] = (
        df["tbp_lv_stdL"]
        / (df["tbp_lv_stdLExt"].abs() + EPS)
    )

    df["fe_color_variation_contrast"] = (
        df["tbp_lv_color_std_mean"]
        * df["fe_total_color_contrast"]
    )

    color_features = [
        "fe_total_color_contrast",
        "fe_chromatic_contrast",
        "fe_relative_luminance_variation",
        "fe_luminance_variation_ratio",
        "fe_color_variation_contrast"
    ]

    # --------------------------------------
    # C. PATIENT-RELATIVE FEATURES
    # --------------------------------------

    patient_features = []

    df["fe_patient_lesion_count"] = (
        df.groupby("patient_id")["isic_id"]
        .transform("size")
    )

    patient_features.append(
        "fe_patient_lesion_count"
    )

    patient_columns = [
        "clin_size_long_diam_mm",
        "tbp_lv_areaMM2",
        "tbp_lv_H",
        "tbp_lv_deltaA",
        "tbp_lv_deltaB",
        "tbp_lv_deltaL",
        "tbp_lv_color_std_mean",
        "tbp_lv_norm_border",
        "tbp_lv_symm_2axis",
        "tbp_lv_eccentricity"
    ]

    for col in patient_columns:

        patient_mean = (
            df.groupby("patient_id")[col]
            .transform("mean")
        )

        patient_std = (
            df.groupby("patient_id")[col]
            .transform("std")
        )

        # Relative deviation
        z_name = f"fe_patient_z_{col}"

        df[z_name] = (
            (df[col] - patient_mean)
            / (patient_std + EPS)
        )

        # Absolute deviation
        abs_name = f"fe_patient_abs_z_{col}"

        df[abs_name] = df[z_name].abs()

        # Percentile within patient
        rank_name = f"fe_patient_rank_{col}"

        df[rank_name] = (
            df.groupby("patient_id")[col]
            .rank(pct=True)
        )

        patient_features.extend([
            z_name,
            abs_name,
            rank_name
        ])

    # Final feature groups
    new_features = (
        geometry_features
        + color_features
        + patient_features
    )

    df[new_features] = df[new_features].replace(
        [np.inf, -np.inf],
        np.nan
    )

    return df, new_features


# Apply feature engineering separately
train_df, new_features = extract_new_features(train_df)
val_df, _ = extract_new_features(val_df)
test_metadata, _ = extract_new_features(test_metadata)

# Final feature selection
final_features = original_features + new_features

print("\nFINAL FEATURE SUMMARY")
print("Original features:", len(original_features))
print("Engineered features:", len(new_features))
print("Total features:", len(final_features))

assert len(final_features) == 79, "Unexpected feature count!"

assert all(
    col in test_metadata.columns
    for col in final_features
), "Features missing in test metadata!"


# ==========================================
# 4. PREPARE TRAINING AND VALIDATION DATA
# ==========================================

X_train = train_df[final_features].copy()
y_train = train_df["target"]

X_val = val_df[final_features].copy()
y_val = val_df["target"]

categorical_cols = [
    col for col in final_features
    if not pd.api.types.is_numeric_dtype(X_train[col])
]

for col in categorical_cols:

    X_train[col] = (
        X_train[col].fillna("unknown").astype(str)
    )

    X_val[col] = (
        X_val[col].fillna("unknown").astype(str)
    )

print("\nCategorical features:")
print(categorical_cols)

# ==========================================
# 5. TRAINING AND EVALUATION FUNCTIONS
# ==========================================

from sklearn.model_selection import StratifiedGroupKFold


def create_model():

    return CatBoostClassifier(
        iterations=500,
        depth=4,
        learning_rate=0.03,
        l2_leaf_reg=3,
        auto_class_weights="Balanced",
        loss_function="Logloss",
        random_seed=SEED,
        task_type="CPU",
        thread_count=4,
        verbose=100,
        allow_writing_files=False
    )


def evaluate_predictions(y_true, probabilities):

    roc_auc = roc_auc_score(
        y_true, probabilities
    )

    ap = average_precision_score(
        y_true, probabilities
    )

    max_fpr = 0.2

    partial_auc = roc_auc_score(
        1 - y_true,
        1 - probabilities,
        max_fpr=max_fpr
    )

    pauc = (
        0.5 * max_fpr ** 2
        + (partial_auc - 0.5)
        * (max_fpr - 0.5 * max_fpr ** 2) / 0.5
    )

    return {
        "roc_auc": roc_auc,
        "pauc": pauc,
        "average_precision": ap
    }


# ==========================================
# 6. FINAL MODEL
# ==========================================

if MODE == "final":

    model = create_model()

    model.fit(
        X_train,
        y_train,
        cat_features=categorical_cols
    )

    probabilities = model.predict_proba(X_val)[:, 1]

    metrics = evaluate_predictions(
        y_val,
        probabilities
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model.save_model(
        str(OUTPUT_DIR / "model.cbm")
    )

    predictions = val_df[
        ["isic_id", "target", "patient_id"]
    ].copy()

    predictions["probability"] = probabilities

    predictions.to_csv(
        OUTPUT_DIR / "predictions.csv",
        index=False
    )

    pd.DataFrame([metrics]).to_csv(
        OUTPUT_DIR / "metrics.csv",
        index=False
    )

    print("\nFINAL MODEL RESULTS")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.6f}")


# ==========================================
# 7. CROSS-VALIDATION AND ENSEMBLE
# ==========================================

elif MODE == "cross_validation":

    N_FOLDS = 5

    cv = StratifiedGroupKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=SEED
    )

    groups = train_df["patient_id"]

    oof_predictions = np.full(
        len(train_df),
        np.nan
    )

    validation_counts = np.zeros(
        len(train_df),
        dtype=int
    )

    ensemble_predictions = np.zeros(
        (len(val_df), N_FOLDS)
    )

    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X_train, y_train, groups),
        start=1
    ):

        print("\n" + "=" * 80)
        print(f"TRAINING FOLD {fold}/{N_FOLDS}")
        print("=" * 80)

        X_fold_train = X_train.iloc[train_idx]
        y_fold_train = y_train.iloc[train_idx]

        X_fold_val = X_train.iloc[val_idx]
        y_fold_val = y_train.iloc[val_idx]

        train_patients = set(groups.iloc[train_idx])
        val_patients = set(groups.iloc[val_idx])

        assert not train_patients & val_patients

        assert y_fold_train.nunique() == 2
        assert y_fold_val.nunique() == 2

        print("Training samples:", len(train_idx))
        print("Validation samples:", len(val_idx))
        print("Validation malignant:", int(y_fold_val.sum()))

        model = create_model()

        model.fit(
            X_fold_train,
            y_fold_train,
            cat_features=categorical_cols
        )

        # Internal validation predictions

        fold_probabilities = model.predict_proba(
            X_fold_val
        )[:, 1]

        oof_predictions[val_idx] = fold_probabilities
        validation_counts[val_idx] += 1

        metrics = evaluate_predictions(
            y_fold_val,
            fold_probabilities
        )

        fold_results.append({
            "fold": fold,
            **metrics
        })

        print(f"\nFOLD {fold} RESULTS")

        for metric, value in metrics.items():
            print(f"{metric}: {value:.6f}")

        # Predictions on original validation set

        ensemble_predictions[:, fold - 1] = (
            model.predict_proba(X_val)[:, 1]
        )


    # ======================================
    # 8. CROSS-VALIDATION RESULTS
    # ======================================

    assert np.isfinite(oof_predictions).all()
    assert np.all(validation_counts == 1)
    assert np.isfinite(ensemble_predictions).all()

    fold_results_df = pd.DataFrame(fold_results)

    print("\n" + "=" * 80)
    print("CROSS-VALIDATION RESULTS")
    print("=" * 80)

    print(fold_results_df.to_string(index=False))

    print("\nMEAN AND STANDARD DEVIATION")

    for metric in [
        "roc_auc",
        "pauc",
        "average_precision"
    ]:

        mean = fold_results_df[metric].mean()
        std = fold_results_df[metric].std()

        print(f"{metric}: {mean:.6f} +/- {std:.6f}")

    # Out-of-fold evaluation

    oof_metrics = evaluate_predictions(
        y_train,
        oof_predictions
    )

    print("\nOUT-OF-FOLD RESULTS")

    for metric, value in oof_metrics.items():
        print(f"{metric}: {value:.6f}")


    # ======================================
    # 9. ENSEMBLE EVALUATION
    # ======================================

    probabilities = ensemble_predictions.mean(axis=1)

    ensemble_metrics = evaluate_predictions(
        y_val,
        probabilities
    )

    print("\n" + "=" * 80)
    print("ENSEMBLE RESULTS")
    print("=" * 80)

    for metric, value in ensemble_metrics.items():
        print(f"{metric}: {value:.6f}")


    # ======================================
    # 10. MODEL COMPARISON
    # ======================================

    comparison = pd.DataFrame([

        {
            "model": "ResNet50_baseline",
            "roc_auc": 0.897348,
            "pauc": 0.124035,
            "average_precision": 0.043776
        },

        {
            "model": "Logistic_regression",
            "roc_auc": 0.899341,
            "pauc": 0.128105,
            "average_precision": 0.027521
        },

        {
            "model": "CatBoost_baseline",
            "roc_auc": 0.921947,
            "pauc": 0.140526,
            "average_precision": 0.081467
        },

        {
            "model": "CatBoost_final_HP6",
            "roc_auc": 0.933866,
            "pauc": 0.148023,
            "average_precision": 0.083616
        },

        {
            "model": "CatBoost_CV_ensemble",
            **ensemble_metrics
        }

    ])

    comparison = comparison.sort_values(
        "pauc",
        ascending=False
    )

    print("\nFINAL MODEL COMPARISON")

    print(comparison.to_string(index=False))

    improvement = (
        (ensemble_metrics["pauc"] - 0.148023)
        / 0.148023 * 100
    )

    print("\nRelative improvement over HP6:")
    print(f"{improvement:.2f}%")


else:

    raise ValueError(f"Unknown MODE: {MODE}")