from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

OUTPUT_DIR = Path(
    "outputs/multimodal_fusion_extended"
)

MODEL_PATHS = {
    "ResNet50": Path(
        "results/resnet50_baseline/best_predictions.csv"
    ),
    "EfficientNet": Path(
        "results/efficientnet_b0_results/best_predictions.csv"
    ),
    "LR": Path(
        "outputs/metadata_logistic_final/final_predictions.csv"
    ),
    "CatBoost": Path(
        "outputs/metadata_phase5/final_predictions.csv"
    ),
    "XGBoost": Path(
        "outputs/metadata_xgboost_final/final_predictions.csv"
    )
}

EXPECTED_LESIONS = 71164
EXPECTED_POSITIVES = 83
EXPECTED_PATIENTS = 207


# ==========================================
# 2. EVALUATION METRICS
# ==========================================

def calculate_pauc(y_true, probabilities):

    max_fpr = 0.2

    standardized_pauc = roc_auc_score(
        1 - y_true,
        1 - probabilities,
        max_fpr=max_fpr
    )

    return (
        0.5 * max_fpr ** 2
        + (standardized_pauc - 0.5)
        * (max_fpr - 0.5 * max_fpr ** 2)
        / 0.5
    )


def evaluate_predictions(y_true, probabilities):

    return {
        "pauc": float(
            calculate_pauc(y_true, probabilities)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "average_precision": float(
            average_precision_score(
                y_true, probabilities
            )
        )
    }


# ==========================================
# 3. LOAD AND VERIFY PREDICTIONS
# ==========================================

def load_predictions(model_name, path):

    if not path.exists():
        raise FileNotFoundError(
            f"{model_name}: file not found: {path}"
        )

    df = pd.read_csv(path)

    required_columns = [
        "isic_id",
        "target",
        "probability"
    ]

    for col in required_columns:

        if col not in df.columns:
            raise ValueError(
                f"{model_name}: missing column {col}. "
                f"Available columns: {df.columns.tolist()}"
            )

    assert len(df) == EXPECTED_LESIONS
    assert df["isic_id"].notna().all()
    assert df["isic_id"].is_unique

    assert df["target"].isin([0, 1]).all()
    assert int(df["target"].sum()) == EXPECTED_POSITIVES

    assert np.isfinite(df["probability"]).all()

    assert df["probability"].between(
        0, 1
    ).all()

    columns = required_columns.copy()

    if "patient_id" in df.columns:

        assert df["patient_id"].notna().all()

        assert (
            df["patient_id"].nunique()
            == EXPECTED_PATIENTS
        )

        columns.append("patient_id")

    df = df[columns].copy()

    print(
        f"{model_name}: "
        f"{len(df)} predictions loaded"
    )

    return df


# ==========================================
# 4. ALIGN ALL MODELS
# ==========================================

def align_predictions():

    print("\nLOADING MODEL PREDICTIONS")

    loaded = {
        name: load_predictions(name, path)
        for name, path in MODEL_PATHS.items()
    }

    reference = loaded["CatBoost"].copy()

    assert "patient_id" in reference.columns

    reference = reference.rename(
        columns={"probability": "CatBoost"}
    )

    reference = reference.sort_values(
        "isic_id"
    ).reset_index(drop=True)

    for name, df in loaded.items():

        if name == "CatBoost":
            continue

        assert set(df["isic_id"]) == set(
            reference["isic_id"]
        ), f"{name}: different validation lesions"

        df = df.set_index("isic_id").loc[
            reference["isic_id"]
        ].reset_index()

        assert np.array_equal(
            df["target"].to_numpy(),
            reference["target"].to_numpy()
        ), f"{name}: target mismatch"

        if "patient_id" in df.columns:

            assert np.array_equal(
                df["patient_id"].astype(str).to_numpy(),
                reference["patient_id"].astype(str).to_numpy()
            ), f"{name}: patient mismatch"

        reference[name] = (
            df["probability"].to_numpy()
        )

        print(f"{name}: alignment verified")

    assert len(reference) == EXPECTED_LESIONS

    assert (
        reference["patient_id"].nunique()
        == EXPECTED_PATIENTS
    )

    print("\nALL MODELS SUCCESSFULLY ALIGNED")

    return reference


# ==========================================
# 5. ENSEMBLE CONFIGURATIONS
# ==========================================

# Each dictionary contains the weight
# assigned to each individual model.

ENSEMBLES = {

    # --------------------------------------
    # E1: Image-only ensemble
    # --------------------------------------

    "E1_CNN_ensemble": {
        "ResNet50": 0.5,
        "EfficientNet": 0.5
    },

    # --------------------------------------
    # E2: Original metadata ensemble
    # --------------------------------------

    "E2_Metadata_LR_CatBoost": {
        "LR": 0.5,
        "CatBoost": 0.5
    },

    # --------------------------------------
    # E3: Extended metadata ensemble
    # --------------------------------------

    "E3_Metadata_all": {
        "LR": 1 / 3,
        "CatBoost": 1 / 3,
        "XGBoost": 1 / 3
    },

    # --------------------------------------
    # E4: Original multimodal ensemble
    # --------------------------------------

    "E4_ResNet_Metadata": {
        "ResNet50": 0.5,
        "LR": 0.25,
        "CatBoost": 0.25
    },

    # --------------------------------------
    # E5: EfficientNet + metadata
    # --------------------------------------

    "E5_EfficientNet_Metadata": {
        "EfficientNet": 0.5,
        "LR": 0.25,
        "CatBoost": 0.25
    },

    # --------------------------------------
    # E6: Both CNNs + LR + CatBoost
    # --------------------------------------

    "E6_BothCNN_Metadata": {
        "ResNet50": 0.25,
        "EfficientNet": 0.25,
        "LR": 0.25,
        "CatBoost": 0.25
    },

    # --------------------------------------
    # E7: All five models
    # --------------------------------------

    "E7_All_models": {
        "ResNet50": 0.25,
        "EfficientNet": 0.25,
        "LR": 0.5 / 3,
        "CatBoost": 0.5 / 3,
        "XGBoost": 0.5 / 3
    },

    # --------------------------------------
    # E8: ResNet50 + all metadata models
    # --------------------------------------

    "E8_ResNet_AllMetadata": {
        "ResNet50": 0.5,
        "LR": 0.5 / 3,
        "CatBoost": 0.5 / 3,
        "XGBoost": 0.5 / 3
    },

    # --------------------------------------
    # E9: EfficientNet + all metadata models
    # --------------------------------------

    "E9_EfficientNet_AllMetadata": {
        "EfficientNet": 0.5,
        "LR": 0.5 / 3,
        "CatBoost": 0.5 / 3,
        "XGBoost": 0.5 / 3
    }
}


# ==========================================
# 6. CREATE ENSEMBLE PREDICTIONS
# ==========================================

def create_ensembles(predictions):

    model_names = list(MODEL_PATHS)

    probabilities = predictions[
        model_names
    ].copy()

    ranks = probabilities.rank(
        method="average",
        pct=True
    )

    all_predictions = predictions.copy()

    for ensemble_name, weights in ENSEMBLES.items():

        assert np.isclose(
            sum(weights.values()), 1.0
        )

        assert all(
            weight >= 0
            for weight in weights.values()
        )

        probability_prediction = np.zeros(
            len(predictions)
        )

        rank_prediction = np.zeros(
            len(predictions)
        )

        for model_name, weight in weights.items():

            probability_prediction += (
                weight
                * probabilities[model_name].to_numpy()
            )

            rank_prediction += (
                weight
                * ranks[model_name].to_numpy()
            )

        all_predictions[
            ensemble_name + "_probability"
        ] = probability_prediction

        all_predictions[
            ensemble_name + "_rank"
        ] = rank_prediction

    return all_predictions


# ==========================================
# 7. EVALUATE ALL MODELS
# ==========================================

def evaluate_all(predictions):

    y_true = predictions["target"].to_numpy()

    excluded = [
        "isic_id",
        "patient_id",
        "target"
    ]

    model_columns = [
        col for col in predictions.columns
        if col not in excluded
    ]

    results = []

    for model_name in model_columns:

        scores = predictions[
            model_name
        ].to_numpy()

        metrics = evaluate_predictions(
            y_true,
            scores
        )

        if model_name in MODEL_PATHS:

            method = "individual"

        elif model_name.endswith("_probability"):

            method = "probability"

        else:

            method = "rank"

        results.append({
            "model": model_name,
            "method": method,
            **metrics
        })

    results = pd.DataFrame(results)

    # Reference scores
    references = results.set_index("model")["pauc"]

    results["delta_vs_ResNet50"] = (
        results["pauc"]
        - references["ResNet50"]
    )

    results["delta_vs_CatBoost"] = (
        results["pauc"]
        - references["CatBoost"]
    )

    results["delta_vs_metadata_ensemble"] = (
        results["pauc"]
        - references[
            "E2_Metadata_LR_CatBoost_probability"
        ]
    )

    results["delta_vs_previous_multimodal"] = (
        results["pauc"]
        - references[
            "E4_ResNet_Metadata_probability"
        ]
    )

    return results.sort_values(
        "pauc",
        ascending=False
    ).reset_index(drop=True)


# ==========================================
# 8. VERIFY PREVIOUS RESULTS
# ==========================================

def verify_previous_results(results):

    expected = {
        "ResNet50": 0.124035,
        "EfficientNet": 0.114602,
        "LR": 0.148945,
        "CatBoost": 0.150254,
        "XGBoost": 0.143160,
        "E2_Metadata_LR_CatBoost_probability": 0.157040,
        "E4_ResNet_Metadata_probability": 0.157214
    }

    observed = results.set_index(
        "model"
    )["pauc"]

    print("\nVERIFYING PREVIOUS RESULTS")

    for name, expected_pauc in expected.items():

        actual_pauc = observed[name]

        assert np.isclose(
            actual_pauc,
            expected_pauc,
            atol=0.00001,
            rtol=0
        ), (
            f"{name}: unexpected pAUC. "
            f"Expected {expected_pauc}, "
            f"obtained {actual_pauc}"
        )

        print(
            f"{name}: "
            f"{actual_pauc:.6f} verified"
        )


# ==========================================
# 9. FILE HASHES
# ==========================================

def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


# ==========================================
# 10. MAIN
# ==========================================

def main():

    if OUTPUT_DIR.exists() and any(
        OUTPUT_DIR.iterdir()
    ):
        raise FileExistsError(
            f"{OUTPUT_DIR} already contains results. "
            "Existing results will not be overwritten."
        )

    # Load and align predictions

    predictions = align_predictions()

    # Create all ensemble combinations

    predictions = create_ensembles(
        predictions
    )

    # Evaluate individual models and ensembles

    results = evaluate_all(
        predictions
    )

    assert len(results) == 23

    # Reproduce previously obtained results

    verify_previous_results(results)

    # Create output directory

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save results

    results.to_csv(
        OUTPUT_DIR / "fusion_results.csv",
        index=False
    )

    predictions.to_csv(
        OUTPUT_DIR / "fusion_predictions.csv",
        index=False
    )

    # --------------------------------------
    # Correlation between individual models
    # --------------------------------------

    individual_predictions = predictions[
        list(MODEL_PATHS)
    ]

    pearson = individual_predictions.corr(
        method="pearson"
    )

    spearman = individual_predictions.corr(
        method="spearman"
    )

    pearson.to_csv(
        OUTPUT_DIR / "pearson_correlation.csv"
    )

    spearman.to_csv(
        OUTPUT_DIR / "spearman_correlation.csv"
    )

    # --------------------------------------
    # Save experiment configuration
    # --------------------------------------

    configuration = {

        "model_paths": {
            name: str(path)
            for name, path in MODEL_PATHS.items()
        },

        "prediction_file_hashes": {
            name: file_hash(path)
            for name, path in MODEL_PATHS.items()
        },

        "ensembles": ENSEMBLES,

        "fusion_methods": [
            "probability",
            "rank"
        ],

        "n_lesions": len(predictions),

        "n_patients": int(
            predictions["patient_id"].nunique()
        ),

        "n_malignant": int(
            predictions["target"].sum()
        ),

        "independent_test_set": False,

        "bootstrap_performed": False
    }

    with open(
        OUTPUT_DIR / "configuration.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            configuration,
            file,
            indent=4
        )

    # --------------------------------------
    # Print final results
    # --------------------------------------

    print("\n" + "=" * 90)
    print("ALL MODEL AND ENSEMBLE RESULTS")
    print("=" * 90)

    print(
        results.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nPEARSON CORRELATION")
    print(pearson.round(4))

    print("\nSPEARMAN CORRELATION")
    print(spearman.round(4))

    print("\nBEST OVERALL CONFIGURATION")

    print(
        results.head(1).to_string(
            index=False
        )
    )

    print(
        "\nNote: these are exploratory results "
        "on the previously used validation set."
    )

    print(
        f"\nResults saved in: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()