
from pathlib import Path
from itertools import combinations
import hashlib
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = ROOT / "outputs" / "multimodal_fusion_densenet"

MODEL_PATHS = {
    "ResNet50": (
        ROOT / "results" / "resnet50_baseline"
        / "best_predictions.csv"
    ),
    "EfficientNet": (
        ROOT / "results" / "efficientnet_b0_results"
        / "best_predictions.csv"
    ),
    "DenseNet": (
        ROOT / "results" / "DenseNet"
        / "best_predictions_DenseNet.csv"
    ),
    "LR": (
        ROOT / "outputs" / "metadata_logistic_final"
        / "final_predictions.csv"
    ),
    "CatBoost": (
        ROOT / "outputs" / "metadata_phase5"
        / "final_predictions.csv"
    ),
    "XGBoost": (
        ROOT / "outputs" / "metadata_xgboost_final"
        / "final_predictions.csv"
    ),
}

IMAGE_MODELS = [
    "ResNet50",
    "EfficientNet",
    "DenseNet",
]

METADATA_MODELS = [
    "LR",
    "CatBoost",
    "XGBoost",
]

EXPECTED_PAUC = {
    "ResNet50": 0.124035,
    "EfficientNet": 0.114594,
    "DenseNet": 0.131669,
    "LR": 0.148945,
    "CatBoost": 0.150254,
    "XGBoost": 0.143160,
}

EXPECTED_LESIONS = 71164
EXPECTED_PATIENTS = 207
EXPECTED_MALIGNANT = 83

IMAGE_WEIGHT = 0.5
METADATA_WEIGHT = 0.5

PAUC_TOLERANCE = 1e-5


# ============================================================
# 2. EVALUATION METRICS
# ============================================================

def calculate_pauc(y_true, probabilities, min_tpr=0.8):
    max_fpr = 1.0 - min_tpr

    standardized_pauc = roc_auc_score(
        1 - y_true,
        1 - probabilities,
        max_fpr=max_fpr,
    )

    min_area = 0.5 * max_fpr**2
    max_area = max_fpr

    pauc = min_area + (
        (standardized_pauc - 0.5) / 0.5
    ) * (max_area - min_area)

    return float(pauc)


def calculate_metrics(y_true, probabilities):
    return {
        "pauc": calculate_pauc(y_true, probabilities),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "average_precision": average_precision_score(
            y_true, probabilities
        ),
    }


# ============================================================
# 3. LOAD AND VALIDATE PREDICTIONS
# ============================================================

def load_predictions(model_name, path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing file for {model_name}: {path}"
        )

    df = pd.read_csv(path)

    required_columns = {
        "isic_id",
        "target",
        "probability",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"{model_name}: missing columns {missing}"
        )

    if df[list(required_columns)].isna().any().any():
        raise ValueError(
            f"{model_name}: missing values"
        )

    if df["isic_id"].duplicated().any():
        raise ValueError(
            f"{model_name}: duplicate ISIC IDs"
        )

    if len(df) != EXPECTED_LESIONS:
        raise ValueError(
            f"{model_name}: unexpected number of lesions"
        )

    if not df["target"].isin([0, 1]).all():
        raise ValueError(
            f"{model_name}: invalid targets"
        )

    if int(df["target"].sum()) != EXPECTED_MALIGNANT:
        raise ValueError(
            f"{model_name}: unexpected malignant count"
        )

    probabilities = df["probability"].to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise ValueError(
            f"{model_name}: non-finite probabilities"
        )

    if not np.all(
        (probabilities >= 0) & (probabilities <= 1)
    ):
        raise ValueError(
            f"{model_name}: probabilities outside [0, 1]"
        )

    if "patient_id" in df.columns:
        if df["patient_id"].isna().any():
            raise ValueError(
                f"{model_name}: missing patient IDs"
            )

        if df["patient_id"].nunique() != EXPECTED_PATIENTS:
            raise ValueError(
                f"{model_name}: unexpected patient count"
            )

    df = df.sort_values("isic_id").reset_index(drop=True)

    print(f"Loaded {model_name}: {len(df)} lesions")

    return df


# ============================================================
# 4. GENERATE MODEL SUBSETS
# ============================================================

def generate_subsets(models, min_size=1):
    return [
        subset
        for size in range(min_size, len(models) + 1)
        for subset in combinations(models, size)
    ]


def combination_name(models):
    return "+".join(models)


# ============================================================
# 5. FUSION METHODS
# ============================================================

def rank_transform(probabilities):
    return pd.Series(probabilities).rank(
        method="average",
        pct=True,
    ).to_numpy()


def average_predictions(models, prediction_dict):
    return np.mean(
        [prediction_dict[model] for model in models],
        axis=0,
    )


def multimodal_predictions(
    image_models,
    metadata_models,
    prediction_dict,
):
    image_predictions = average_predictions(
        image_models,
        prediction_dict,
    )

    metadata_predictions = average_predictions(
        metadata_models,
        prediction_dict,
    )

    return (
        IMAGE_WEIGHT * image_predictions
        + METADATA_WEIGHT * metadata_predictions
    )


# ============================================================
# 6. MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 70)
    print("EXTENDED MULTIMODAL FUSION WITH DENSENET")
    print("=" * 70)

    # Prevent overwriting previous experiments
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}"
        )

    # --------------------------------------------------------
    # Load all prediction files
    # --------------------------------------------------------

    dataframes = {
        name: load_predictions(name, path)
        for name, path in MODEL_PATHS.items()
    }

    reference = dataframes["CatBoost"]

    if "patient_id" not in reference.columns:
        raise ValueError(
            "Reference model must contain patient IDs"
        )

    y_true = reference["target"].to_numpy(dtype=int)

    patient_ids = reference["patient_id"].to_numpy()

    isic_ids = reference["isic_id"].to_numpy()

    predictions = {}

    # --------------------------------------------------------
    # Verify identical validation sets
    # --------------------------------------------------------

    print("\nChecking validation set alignment...")

    for name, df in dataframes.items():

        if not np.array_equal(
            df["isic_id"].to_numpy(), isic_ids
        ):
            raise ValueError(
                f"{name}: ISIC IDs do not match"
            )

        if not np.array_equal(
            df["target"].to_numpy(), y_true
        ):
            raise ValueError(
                f"{name}: targets do not match"
            )

        if "patient_id" in df.columns:
            if not np.array_equal(
                df["patient_id"].to_numpy(),
                patient_ids,
            ):
                raise ValueError(
                    f"{name}: patient IDs do not match"
                )
        else:
            print(
                f"Note: {name} has no patient_id column. "
                "Patient IDs inherited through matching ISIC IDs."
            )

        predictions[name] = df["probability"].to_numpy(
            dtype=float
        )

        print(f"{name}: alignment verified")

    print("\nValidation set:")
    print(f"Lesions: {len(y_true)}")
    print(f"Patients: {len(np.unique(patient_ids))}")
    print(f"Malignant lesions: {y_true.sum()}")

    # --------------------------------------------------------
    # Check individual model performance
    # --------------------------------------------------------

    print("\nChecking individual model performance...")

    for name, probabilities in predictions.items():

        actual = calculate_pauc(y_true, probabilities)
        expected = EXPECTED_PAUC[name]

        print(
            f"{name:15s} "
            f"Actual: {actual:.6f} "
            f"Expected: {expected:.6f}"
        )

        if not np.isclose(
            actual,
            expected,
            atol=PAUC_TOLERANCE,
            rtol=0,
        ):
            raise ValueError(
                f"{name}: pAUC does not match expected value"
            )

    # --------------------------------------------------------
    # Prepare rank predictions
    # --------------------------------------------------------

    rank_predictions = {
        name: rank_transform(probabilities)
        for name, probabilities in predictions.items()
    }

    fusion_methods = {
        "probability": predictions,
        "rank": rank_predictions,
    }

    results = []

    saved_predictions = {
        "isic_id": isic_ids,
        "patient_id": patient_ids,
        "target": y_true,
    }

    def evaluate(
        name,
        category,
        method,
        probabilities,
        image_models=(),
        metadata_models=(),
    ):
        metrics = calculate_metrics(
            y_true,
            probabilities,
        )

        results.append({
            "model": name,
            "category": category,
            "method": method,
            "image_models": combination_name(image_models),
            "metadata_models": combination_name(
                metadata_models
            ),
            "n_image_models": len(image_models),
            "n_metadata_models": len(metadata_models),
            "contains_densenet": (
                "DenseNet" in image_models
            ),
            **metrics,
        })

        saved_predictions[name] = probabilities

    # --------------------------------------------------------
    # A. Individual models
    # --------------------------------------------------------

    print("\nA. Evaluating individual models...")

    for name, probabilities in predictions.items():

        evaluate(
            name=name,
            category="individual",
            method="original",
            probabilities=probabilities,
            image_models=(
                (name,) if name in IMAGE_MODELS else ()
            ),
            metadata_models=(
                (name,) if name in METADATA_MODELS else ()
            ),
        )

    # --------------------------------------------------------
    # B. Image-only ensembles
    # --------------------------------------------------------

    print("B. Evaluating image ensembles...")

    for subset in generate_subsets(
        IMAGE_MODELS, min_size=2
    ):
        for method, prediction_dict in fusion_methods.items():

            probabilities = average_predictions(
                subset,
                prediction_dict,
            )

            evaluate(
                name=f"{combination_name(subset)}_{method}",
                category="image_ensemble",
                method=method,
                probabilities=probabilities,
                image_models=subset,
            )

    # --------------------------------------------------------
    # C. Metadata-only ensembles
    # --------------------------------------------------------

    print("C. Evaluating metadata ensembles...")

    for subset in generate_subsets(
        METADATA_MODELS, min_size=2
    ):
        for method, prediction_dict in fusion_methods.items():

            probabilities = average_predictions(
                subset,
                prediction_dict,
            )

            evaluate(
                name=f"{combination_name(subset)}_{method}",
                category="metadata_ensemble",
                method=method,
                probabilities=probabilities,
                metadata_models=subset,
            )

    # --------------------------------------------------------
    # D. All multimodal combinations
    # --------------------------------------------------------

    print("D. Evaluating multimodal ensembles...")

    image_subsets = generate_subsets(IMAGE_MODELS)
    metadata_subsets = generate_subsets(METADATA_MODELS)

    for image_subset in image_subsets:
        for metadata_subset in metadata_subsets:
            for method, prediction_dict in fusion_methods.items():

                probabilities = multimodal_predictions(
                    image_subset,
                    metadata_subset,
                    prediction_dict,
                )

                name = (
                    f"IMG[{combination_name(image_subset)}]"
                    f"_META[{combination_name(metadata_subset)}]"
                    f"_{method}"
                )

                evaluate(
                    name=name,
                    category="multimodal",
                    method=method,
                    probabilities=probabilities,
                    image_models=image_subset,
                    metadata_models=metadata_subset,
                )

    # --------------------------------------------------------
    # 7. Organize results
    # --------------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "pauc",
        ascending=False,
    ).reset_index(drop=True)

    if len(results_df) != 120:
        raise RuntimeError(
            f"Expected 120 evaluations, got {len(results_df)}"
        )

    densenet_results = results_df[
        results_df["contains_densenet"]
    ].copy()

    multimodal_results = results_df[
        results_df["category"] == "multimodal"
    ].copy()

    individual_results = results_df[
        results_df["category"] == "individual"
    ].copy()

    image_results = results_df[
        results_df["category"] == "image_ensemble"
    ].copy()

    metadata_results = results_df[
        results_df["category"] == "metadata_ensemble"
    ].copy()

    # --------------------------------------------------------
    # 8. Correlation analysis
    # --------------------------------------------------------

    prediction_df = pd.DataFrame(predictions)

    pearson = prediction_df.corr(method="pearson")
    spearman = prediction_df.corr(method="spearman")

    # --------------------------------------------------------
    # 9. Save results
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    results_df.to_csv(
        OUTPUT_DIR / "fusion_results.csv",
        index=False,
    )

    densenet_results.to_csv(
        OUTPUT_DIR / "densenet_results.csv",
        index=False,
    )

    multimodal_results.to_csv(
        OUTPUT_DIR / "multimodal_results.csv",
        index=False,
    )

    individual_results.to_csv(
        OUTPUT_DIR / "individual_results.csv",
        index=False,
    )

    image_results.to_csv(
        OUTPUT_DIR / "image_ensemble_results.csv",
        index=False,
    )

    metadata_results.to_csv(
        OUTPUT_DIR / "metadata_ensemble_results.csv",
        index=False,
    )

    pd.DataFrame(saved_predictions).to_csv(
        OUTPUT_DIR / "fusion_predictions.csv",
        index=False,
    )

    pearson.to_csv(
        OUTPUT_DIR / "pearson_correlation.csv"
    )

    spearman.to_csv(
        OUTPUT_DIR / "spearman_correlation.csv"
    )

    # Save configuration and input file hashes
    configuration = {
        "image_models": IMAGE_MODELS,
        "metadata_models": METADATA_MODELS,
        "image_weight": IMAGE_WEIGHT,
        "metadata_weight": METADATA_WEIGHT,
        "fusion_methods": ["probability", "rank"],
        "rank_method": "average percentile rank",
        "min_tpr": 0.8,
        "n_lesions": len(y_true),
        "n_patients": len(np.unique(patient_ids)),
        "n_malignant": int(y_true.sum()),
        "n_evaluations": len(results_df),
        "model_paths": {
            name: str(path.relative_to(ROOT))
            for name, path in MODEL_PATHS.items()
        },
        "input_sha256": {
            name: hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for name, path in MODEL_PATHS.items()
        },
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "evaluation_type": "exploratory validation",
    }

    with open(
        OUTPUT_DIR / "configuration.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(configuration, file, indent=4)

    # --------------------------------------------------------
    # 10. Print results
    # --------------------------------------------------------

    display_columns = [
        "model",
        "pauc",
        "roc_auc",
        "average_precision",
    ]

    print("\n" + "=" * 70)
    print("INDIVIDUAL MODELS")
    print("=" * 70)

    print(
        individual_results[display_columns]
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("BEST IMAGE ENSEMBLES")
    print("=" * 70)

    print(
        image_results[display_columns]
        .head(10)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("BEST MULTIMODAL ENSEMBLES")
    print("=" * 70)

    print(
        multimodal_results[display_columns]
        .head(15)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("BEST COMBINATIONS CONTAINING DENSENET")
    print("=" * 70)

    print(
        densenet_results[display_columns]
        .head(15)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("TOP 20 OVERALL RESULTS")
    print("=" * 70)

    print(
        results_df[display_columns]
        .head(20)
        .to_string(index=False)
    )

    print("\nPEARSON CORRELATION")
    print(pearson.round(4))

    print("\nSPEARMAN CORRELATION")
    print(spearman.round(4))

    print(f"\nTotal evaluations: {len(results_df)}")
    print(f"Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
