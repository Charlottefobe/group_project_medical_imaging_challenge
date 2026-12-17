from pathlib import Path
from itertools import product
import json
import hashlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from multimodal_fusion_efficientnetv2 import (
    load_predictions,
    calculate_pauc,
    calculate_metrics,
    rank_transform,
    MODEL_PATHS,
    sha256_file
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = (
    ROOT / "outputs/multimodal_fusion_weight_optimization"
)

BASELINE_PAUC = 0.164539

PAUC_TOLERANCE = 1e-5

SELECTED_MODELS = [
    "DenseNet",
    "EfficientNetV2",
    "LR",
    "XGBoost"
]

# Metadata weight: 40% to 80%, step 2%

METADATA_WEIGHTS = [
    i / 100 for i in range(40, 81, 2)
]

# EfficientNetV2 weight within image ensemble

V2_WEIGHTS = [
    i / 100 for i in range(30, 71, 5)
]

# XGBoost weight within metadata ensemble

XGB_WEIGHTS = [
    i / 100 for i in range(30, 71, 5)
]


# ============================================================
# 2. WEIGHTED RANK FUSION
# ============================================================

def weighted_fusion(
    ranks,
    metadata_weight,
    v2_weight,
    xgb_weight
):

    image_weight = 1 - metadata_weight

    image_scores = (
        (1 - v2_weight) * ranks["DenseNet"]
        + v2_weight * ranks["EfficientNetV2"]
    )

    metadata_scores = (
        (1 - xgb_weight) * ranks["LR"]
        + xgb_weight * ranks["XGBoost"]
    )

    fusion_scores = (
        image_weight * image_scores
        + metadata_weight * metadata_scores
    )

    return fusion_scores


def individual_weights(
    metadata_weight,
    v2_weight,
    xgb_weight
):

    image_weight = 1 - metadata_weight

    return {
        "weight_densenet":
            image_weight * (1 - v2_weight),

        "weight_efficientnetv2":
            image_weight * v2_weight,

        "weight_lr":
            metadata_weight * (1 - xgb_weight),

        "weight_xgboost":
            metadata_weight * xgb_weight
    }


# ============================================================
# 3. MAIN EXPERIMENT
# ============================================================

def main():

    if OUTPUT_DIR.exists():

        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}"
        )

    # Load and verify the original validation predictions

    reference, y_true, predictions = load_predictions()

    # Convert selected model predictions to percentile ranks

    ranks = {
        model: rank_transform(predictions[model])
        for model in SELECTED_MODELS
    }

    # --------------------------------------------------------
    # Reproduce original best multimodal model
    # --------------------------------------------------------

    baseline_predictions = weighted_fusion(
        ranks=ranks,
        metadata_weight=0.6,
        v2_weight=0.5,
        xgb_weight=0.5
    )

    baseline_metrics = calculate_metrics(
        y_true,
        baseline_predictions
    )

    print("\nBASELINE MODEL")

    for name, value in baseline_metrics.items():
        print(f"{name}: {value:.8f}")

    assert abs(
        baseline_metrics["pauc"] - BASELINE_PAUC
    ) <= PAUC_TOLERANCE, (
        "Original best multimodal model was not reproduced"
    )

    print("\nOriginal best model reproduced successfully")

    OUTPUT_DIR.mkdir(parents=True)

    # --------------------------------------------------------
    # Generate all weight configurations
    # --------------------------------------------------------

    configurations = list(
        product(
            METADATA_WEIGHTS,
            V2_WEIGHTS,
            XGB_WEIGHTS
        )
    )

    assert len(configurations) == 1701

    results = []

    best_result = None
    best_predictions = None

    print("\nStarting weight optimization")
    print("Configurations:", len(configurations))

    # --------------------------------------------------------
    # Evaluate all configurations
    # --------------------------------------------------------

    for index, config in enumerate(
        configurations,
        start=1
    ):

        metadata_weight, v2_weight, xgb_weight = config

        scores = weighted_fusion(
            ranks,
            metadata_weight,
            v2_weight,
            xgb_weight
        )

        weights = individual_weights(
            metadata_weight,
            v2_weight,
            xgb_weight
        )

        assert np.isclose(
            sum(weights.values()),
            1.0
        )

        row = {
            "method": "rank",

            "image_weight":
                1 - metadata_weight,

            "metadata_weight":
                metadata_weight,

            "v2_within_image":
                v2_weight,

            "xgb_within_metadata":
                xgb_weight
        }

        row.update(weights)

        row.update(
            calculate_metrics(
                y_true,
                scores
            )
        )

        row["delta_pauc"] = (
            row["pauc"] - baseline_metrics["pauc"]
        )

        results.append(row)

        if (
            best_result is None
            or row["pauc"] > best_result["pauc"]
        ):

            best_result = row.copy()

            best_predictions = scores.copy()

            print(
                f"New best pAUC: {row['pauc']:.6f} | "
                f"Metadata: {metadata_weight:.2f} | "
                f"V2: {v2_weight:.2f} | "
                f"XGB: {xgb_weight:.2f}"
            )

        if index % 100 == 0:

            print(
                f"Completed {index}/{len(configurations)}"
            )

    # ========================================================
    # 4. ORGANIZE RESULTS
    # ========================================================

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "pauc",
        ascending=False
    ).reset_index(drop=True)

    assert len(results_df) == 1701

    # Check that the original weights were included

    baseline_row = results_df[
        np.isclose(
            results_df["metadata_weight"], 0.6
        )
        & np.isclose(
            results_df["v2_within_image"], 0.5
        )
        & np.isclose(
            results_df["xgb_within_metadata"], 0.5
        )
    ]

    assert len(baseline_row) == 1

    assert np.isclose(
        baseline_row.iloc[0]["pauc"],
        baseline_metrics["pauc"]
    )

    assert (
        best_result["pauc"]
        >= baseline_metrics["pauc"] - 1e-12
    )

    # --------------------------------------------------------
    # Best result for each parameter
    # --------------------------------------------------------

    best_per_metadata_weight = (
        results_df
        .groupby("metadata_weight", as_index=False)
        .head(1)
        .sort_values("metadata_weight")
    )

    best_per_v2_weight = (
        results_df
        .groupby("v2_within_image", as_index=False)
        .head(1)
        .sort_values("v2_within_image")
    )

    best_per_xgb_weight = (
        results_df
        .groupby("xgb_within_metadata", as_index=False)
        .head(1)
        .sort_values("xgb_within_metadata")
    )

    # --------------------------------------------------------
    # Compare baseline and optimized model
    # --------------------------------------------------------

    comparison = pd.DataFrame([
        {
            "model": "Original rank fusion",
            **baseline_row.iloc[0].to_dict()
        },
        {
            "model": "Optimized rank fusion",
            **best_result
        }
    ])

    delta_pauc = (
        best_result["pauc"]
        - baseline_metrics["pauc"]
    )

    relative_improvement = (
        100 * delta_pauc
        / baseline_metrics["pauc"]
    )

    # ========================================================
    # 5. SAVE RESULTS
    # ========================================================

    tables = {
        "weight_optimization_results":
            results_df,

        "top20_results":
            results_df.head(20),

        "baseline_vs_optimized":
            comparison,

        "best_per_metadata_weight":
            best_per_metadata_weight,

        "best_per_v2_weight":
            best_per_v2_weight,

        "best_per_xgb_weight":
            best_per_xgb_weight
    }

    for name, table in tables.items():

        table.to_csv(
            OUTPUT_DIR / f"{name}.csv",
            index=False
        )

    # Save predictions for later statistical comparison

    prediction_output = reference[
        ["isic_id", "patient_id", "target"]
    ].copy()

    prediction_output["baseline_rank_fusion"] = (
        baseline_predictions
    )

    prediction_output["optimized_rank_fusion"] = (
        best_predictions
    )

    prediction_output.to_csv(
        OUTPUT_DIR / "best_predictions.csv",
        index=False
    )

    # ========================================================
    # 6. PLOTS
    # ========================================================

    # --------------------------------------------------------
    # Best pAUC versus metadata weight
    # --------------------------------------------------------

    plt.figure(figsize=(9, 5))

    plt.plot(
        best_per_metadata_weight["metadata_weight"],
        best_per_metadata_weight["pauc"],
        marker="o",
        color="#16849b",
        label="Optimized within-modality weights"
    )

    # Equal weights within each modality

    equal_internal_weights = results_df[
        np.isclose(
            results_df["v2_within_image"], 0.5
        )
        & np.isclose(
            results_df["xgb_within_metadata"], 0.5
        )
    ].sort_values("metadata_weight")

    plt.plot(
        equal_internal_weights["metadata_weight"],
        equal_internal_weights["pauc"],
        marker="s",
        color="#5281bd",
        label="Equal within-modality weights"
    )

    plt.axhline(
        baseline_metrics["pauc"],
        color="black",
        linestyle="--",
        label="Original best"
    )

    plt.axhline(
        0.165,
        color="#d97706",
        linestyle=":",
        label="Target pAUC"
    )

    plt.xlabel("Metadata weight")
    plt.ylabel("Validation pAUC")
    plt.title("Fine-grained weight optimization")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "metadata_weight_optimization.png",
        dpi=200
    )

    plt.close()

    # --------------------------------------------------------
    # Best pAUC versus EfficientNetV2 weight
    # --------------------------------------------------------

    plt.figure(figsize=(8, 5))

    plt.plot(
        best_per_v2_weight["v2_within_image"],
        best_per_v2_weight["pauc"],
        marker="o",
        color="#5281bd"
    )

    plt.axhline(
        baseline_metrics["pauc"],
        color="black",
        linestyle="--"
    )

    plt.xlabel("EfficientNetV2 weight within image ensemble")
    plt.ylabel("Best validation pAUC")
    plt.title("EfficientNetV2 weight optimization")
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "v2_weight_optimization.png",
        dpi=200
    )

    plt.close()

    # --------------------------------------------------------
    # Best pAUC versus XGBoost weight
    # --------------------------------------------------------

    plt.figure(figsize=(8, 5))

    plt.plot(
        best_per_xgb_weight["xgb_within_metadata"],
        best_per_xgb_weight["pauc"],
        marker="o",
        color="#16849b"
    )

    plt.axhline(
        baseline_metrics["pauc"],
        color="black",
        linestyle="--"
    )

    plt.xlabel("XGBoost weight within metadata ensemble")
    plt.ylabel("Best validation pAUC")
    plt.title("XGBoost weight optimization")
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "xgb_weight_optimization.png",
        dpi=200
    )

    plt.close()

    # --------------------------------------------------------
    # Heatmap at best metadata weight
    # --------------------------------------------------------

    heatmap_data = results_df[
        np.isclose(
            results_df["metadata_weight"],
            best_result["metadata_weight"]
        )
    ]

    heatmap = heatmap_data.pivot(
        index="xgb_within_metadata",
        columns="v2_within_image",
        values="pauc"
    ).sort_index().sort_index(axis=1)

    fig, ax = plt.subplots(figsize=(10, 8))

    im = ax.imshow(
        heatmap.to_numpy(),
        cmap="viridis",
        origin="lower",
        aspect="auto"
    )

    ax.set_xticks(
        np.arange(len(heatmap.columns))
    )

    ax.set_xticklabels([
        f"{v:.0%}" for v in heatmap.columns
    ])

    ax.set_yticks(
        np.arange(len(heatmap.index))
    )

    ax.set_yticklabels([
        f"{v:.0%}" for v in heatmap.index
    ])

    for i in range(len(heatmap.index)):

        for j in range(len(heatmap.columns)):

            value = heatmap.iloc[i, j]

            normalized = im.norm(value)

            ax.text(
                j,
                i,
                f"{value:.5f}",
                ha="center",
                va="center",
                fontsize=8,
                color=(
                    "white"
                    if normalized < 0.5
                    else "black"
                )
            )

    ax.set_xlabel(
        "EfficientNetV2 weight within image ensemble"
    )

    ax.set_ylabel(
        "XGBoost weight within metadata ensemble"
    )

    ax.set_title(
        "Weight optimization at metadata weight "
        f"{best_result['metadata_weight']:.0%}"
    )

    fig.colorbar(
        im,
        ax=ax,
        label="Validation pAUC"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "weight_heatmap.png",
        dpi=200
    )

    plt.close()

    # ========================================================
    # 7. REPRODUCIBILITY
    # ========================================================

    configuration = {
        "selected_models": SELECTED_MODELS,

        "method": "rank",

        "metadata_weights": METADATA_WEIGHTS,

        "v2_within_image_weights": V2_WEIGHTS,

        "xgb_within_metadata_weights": XGB_WEIGHTS,

        "number_of_configurations": len(results_df),

        "validation_lesions": len(reference),

        "validation_patients": int(
            reference["patient_id"].nunique()
        ),

        "validation_malignant": int(y_true.sum()),

        "baseline_metrics": baseline_metrics,

        "best_result": best_result,

        "delta_pauc": float(delta_pauc),

        "relative_improvement_percent":
            float(relative_improvement),

        "model_paths": {
            name: str(MODEL_PATHS[name])
            for name in SELECTED_MODELS
        },

        "file_hashes": {
            name: sha256_file(MODEL_PATHS[name])
            for name in SELECTED_MODELS
        },

        "script_hash": sha256_file(
            Path(__file__)
        ),

        "imported_script_hash": sha256_file(
            ROOT / "multimodal_fusion_efficientnetv2.py"
        ),

        "focal_loss_included": False,

        "exploratory_validation": True
    }

    with open(
        OUTPUT_DIR / "configuration.json",
        "w"
    ) as file:

        json.dump(
            configuration,
            file,
            indent=4
        )

    # ========================================================
    # 8. PRINT RESULTS
    # ========================================================

    print("\n" + "=" * 70)
    print("BASELINE VS OPTIMIZED")
    print("=" * 70)

    print(
        comparison[
            [
                "model",
                "pauc",
                "roc_auc",
                "average_precision"
            ]
        ].to_string(index=False)
    )

    print(f"\nDelta pAUC: {delta_pauc:+.6f}")

    print(
        f"Relative improvement: "
        f"{relative_improvement:+.2f}%"
    )

    print("\nBEST INDIVIDUAL MODEL WEIGHTS")

    for name in [
        "weight_densenet",
        "weight_efficientnetv2",
        "weight_lr",
        "weight_xgboost"
    ]:

        print(
            f"{name:25s}: "
            f"{best_result[name]:.2%}"
        )

    print("\n" + "=" * 70)
    print("TOP 20 CONFIGURATIONS")
    print("=" * 70)

    print(
        results_df.head(20).to_string(index=False)
    )

    print("\nBEST PER METADATA WEIGHT")

    print(
        best_per_metadata_weight[
            [
                "metadata_weight",
                "v2_within_image",
                "xgb_within_metadata",
                "pauc"
            ]
        ].to_string(index=False)
    )

    # Check whether the optimum is on the search boundary

    print("\nSEARCH BOUNDARY CHECK")

    for name, grid in [
        ("metadata_weight", METADATA_WEIGHTS),
        ("v2_within_image", V2_WEIGHTS),
        ("xgb_within_metadata", XGB_WEIGHTS)
    ]:

        value = best_result[name]

        on_boundary = (
            np.isclose(value, min(grid))
            or np.isclose(value, max(grid))
        )

        print(
            f"{name}: {value:.2%} | "
            f"On boundary: {on_boundary}"
        )

    print("\nTotal configurations:", len(results_df))

    print(
        "Configurations with pAUC >= 0.165:",
        int((results_df["pauc"] >= 0.165).sum())
    )

    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()