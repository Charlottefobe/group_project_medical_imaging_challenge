
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from multimodal_fusion_densenet import (
    MODEL_PATHS,
    IMAGE_MODELS,
    METADATA_MODELS,
    EXPECTED_PAUC,
    PAUC_TOLERANCE,
    load_predictions,
    calculate_metrics,
    calculate_pauc,
    generate_subsets,
    combination_name,
    rank_transform,
    average_predictions,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = (
    ROOT / "outputs" / "multimodal_fusion_weighted"
)

PREVIOUS_RESULTS = (
    ROOT / "outputs" / "multimodal_fusion_densenet"
    / "fusion_results.csv"
)

METADATA_WEIGHTS = [
    0.1, 0.2, 0.3, 0.4, 0.5,
    0.6, 0.7, 0.8, 0.9,
]


# ============================================================
# 2. MAIN
# ============================================================

def main():

    print("=" * 70)
    print("WEIGHTED MULTIMODAL FUSION")
    print("=" * 70)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}"
        )

    if not PREVIOUS_RESULTS.is_file():
        raise FileNotFoundError(PREVIOUS_RESULTS)

    # --------------------------------------------------------
    # Load original model predictions
    # --------------------------------------------------------

    dataframes = {
        name: load_predictions(name, path)
        for name, path in MODEL_PATHS.items()
    }

    reference = dataframes["CatBoost"]

    isic_ids = reference["isic_id"].to_numpy()
    patient_ids = reference["patient_id"].to_numpy()
    y_true = reference["target"].to_numpy(dtype=int)

    predictions = {}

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

        probabilities = df["probability"].to_numpy(
            dtype=float
        )

        actual_pauc = calculate_pauc(
            y_true, probabilities
        )

        if not np.isclose(
            actual_pauc,
            EXPECTED_PAUC[name],
            atol=PAUC_TOLERANCE,
            rtol=0,
        ):
            raise ValueError(
                f"{name}: unexpected pAUC"
            )

        predictions[name] = probabilities

        print(
            f"{name:15s} verified "
            f"| pAUC: {actual_pauc:.6f}"
        )

    print("\nValidation set:")
    print(f"Lesions: {len(y_true)}")
    print(f"Patients: {len(np.unique(patient_ids))}")
    print(f"Malignant lesions: {y_true.sum()}")

    # --------------------------------------------------------
    # Prepare probability and rank predictions
    # --------------------------------------------------------

    rank_predictions = {
        name: rank_transform(probabilities)
        for name, probabilities in predictions.items()
    }

    fusion_methods = {
        "probability": predictions,
        "rank": rank_predictions,
    }

    image_subsets = generate_subsets(IMAGE_MODELS)

    metadata_subsets = generate_subsets(
        METADATA_MODELS
    )

    total_evaluations = (
        len(image_subsets)
        * len(metadata_subsets)
        * len(METADATA_WEIGHTS)
        * len(fusion_methods)
    )

    print(f"\nTotal evaluations: {total_evaluations}")

    results = []

    counter = 0

    # ========================================================
    # 3. WEIGHTED FUSION EXPERIMENTS
    # ========================================================

    for method, prediction_dict in fusion_methods.items():

        print(f"\nFusion method: {method}")

        # Precompute modality averages
        image_averages = {
            subset: average_predictions(
                subset, prediction_dict
            )
            for subset in image_subsets
        }

        metadata_averages = {
            subset: average_predictions(
                subset, prediction_dict
            )
            for subset in metadata_subsets
        }

        for image_subset in image_subsets:

            image_scores = image_averages[image_subset]

            for metadata_subset in metadata_subsets:

                metadata_scores = metadata_averages[
                    metadata_subset
                ]

                base_name = (
                    f"IMG[{combination_name(image_subset)}]"
                    f"_META[{combination_name(metadata_subset)}]"
                    f"_{method}"
                )

                for metadata_weight in METADATA_WEIGHTS:

                    image_weight = round(
                        1.0 - metadata_weight, 10
                    )

                    # Weighted multimodal prediction
                    final_scores = (
                        image_weight * image_scores
                        + metadata_weight * metadata_scores
                    )

                    metrics = calculate_metrics(
                        y_true,
                        final_scores,
                    )

                    name = (
                        f"{base_name}"
                        f"_I{round(image_weight * 100)}"
                        f"_M{round(metadata_weight * 100)}"
                    )

                    results.append({
                        "model": name,
                        "base_model": base_name,
                        "method": method,
                        "image_models": combination_name(
                            image_subset
                        ),
                        "metadata_models": combination_name(
                            metadata_subset
                        ),
                        "image_weight": image_weight,
                        "metadata_weight": metadata_weight,
                        "n_image_models": len(image_subset),
                        "n_metadata_models": len(
                            metadata_subset
                        ),
                        **metrics,
                    })

                    counter += 1

                    if (
                        counter % 50 == 0
                        or counter == total_evaluations
                    ):
                        print(
                            f"Progress: {counter}/"
                            f"{total_evaluations}"
                        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "pauc",
        ascending=False,
    ).reset_index(drop=True)

    assert len(results_df) == total_evaluations

    # ========================================================
    # 4. VERIFY PREVIOUS 50/50 RESULTS
    # ========================================================

    previous = pd.read_csv(PREVIOUS_RESULTS)

    previous = previous[
        previous["category"] == "multimodal"
    ]

    equal_weights = results_df[
        np.isclose(results_df["metadata_weight"], 0.5)
    ]

    comparison = equal_weights.merge(
        previous[["model", "pauc"]],
        left_on="base_model",
        right_on="model",
        suffixes=("_new", "_previous"),
        validate="one_to_one",
    )

    expected_equal_weight_count = (
        len(image_subsets)
        * len(metadata_subsets)
        * len(fusion_methods)
    )

    if len(comparison) != expected_equal_weight_count:
        raise ValueError(
            "Missing previous 50/50 configurations"
        )

    if not np.allclose(
        comparison["pauc_new"],
        comparison["pauc_previous"],
        atol=1e-8,
        rtol=0,
    ):
        raise ValueError(
            "Previous 50/50 results were not reproduced"
        )

    print("\nAll previous 50/50 results reproduced.")

    # ========================================================
    # 5. ANALYSE RESULTS
    # ========================================================

    best_per_combination = (
        results_df
        .drop_duplicates(subset=["base_model"])
        .reset_index(drop=True)
    )

    best_per_weight = (
        results_df
        .sort_values("pauc", ascending=False)
        .drop_duplicates(
            subset=["method", "metadata_weight"]
        )
        .sort_values(["method", "metadata_weight"])
        .reset_index(drop=True)
    )

    weight_summary = (
        results_df
        .groupby(["method", "metadata_weight"])["pauc"]
        .agg(["mean", "median", "max", "min"])
        .reset_index()
    )

    baseline = (
        equal_weights[["base_model", "pauc"]]
        .rename(columns={"pauc": "pauc_equal_weights"})
    )

    improvement = best_per_combination.merge(
        baseline,
        on="base_model",
        validate="one_to_one",
    )

    improvement["delta_pauc"] = (
        improvement["pauc"]
        - improvement["pauc_equal_weights"]
    )

    improvement = improvement.sort_values(
        "delta_pauc",
        ascending=False,
    )

    best = results_df.iloc[0]

    previous_best = previous["pauc"].max()

    delta = best["pauc"] - previous_best

    # ========================================================
    # 6. SAVE RESULTS
    # ========================================================

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    results_df.to_csv(
        OUTPUT_DIR / "weighted_fusion_results.csv",
        index=False,
    )

    best_per_combination.to_csv(
        OUTPUT_DIR / "best_per_combination.csv",
        index=False,
    )

    best_per_weight.to_csv(
        OUTPUT_DIR / "best_per_weight.csv",
        index=False,
    )

    weight_summary.to_csv(
        OUTPUT_DIR / "weight_summary.csv",
        index=False,
    )

    improvement.to_csv(
        OUTPUT_DIR / "improvement_vs_equal_weights.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Save predictions of the 20 best configurations
    # --------------------------------------------------------

    saved_predictions = {
        "isic_id": isic_ids,
        "patient_id": patient_ids,
        "target": y_true,
    }

    for _, row in results_df.head(20).iterrows():

        prediction_dict = fusion_methods[row["method"]]

        image_models = row["image_models"].split("+")

        metadata_models = row["metadata_models"].split("+")

        image_scores = average_predictions(
            image_models,
            prediction_dict,
        )

        metadata_scores = average_predictions(
            metadata_models,
            prediction_dict,
        )

        final_scores = (
            row["image_weight"] * image_scores
            + row["metadata_weight"] * metadata_scores
        )

        saved_predictions[row["model"]] = final_scores

    pd.DataFrame(saved_predictions).to_csv(
        OUTPUT_DIR / "top20_predictions.csv",
        index=False,
    )

    # ========================================================
    # 7. PLOTS
    # ========================================================

    # Plot 1: best pAUC for each metadata weight

    plt.figure(figsize=(8, 5))

    for method in fusion_methods:

        subset = best_per_weight[
            best_per_weight["method"] == method
        ]

        plt.plot(
            subset["metadata_weight"] * 100,
            subset["pauc"],
            marker="o",
            label=method.capitalize(),
        )

    plt.axhline(
        previous_best,
        linestyle="--",
        color="grey",
        label="Previous best (50/50)",
    )

    plt.axvline(
        50,
        linestyle=":",
        color="grey",
        alpha=0.6,
    )

    plt.xlabel("Metadata weight (%)")
    plt.ylabel("Best validation pAUC")
    plt.title("Weighted multimodal fusion")
    plt.xticks(range(10, 100, 10))
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "best_pauc_vs_weight.png",
        dpi=300,
    )

    plt.close()

    # Plot 2: weight sensitivity of the best combinations

    plt.figure(figsize=(10, 6))

    top_combinations = (
        best_per_combination
        .head(5)["base_model"]
        .tolist()
    )

    for model_name in top_combinations:

        subset = results_df[
            results_df["base_model"] == model_name
        ].sort_values("metadata_weight")

        plt.plot(
            subset["metadata_weight"] * 100,
            subset["pauc"],
            marker="o",
            label=model_name,
        )

    plt.axvline(
        50,
        linestyle=":",
        color="grey",
    )

    plt.xlabel("Metadata weight (%)")
    plt.ylabel("Validation pAUC")
    plt.title("Weight sensitivity of top combinations")
    plt.xticks(range(10, 100, 10))
    plt.grid(alpha=0.2)
    plt.legend(fontsize=7)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "top_combinations_vs_weight.png",
        dpi=300,
    )

    plt.close()

    # ========================================================
    # 8. REPRODUCIBILITY
    # ========================================================

    configuration = {
        "image_models": IMAGE_MODELS,
        "metadata_models": METADATA_MODELS,
        "metadata_weights": METADATA_WEIGHTS,
        "fusion_methods": list(fusion_methods),
        "within_modality_weights": "equal",
        "total_evaluations": total_evaluations,
        "n_lesions": len(y_true),
        "n_patients": len(np.unique(patient_ids)),
        "n_malignant": int(y_true.sum()),
        "evaluation_type": "exploratory validation",
        "previous_best_pauc": float(previous_best),
        "new_best_pauc": float(best["pauc"]),
        "delta_pauc": float(delta),
        "input_sha256": {
            name: hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for name, path in MODEL_PATHS.items()
        },
        "previous_results_sha256": hashlib.sha256(
            PREVIOUS_RESULTS.read_bytes()
        ).hexdigest(),
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "imported_script_sha256": hashlib.sha256(
            (
                ROOT / "multimodal_fusion_densenet.py"
            ).read_bytes()
        ).hexdigest(),
    }

    with open(
        OUTPUT_DIR / "configuration.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(configuration, file, indent=4)

    # ========================================================
    # 9. PRINT RESULTS
    # ========================================================

    columns = [
        "image_models",
        "metadata_models",
        "method",
        "image_weight",
        "metadata_weight",
        "pauc",
        "roc_auc",
        "average_precision",
    ]

    print("\n" + "=" * 70)
    print("TOP 20 WEIGHTED FUSION RESULTS")
    print("=" * 70)

    print(
        results_df[columns]
        .head(20)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("BEST RESULT PER WEIGHT")
    print("=" * 70)

    print(
        best_per_weight[columns]
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("LARGEST IMPROVEMENTS OVER 50/50 FUSION")
    print("=" * 70)

    print(
        improvement[
            columns + [
                "pauc_equal_weights",
                "delta_pauc",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    print(f"Best image models: {best['image_models']}")
    print(f"Best metadata models: {best['metadata_models']}")
    print(f"Fusion method: {best['method']}")
    print(f"Image weight: {best['image_weight']:.0%}")
    print(f"Metadata weight: {best['metadata_weight']:.0%}")

    print(f"\nPrevious best pAUC: {previous_best:.6f}")
    print(f"New best pAUC:      {best['pauc']:.6f}")
    print(f"Absolute improvement: {delta:+.6f}")

    print(
        f"Relative improvement: "
        f"{100 * delta / previous_best:+.2f}%"
    )

    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
