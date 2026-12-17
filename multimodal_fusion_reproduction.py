
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score, average_precision_score


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = ROOT / "outputs" / "multimodal_fusion_reproduction"

MODEL_PATHS = {
    "DenseNet": ROOT / "results/DenseNet/best_predictions_DenseNet.csv",

    "EfficientNetV2": ROOT / "results/efficientnetv2_b0_results/best_predictions.csv",

    "LR": ROOT / "outputs/metadata_logistic_final/final_predictions.csv",

    "CatBoost": ROOT / "outputs/metadata_phase5/final_predictions.csv",

    "XGBoost": ROOT / "outputs/metadata_xgboost_final/final_predictions.csv",
}

EXPECTED_PAUC = {
    "DenseNet": 0.13167062,
    "EfficientNetV2": 0.13935353,
    "LR": 0.14894472,
    "CatBoost": 0.15025407,
    "XGBoost": 0.14316001,
}

EXPECTED_LESIONS = 71164
EXPECTED_PATIENTS = 207
EXPECTED_MALIGNANT = 83

TARGET_PAUC = 0.168253
TOLERANCE = 0.0000005

DENSE_WEIGHT = 0.23
V2_WEIGHT = 0.76
META_WEIGHT = 0.01

METADATA_MODELS = ["LR", "CatBoost", "XGBoost"]

assert np.isclose(
    DENSE_WEIGHT + V2_WEIGHT + META_WEIGHT,
    1.0
)


# ============================================================
# 2. METRIC FUNCTIONS
# ============================================================

def calculate_pauc(y_true, probabilities, min_tpr=0.8):

    max_fpr = 1 - min_tpr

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


def calculate_metrics(y_true, probabilities):

    return {
        "pauc": calculate_pauc(y_true, probabilities),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "pr_auc": average_precision_score(
            y_true, probabilities
        ),
    }


def rank_transform(probabilities):

    return (
        pd.Series(probabilities)
        .rank(method="average", pct=True)
        .to_numpy()
    )


def file_hash(path):

    return hashlib.sha256(path.read_bytes()).hexdigest()


# ============================================================
# 3. LOAD AND VALIDATE PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("LOADING AND VALIDATING PREDICTIONS")
print("=" * 70)

frames = {}

for model, path in MODEL_PATHS.items():

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing prediction file: {path}"
        )

    df = pd.read_csv(path)

    required_columns = {
        "isic_id",
        "target",
        "probability"
    }

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"{model}: missing required columns"
        )

    assert not df["isic_id"].isna().any(), model
    assert not df["isic_id"].duplicated().any(), model
    assert df["target"].isin([0, 1]).all(), model
    assert len(df) == EXPECTED_LESIONS, model

    probabilities = df["probability"].to_numpy(
        dtype=float
    )

    assert np.isfinite(probabilities).all(), model
    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all(), model

    df = df.sort_values("isic_id").reset_index(drop=True)

    frames[model] = df

    print(f"{model:18s}: {len(df):,} predictions loaded")


# Use CatBoost as reference because it contains patient IDs

reference = frames["CatBoost"]

assert "patient_id" in reference.columns
assert not reference["patient_id"].isna().any()

y_true = reference["target"].to_numpy(dtype=int)

assert len(reference) == EXPECTED_LESIONS
assert reference["patient_id"].nunique() == EXPECTED_PATIENTS
assert y_true.sum() == EXPECTED_MALIGNANT

predictions = {}
individual_results = []

for model, df in frames.items():

    assert np.array_equal(
        df["isic_id"].to_numpy(),
        reference["isic_id"].to_numpy()
    ), f"{model}: lesion ID mismatch"

    assert np.array_equal(
        df["target"].to_numpy(),
        y_true
    ), f"{model}: target mismatch"

    if "patient_id" in df.columns:

        assert np.array_equal(
            df["patient_id"].to_numpy(),
            reference["patient_id"].to_numpy()
        ), f"{model}: patient ID mismatch"

    else:
        print(
            f"{model}: patient IDs unavailable; "
            "lesion IDs and targets verified"
        )

    predictions[model] = df["probability"].to_numpy(
        dtype=float
    )

    metrics = calculate_metrics(
        y_true,
        predictions[model]
    )

    assert abs(
        metrics["pauc"] - EXPECTED_PAUC[model]
    ) < 5e-5, f"{model}: unexpected individual pAUC"

    individual_results.append({
        "model": model,
        **metrics
    })

    print(
        f"{model:18s}: "
        f"pAUC = {metrics['pauc']:.8f}"
    )

print("\nValidation set successfully verified")
print(f"Lesions:   {len(reference):,}")
print(f"Patients:  {reference['patient_id'].nunique()}")
print(f"Malignant: {y_true.sum()}")


# ============================================================
# 4. PREPARE PROBABILITIES AND RANKS
# ============================================================

dense_prob = predictions["DenseNet"]
v2_prob = predictions["EfficientNetV2"]

dense_rank = rank_transform(dense_prob)
v2_rank = rank_transform(v2_prob)

# Metadata: average of the three original probabilities

metadata_prob = np.mean(
    [predictions[m] for m in METADATA_MODELS],
    axis=0
)

# Metadata: rank each model first, then average

metadata_mean_rank = np.mean(
    [
        rank_transform(predictions[m])
        for m in METADATA_MODELS
    ],
    axis=0
)

# Metadata: average probabilities first, then rank

metadata_rank_of_mean = rank_transform(
    metadata_prob
)

# Metadata: average individual ranks, then rank again

metadata_rank_of_mean_rank = rank_transform(
    metadata_mean_rank
)


# ============================================================
# 5. REPRODUCE GROUP MEMBER'S CONFIGURATION
# ============================================================

print("\n" + "=" * 70)
print("REPRODUCTION EXPERIMENT")
print("=" * 70)

print(f"Target pAUC: {TARGET_PAUC:.6f}")
print(f"DenseNet weight:       {DENSE_WEIGHT:.2%}")
print(f"EfficientNetV2 weight: {V2_WEIGHT:.2%}")
print(f"Metadata weight:       {META_WEIGHT:.2%}")

experiments = {}

# Two image representations and four metadata representations

image_options = {
    "Probability": (dense_prob, v2_prob),
    "Rank": (dense_rank, v2_rank),
}

metadata_options = {
    "Mean_probability": metadata_prob,
    "Mean_rank": metadata_mean_rank,
    "Rank_of_mean_probability": metadata_rank_of_mean,
    "Rank_of_mean_rank": metadata_rank_of_mean_rank,
}

for image_method, image_scores in image_options.items():

    dense_scores, v2_scores = image_scores

    for meta_method, meta_scores in metadata_options.items():

        name = f"{image_method}__{meta_method}"

        experiments[name] = (
            DENSE_WEIGHT * dense_scores
            + V2_WEIGHT * v2_scores
            + META_WEIGHT * meta_scores
        )


# Additional possibilities:
# First combine image predictions, then rank the image ensemble

image_probability_ensemble = (
    DENSE_WEIGHT * dense_prob
    + V2_WEIGHT * v2_prob
) / (DENSE_WEIGHT + V2_WEIGHT)

image_rank_ensemble = (
    DENSE_WEIGHT * dense_rank
    + V2_WEIGHT * v2_rank
) / (DENSE_WEIGHT + V2_WEIGHT)

for meta_method, meta_scores in metadata_options.items():

    experiments[
        f"Rank_of_image_probability_ensemble__{meta_method}"
    ] = (
        (DENSE_WEIGHT + V2_WEIGHT)
        * rank_transform(image_probability_ensemble)
        + META_WEIGHT * meta_scores
    )

    experiments[
        f"Rank_of_image_rank_ensemble__{meta_method}"
    ] = (
        (DENSE_WEIGHT + V2_WEIGHT)
        * rank_transform(image_rank_ensemble)
        + META_WEIGHT * meta_scores
    )


# ============================================================
# 6. EVALUATE REPRODUCTION EXPERIMENTS
# ============================================================

reproduction_results = []

for name, scores in experiments.items():

    metrics = calculate_metrics(y_true, scores)

    difference = metrics["pauc"] - TARGET_PAUC

    reproduction_results.append({
        "experiment": name,
        "dense_weight": DENSE_WEIGHT,
        "efficientnetv2_weight": V2_WEIGHT,
        "metadata_weight": META_WEIGHT,
        **metrics,
        "target_pauc": TARGET_PAUC,
        "delta_to_target": difference,
        "absolute_difference": abs(difference),
        "matches_reported_score": (
            abs(difference) <= TOLERANCE
        )
    })

    print(
        f"{name:65s} | "
        f"pAUC = {metrics['pauc']:.8f} | "
        f"Delta = {difference:+.8f}"
    )

reproduction_df = (
    pd.DataFrame(reproduction_results)
    .sort_values("absolute_difference")
    .reset_index(drop=True)
)

closest_experiment = reproduction_df.iloc[0]

matches = reproduction_df[
    reproduction_df["matches_reported_score"]
]

print("\n" + "=" * 70)
print("CLOSEST REPRODUCTION")
print("=" * 70)

print(closest_experiment.to_string())

if not matches.empty:

    print("\nReported pAUC successfully reproduced "
          "within rounding tolerance!")

    print("\nMatching methods:")

    print(
        matches[
            ["experiment", "pauc", "delta_to_target"]
        ].to_string(index=False)
    )

else:

    print("\nNo exact match found.")
    print("Check prediction files, metric implementation,")
    print("weight precision and preprocessing.")


# ============================================================
# 7. CONTROL EXPERIMENTS WITHOUT METADATA
# ============================================================

print("\n" + "=" * 70)
print("CONTROL EXPERIMENTS WITHOUT METADATA")
print("=" * 70)

control_scores = {
    "DenseNet_only": dense_prob,
    "EfficientNetV2_only": v2_prob,
    "Metadata_probability_only": metadata_prob,
    "Metadata_rank_only": metadata_mean_rank,
    "Image_probability_ensemble": image_probability_ensemble,
    "Image_rank_ensemble": image_rank_ensemble,
}

control_results = []

for name, scores in control_scores.items():

    metrics = calculate_metrics(y_true, scores)

    control_results.append({
        "experiment": name,
        **metrics
    })

    print(
        f"{name:35s}: "
        f"pAUC = {metrics['pauc']:.8f}"
    )

control_df = pd.DataFrame(control_results)


# ============================================================
# 8. PREDICTION DISTRIBUTION ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("PREDICTION DISTRIBUTIONS")
print("=" * 70)

distribution_scores = {
    **predictions,
    "Metadata_mean_probability": metadata_prob,
}

statistics_results = []
percentile_results = []

percentiles = [
    0, 1, 5, 25, 50, 75, 90,
    95, 99, 99.5, 99.9, 100
]

for model, scores in distribution_scores.items():

    statistics_results.append({
        "model": model,
        "mean": np.mean(scores),
        "std": np.std(scores),
        "median": np.median(scores),
        "min": np.min(scores),
        "max": np.max(scores),
        "iqr": (
            np.percentile(scores, 75)
            - np.percentile(scores, 25)
        ),
        "p99_minus_p1": (
            np.percentile(scores, 99)
            - np.percentile(scores, 1)
        ),
        "mean_benign": np.mean(scores[y_true == 0]),
        "mean_malignant": np.mean(scores[y_true == 1]),
    })

    percentile_results.append({
        "model": model,
        **{
            f"p{p:g}": np.percentile(scores, p)
            for p in percentiles
        }
    })

statistics_df = pd.DataFrame(statistics_results)
percentiles_df = pd.DataFrame(percentile_results)

print(
    statistics_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.8f}"
    )
)


# ============================================================
# 9. WEIGHTED SCORE DISPERSION
# ============================================================

# Diagnostic: nominal weights versus weighted score spread.
# This is NOT a direct measure of importance for pAUC.

print("\n" + "=" * 70)
print("WEIGHTED SCORE DISPERSION")
print("=" * 70)

dispersion_results = []

for method, dense, v2, meta in [
    (
        "Probability",
        dense_prob,
        v2_prob,
        metadata_prob
    ),
    (
        "Rank",
        dense_rank,
        v2_rank,
        metadata_mean_rank
    )
]:

    for model, scores, weight in [
        ("DenseNet", dense, DENSE_WEIGHT),
        ("EfficientNetV2", v2, V2_WEIGHT),
        ("Metadata", meta, META_WEIGHT)
    ]:

        dispersion_results.append({
            "method": method,
            "model": model,
            "nominal_weight": weight,
            "score_std": np.std(scores),
            "weighted_score_std": (
                weight * np.std(scores)
            ),
            "weighted_iqr": (
                weight
                * (
                    np.percentile(scores, 75)
                    - np.percentile(scores, 25)
                )
            ),
        })

dispersion_df = pd.DataFrame(dispersion_results)

print(
    dispersion_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.8f}"
    )
)


# ============================================================
# 10. SAVE RESULTS
# ============================================================

if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):

    raise FileExistsError(
        f"Output directory is not empty: {OUTPUT_DIR}\n"
        "Rename the existing directory before running again."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

reproduction_df.to_csv(
    OUTPUT_DIR / "reproduction_results.csv",
    index=False
)

control_df.to_csv(
    OUTPUT_DIR / "control_results.csv",
    index=False
)

pd.DataFrame(individual_results).to_csv(
    OUTPUT_DIR / "individual_results.csv",
    index=False
)

statistics_df.to_csv(
    OUTPUT_DIR / "prediction_statistics.csv",
    index=False
)

percentiles_df.to_csv(
    OUTPUT_DIR / "prediction_percentiles.csv",
    index=False
)

dispersion_df.to_csv(
    OUTPUT_DIR / "weighted_score_dispersion.csv",
    index=False
)

# Save predictions for subsequent statistical analysis

saved_predictions = reference[
    ["isic_id", "patient_id", "target"]
].copy()

for name, scores in experiments.items():

    saved_predictions[name] = scores

for name, scores in control_scores.items():

    saved_predictions[name] = scores

saved_predictions.to_csv(
    OUTPUT_DIR / "reproduction_predictions.csv",
    index=False
)


# ============================================================
# 11. FIGURE: PREDICTION DISTRIBUTIONS
# ============================================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(13, 7),
    sharex=True
)

for ax, (model, scores) in zip(
    axes.flat,
    distribution_scores.items()
):

    ax.hist(
        scores,
        bins=np.linspace(0, 1, 101),
        weights=np.ones(len(scores)) / len(scores),
        alpha=0.8,
        edgecolor="none"
    )

    ax.set_title(model)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Fraction of lesions")
    ax.set_yscale("log")
    ax.grid(alpha=0.2)

fig.suptitle(
    "Distribution of original model predictions",
    fontsize=14
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "prediction_distributions.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 12. FIGURE: EMPIRICAL QUANTILE FUNCTIONS
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

quantiles = np.linspace(0, 1, 1001)

for model, scores in distribution_scores.items():

    ax.plot(
        quantiles * 100,
        np.quantile(scores, quantiles),
        label=model
    )

ax.set_xlabel("Percentile")
ax.set_ylabel("Predicted probability")
ax.set_title("Comparison of prediction scales")
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "prediction_quantiles.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 13. FIGURE: REPRODUCTION RESULTS
# ============================================================

plot_df = reproduction_df.sort_values("pauc")

fig, ax = plt.subplots(figsize=(12, 8))

ax.barh(
    plot_df["experiment"],
    plot_df["pauc"],
    alpha=0.8
)

ax.axvline(
    TARGET_PAUC,
    linestyle="--",
    label=f"Reported pAUC = {TARGET_PAUC:.6f}"
)

ax.axvline(
    0.165274,
    linestyle=":",
    label="Previous optimized ensemble = 0.165274"
)

ax.set_xlabel("pAUC")
ax.set_xlim(0, 0.2)
ax.set_title("Reproduction of multimodal fusion")
ax.legend()
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "reproduction_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 14. SAVE CONFIGURATION
# ============================================================

configuration = {
    "target_pauc": TARGET_PAUC,
    "reproduction_tolerance": TOLERANCE,
    "weights": {
        "DenseNet": DENSE_WEIGHT,
        "EfficientNetV2": V2_WEIGHT,
        "Metadata": META_WEIGHT,
    },
    "metadata_models": METADATA_MODELS,
    "metadata_internal_weights": {
        model: 1 / 3 for model in METADATA_MODELS
    },
    "validation": {
        "lesions": EXPECTED_LESIONS,
        "patients": EXPECTED_PATIENTS,
        "malignant": EXPECTED_MALIGNANT,
    },
    "metric": {
        "name": "ISIC partial AUC",
        "min_tpr": 0.8,
    },
    "rank_method": "average",
    "rank_normalization": "percentile",
    "number_of_reproduction_experiments": len(experiments),
    "number_of_control_experiments": len(control_scores),
    "prediction_files": {
        model: {
            "path": str(path.relative_to(ROOT)),
            "sha256": file_hash(path)
        }
        for model, path in MODEL_PATHS.items()
    },
    "limitations": [
        "Repeated use of the original validation set.",
        "Matching pAUC does not uniquely identify the fusion method.",
        "Weighted score dispersion is not model importance.",
    ],
}

with open(
    OUTPUT_DIR / "configuration.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(configuration, f, indent=4)


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

print("\nAll reproduction experiments:")

print(
    reproduction_df[
        [
            "experiment",
            "pauc",
            "roc_auc",
            "pr_auc",
            "delta_to_target",
            "matches_reported_score"
        ]
    ].to_string(index=False)
)

print("\nBest reproduction:")

print(
    closest_experiment[
        [
            "experiment",
            "pauc",
            "delta_to_target",
            "matches_reported_score"
        ]
    ].to_string()
)

print("\nNumber of matching configurations:", len(matches))

print("\nReproduction experiments:", len(experiments))
print("Control experiments:", len(control_scores))

print("\nResults saved to:")
print(OUTPUT_DIR)

print("\nEXPERIMENT COMPLETED SUCCESSFULLY!")
