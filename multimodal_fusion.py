
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

CNN_PATH = Path(
    "results/resnet50_baseline/best_predictions.csv"
)

CATBOOST_PATH = Path(
    "outputs/metadata_phase5/final_predictions.csv"
)

LOGISTIC_PATH = Path(
    "outputs/metadata_logistic_final/final_predictions.csv"
)

OUTPUT_DIR = Path("outputs/multimodal_fusion")

EXPECTED_SAMPLES = 71164
EXPECTED_POSITIVES = 83

BOOTSTRAP_SEED = 2026
N_BOOTSTRAP = 2000


# ==========================================
# 2. EVALUATION METRICS
# ==========================================

def calculate_pauc(y_true, probabilities, weights=None):

    max_fpr = 0.2

    standardized_pauc = roc_auc_score(
        1 - np.asarray(y_true),
        1 - np.asarray(probabilities),
        max_fpr=max_fpr,
        sample_weight=weights
    )

    min_area = 0.5 * max_fpr ** 2
    max_area = max_fpr

    pauc = min_area + (
        (standardized_pauc - 0.5)
        * (max_area - min_area)
        / 0.5
    )

    return float(pauc)


def evaluate_model(y_true, probabilities):

    return {
        "pauc": calculate_pauc(
            y_true,
            probabilities
        ),
        "roc_auc": float(
            roc_auc_score(
                y_true,
                probabilities
            )
        ),
        "average_precision": float(
            average_precision_score(
                y_true,
                probabilities
            )
        )
    }


# ==========================================
# 3. LOAD PREDICTIONS
# ==========================================

def load_predictions(path, model_name):

    if not path.exists():

        raise FileNotFoundError(
            f"Missing prediction file: {path}"
        )

    df = pd.read_csv(path)

    print(f"\nLoading {model_name}")

    print(f"Path: {path}")

    print(f"Samples: {len(df)}")

    print(f"Columns: {df.columns.tolist()}")

    # Support common prediction column names.

    prediction_candidates = [
        "probability",
        "probabilities",
        "prediction",
        "predictions",
        "pred",
        "pred_prob",
        "pred_probability",
        "predicted_probability",
        "y_prob",
        "y_pred",
        "prob",
        "score"
    ]

    available = [
        col for col in prediction_candidates
        if col in df.columns
    ]

    if "probability" in available:

        prediction_column = "probability"

    elif len(available) == 1:

        prediction_column = available[0]

    else:

        raise ValueError(
            f"Cannot identify a unique prediction column "
            f"for {model_name}.\n"
            f"Available columns: {df.columns.tolist()}"
        )

    required = [
        "isic_id",
        "target",
        prediction_column
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"{model_name}: missing columns {missing}"
        )

    assert df["isic_id"].notna().all()

    assert df["isic_id"].is_unique, (
        f"{model_name}: duplicate lesion IDs"
    )

    assert df["target"].isin([0, 1]).all()

    assert len(df) == EXPECTED_SAMPLES

    assert int(df["target"].sum()) == EXPECTED_POSITIVES

    df[prediction_column] = pd.to_numeric(
        df[prediction_column],
        errors="raise"
    )

    probabilities = df[prediction_column].to_numpy()

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all(), (
        f"{model_name}: predictions outside [0, 1]"
    )

    columns = [
        "isic_id",
        "target",
        prediction_column
    ]

    if "patient_id" in df.columns:

        assert df["patient_id"].notna().all()

        columns.append("patient_id")

    df = df[columns].copy()

    df = df.rename(
        columns={
            prediction_column: model_name
        }
    )

    return df


# ==========================================
# 4. ALIGN PREDICTIONS
# ==========================================

def merge_predictions(reference, other, model_name):

    assert set(reference["isic_id"]) == set(
        other["isic_id"]
    ), (
        f"{model_name}: validation lesion IDs differ"
    )

    merged = reference.merge(
        other,
        on="isic_id",
        suffixes=("", "_check"),
        validate="one_to_one"
    )

    assert len(merged) == len(reference)

    assert (
        merged["target"]
        == merged["target_check"]
    ).all(), (
        f"{model_name}: target mismatch"
    )

    merged = merged.drop(
        columns=["target_check"]
    )

    if "patient_id_check" in merged.columns:

        assert (
            merged["patient_id"]
            == merged["patient_id_check"]
        ).all(), (
            f"{model_name}: patient ID mismatch"
        )

        merged = merged.drop(
            columns=["patient_id_check"]
        )

    print(
        f"{model_name}: prediction alignment verified."
    )

    return merged


# ==========================================
# 5. RANK TRANSFORMATION
# ==========================================

def rank_transform(probabilities):

    return (
        pd.Series(probabilities)
        .rank(method="average", pct=True)
        .to_numpy()
    )


# ==========================================
# 6. MULTIMODAL FUSION
# ==========================================

def create_fusion_predictions(df):

    cnn = df["CNN"].to_numpy()

    cat = df["CatBoost"].to_numpy()

    lr = df["LogisticRegression"].to_numpy()

    # ======================================
    # Probability averaging
    # ======================================

    df["CNN_CatBoost_probability"] = (
        0.5 * cnn + 0.5 * cat
    )

    df["CNN_LR_probability"] = (
        0.5 * cnn + 0.5 * lr
    )

    # ======================================
    # Rank averaging
    # ======================================

    cnn_rank = rank_transform(cnn)

    cat_rank = rank_transform(cat)

    lr_rank = rank_transform(lr)

    df["CNN_CatBoost_rank"] = (
        0.5 * cnn_rank + 0.5 * cat_rank
    )

    df["CNN_LR_rank"] = (
        0.5 * cnn_rank + 0.5 * lr_rank
    )

    # ======================================
    # Metadata-only ensemble
    # ======================================

    df["Metadata_probability"] = (
        0.5 * cat + 0.5 * lr
    )

    df["Metadata_rank"] = (
        0.5 * cat_rank + 0.5 * lr_rank
    )

    # ======================================
    # Combined metadata and image ensemble
    #
    # 50% image information
    # 50% metadata information
    # ======================================

    df["CNN_Metadata_probability"] = (
        0.50 * cnn
        + 0.25 * cat
        + 0.25 * lr
    )

    df["CNN_Metadata_rank"] = (
        0.50 * cnn_rank
        + 0.25 * cat_rank
        + 0.25 * lr_rank
    )

    return df


# ==========================================
# 7. EVALUATE ALL CONFIGURATIONS
# ==========================================

def evaluate_all(df, model_columns):

    y_true = df["target"].to_numpy()

    results = []

    for name in model_columns:

        metrics = evaluate_model(
            y_true,
            df[name].to_numpy()
        )

        results.append({
            "model": name,
            **metrics
        })

    results_df = pd.DataFrame(results)

    cnn_pauc = results_df.loc[
        results_df["model"] == "CNN",
        "pauc"
    ].iloc[0]

    cat_pauc = results_df.loc[
        results_df["model"] == "CatBoost",
        "pauc"
    ].iloc[0]

    lr_pauc = results_df.loc[
        results_df["model"] == "LogisticRegression",
        "pauc"
    ].iloc[0]

    results_df["delta_vs_cnn"] = (
        results_df["pauc"] - cnn_pauc
    )

    results_df["delta_vs_catboost"] = (
        results_df["pauc"] - cat_pauc
    )

    results_df["delta_vs_lr"] = (
        results_df["pauc"] - lr_pauc
    )

    return results_df.sort_values(
        "pauc",
        ascending=False
    ).reset_index(drop=True)


# ==========================================
# 8. PREDICTION CORRELATION
# ==========================================

def calculate_correlations(df):

    columns = [
        "CNN",
        "CatBoost",
        "LogisticRegression"
    ]

    pearson = df[columns].corr(
        method="pearson"
    )

    spearman = df[columns].corr(
        method="spearman"
    )

    return pearson, spearman


# ==========================================
# 9. PATIENT-LEVEL BOOTSTRAP
# ==========================================

def patient_bootstrap(df, model_columns):

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    y_true = df["target"].to_numpy()

    patients, patient_indices = np.unique(
        df["patient_id"].to_numpy(),
        return_inverse=True
    )

    n_patients = len(patients)

    predictions = {
        name: df[name].to_numpy()
        for name in model_columns
    }

    print("\nPATIENT-LEVEL BOOTSTRAP")

    print(f"Patients: {n_patients}")

    print(f"Iterations: {N_BOOTSTRAP}")

    bootstrap_results = []

    for iteration in range(N_BOOTSTRAP):

        sampled_patients = rng.integers(
            0,
            n_patients,
            size=n_patients
        )

        patient_counts = np.bincount(
            sampled_patients,
            minlength=n_patients
        )

        weights = patient_counts[
            patient_indices
        ]

        # Skip degenerate bootstrap samples.

        positive_weight = weights[
            y_true == 1
        ].sum()

        negative_weight = weights[
            y_true == 0
        ].sum()

        if (
            positive_weight == 0
            or negative_weight == 0
        ):

            continue

        row = {
            "iteration": iteration + 1
        }

        for name in model_columns:

            row[name] = calculate_pauc(
                y_true,
                predictions[name],
                weights=weights
            )

        bootstrap_results.append(row)

        if (iteration + 1) % 100 == 0:

            print(
                f"Bootstrap: "
                f"{iteration + 1}/{N_BOOTSTRAP}",
                flush=True
            )

    bootstrap_df = pd.DataFrame(
        bootstrap_results
    )

    if bootstrap_df.empty:

        raise RuntimeError(
            "No valid bootstrap samples."
        )

    return bootstrap_df


# ==========================================
# 10. CONFIDENCE INTERVALS
# ==========================================

def calculate_confidence_intervals(
    bootstrap_df,
    results_df,
    model_columns
):

    rows = []

    for name in model_columns:

        values = bootstrap_df[name]

        observed = results_df.loc[
            results_df["model"] == name,
            "pauc"
        ].iloc[0]

        lower, upper = np.percentile(
            values,
            [2.5, 97.5]
        )

        rows.append({
            "model": name,
            "observed_pauc": float(observed),
            "bootstrap_mean": float(
                values.mean()
            ),
            "ci_lower": float(lower),
            "ci_upper": float(upper),
            "valid_bootstraps": len(values)
        })

    return pd.DataFrame(rows)


# ==========================================
# 11. PAIRED MODEL COMPARISONS
# ==========================================

def paired_comparisons(
    bootstrap_df,
    results_df,
    fusion_columns
):

    observed_scores = results_df.set_index(
        "model"
    )["pauc"].to_dict()

    comparisons = []

    references = [
        "CNN",
        "CatBoost",
        "LogisticRegression"
    ]

    for fusion_name in fusion_columns:

        for reference in references:

            differences = (
                bootstrap_df[fusion_name]
                - bootstrap_df[reference]
            )

            lower, upper = np.percentile(
                differences,
                [2.5, 97.5]
            )

            observed_difference = (
                observed_scores[fusion_name]
                - observed_scores[reference]
            )

            comparisons.append({
                "comparison": (
                    f"{fusion_name} - {reference}"
                ),
                "observed_difference": float(
                    observed_difference
                ),
                "bootstrap_mean_difference": float(
                    differences.mean()
                ),
                "ci_lower": float(lower),
                "ci_upper": float(upper),
                "ci_excludes_zero": bool(
                    lower > 0 or upper < 0
                ),
                "valid_bootstraps": len(differences)
            })

    return pd.DataFrame(comparisons)


# ==========================================
# 12. MAIN FUSION PIPELINE
# ==========================================

def run_fusion():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nPHASE 6: MULTIMODAL FUSION")

    # ======================================
    # Load predictions
    # ======================================

    catboost = load_predictions(
        CATBOOST_PATH,
        "CatBoost"
    )

    logistic = load_predictions(
        LOGISTIC_PATH,
        "LogisticRegression"
    )

    cnn = load_predictions(
        CNN_PATH,
        "CNN"
    )

    assert "patient_id" in catboost.columns

    assert "patient_id" in logistic.columns

    # ======================================
    # Align validation predictions
    # ======================================

    print("\nVERIFYING PREDICTION ALIGNMENT")

    merged = merge_predictions(
        catboost,
        logistic,
        "LogisticRegression"
    )

    merged = merge_predictions(
        merged,
        cnn,
        "CNN"
    )

    assert len(merged) == EXPECTED_SAMPLES

    assert merged["isic_id"].is_unique

    assert int(
        merged["target"].sum()
    ) == EXPECTED_POSITIVES

    print("\nVALIDATION DATASET")

    print(f"Lesions: {len(merged)}")

    print(
        f"Patients: "
        f"{merged['patient_id'].nunique()}"
    )

    print(
        f"Malignant lesions: "
        f"{merged['target'].sum()}"
    )

    # ======================================
    # Verify standalone model scores
    # ======================================

    standalone_models = [
        "CNN",
        "CatBoost",
        "LogisticRegression"
    ]

    expected_pauc = {
        "CNN": 0.12403527758845621,
        "CatBoost": 0.150254,
        "LogisticRegression": 0.148945
    }

    print("\nVERIFYING STANDALONE SCORES")

    for name in standalone_models:

        score = calculate_pauc(
            merged["target"].to_numpy(),
            merged[name].to_numpy()
        )

        print(f"{name}: {score:.6f}")

        assert np.isclose(
            score,
            expected_pauc[name],
            atol=0.000002,
            rtol=0
        ), (
            f"{name}: score differs from the "
            f"previously reported result"
        )

    # ======================================
    # Create fusion predictions
    # ======================================

    merged = create_fusion_predictions(
        merged
    )

    fusion_columns = [
        "CNN_CatBoost_probability",
        "CNN_LR_probability",
        "CNN_CatBoost_rank",
        "CNN_LR_rank",
        "Metadata_probability",
        "Metadata_rank",
        "CNN_Metadata_probability",
        "CNN_Metadata_rank"
    ]

    model_columns = (
        standalone_models + fusion_columns
    )

    # ======================================
    # Evaluate all configurations
    # ======================================

    results = evaluate_all(
        merged,
        model_columns
    )

    print("\nMULTIMODAL FUSION RESULTS")

    print(
        results.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    results.to_csv(
        OUTPUT_DIR / "fusion_results.csv",
        index=False
    )

    merged.to_csv(
        OUTPUT_DIR / "fusion_predictions.csv",
        index=False
    )

    # ======================================
    # Prediction correlations
    # ======================================

    pearson, spearman = calculate_correlations(
        merged
    )

    print("\nPEARSON CORRELATION")

    print(pearson.to_string())

    print("\nSPEARMAN RANK CORRELATION")

    print(spearman.to_string())

    pearson.to_csv(
        OUTPUT_DIR / "pearson_correlation.csv"
    )

    spearman.to_csv(
        OUTPUT_DIR / "spearman_correlation.csv"
    )

    # ======================================
    # Bootstrap
    # ======================================

    bootstrap_df = patient_bootstrap(
        merged,
        model_columns
    )

    bootstrap_df.to_csv(
        OUTPUT_DIR / "bootstrap_results.csv",
        index=False
    )

    confidence_intervals = (
        calculate_confidence_intervals(
            bootstrap_df,
            results,
            model_columns
        )
    )

    print("\n95% CONFIDENCE INTERVALS")

    print(
        confidence_intervals.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    confidence_intervals.to_csv(
        OUTPUT_DIR / "confidence_intervals.csv",
        index=False
    )

    # ======================================
    # Paired comparisons
    # ======================================

    comparisons = paired_comparisons(
        bootstrap_df,
        results,
        fusion_columns
    )

    print("\nPAIRED MODEL COMPARISONS")

    print(
        comparisons.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    comparisons.to_csv(
        OUTPUT_DIR / "paired_comparisons.csv",
        index=False
    )

    # ======================================
    # Save experimental configuration
    # ======================================

    configuration = {
        "cnn_predictions": str(CNN_PATH),
        "catboost_predictions": str(
            CATBOOST_PATH
        ),
        "logistic_predictions": str(
            LOGISTIC_PATH
        ),
        "validation_samples": len(merged),
        "validation_patients": int(
            merged["patient_id"].nunique()
        ),
        "malignant_samples": int(
            merged["target"].sum()
        ),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_iterations": N_BOOTSTRAP,
        "pairwise_weights": [0.5, 0.5],
        "three_model_weights": {
            "CNN": 0.5,
            "CatBoost": 0.25,
            "LogisticRegression": 0.25
        },
        "evaluation_type": "exploratory",
        "validation_note": (
            "The original validation set was "
            "previously explored and is not "
            "an independent test set."
        ),
        "bootstrap_note": (
            "Confidence intervals are conditional "
            "on the existing predictions. "
            "Paired comparisons are exploratory "
            "and not adjusted for multiple testing."
        )
    }

    (
        OUTPUT_DIR / "configuration.json"
    ).write_text(
        json.dumps(
            configuration,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    # ======================================
    # Final summary
    # ======================================

    best = results.iloc[0]

    print("\nBEST OBSERVED CONFIGURATION")

    print(f"Model: {best['model']}")

    print(f"pAUC: {best['pauc']:.6f}")

    print(f"ROC-AUC: {best['roc_auc']:.6f}")

    print(
        f"Average Precision: "
        f"{best['average_precision']:.6f}"
    )

    print(
        "\nNote: these results are exploratory. "
        "The original validation set is not "
        "an independent test set."
    )

    print("\nPHASE 6 COMPLETED")

    print(f"Results saved in: {OUTPUT_DIR}")


if __name__ == "__main__":

    run_fusion()
