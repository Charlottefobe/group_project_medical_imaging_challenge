from pathlib import Path
import json
import joblib

import numpy as np
import pandas as pd

from metadata_model import (
    DATA_DIR,
    SEED,
    excluded_columns,
    read_metadata,
    split_metadata
)

from metadata_final_new import (
    HYPERPARAMETERS,
    select_features,
    save_json
)

from metadata_evaluation import (
    prepare_features,
    train_model,
    weighted_pauc
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_NAME = "XGBoost"
MODEL_SEED = 42

BOOTSTRAP_SEED = 2026
N_BOOTSTRAP = 2000

PHASE4_DIR = Path("outputs/metadata_phase4")

OUTPUT_DIR = Path(
    "outputs/metadata_xgboost_final"
)

CATBOOST_PREDICTIONS = Path(
    "outputs/metadata_phase5/final_predictions.csv"
)

LR_PREDICTIONS = Path(
    "outputs/metadata_logistic_final/final_predictions.csv"
)


# ==========================================
# 2. SELECT BEST HYPERPARAMETERS
# ==========================================

def select_best_hyperparameters():

    results = pd.DataFrame(
        json.loads(
            (PHASE4_DIR / "results.json").read_text(
                encoding="utf-8"
            )
        )
    )

    results = results.loc[
        results["model"] == MODEL_NAME
    ].copy()

    assert len(results) == 90

    assert not results.duplicated(
        ["outer_fold", "inner_fold", "experiment"]
    ).any()

    summary = (
        results.groupby("experiment")
        .agg(
            mean_pauc=("pauc", "mean"),
            folds=("pauc", "size")
        )
        .reset_index()
    )

    assert (summary["folds"] == 15).all()

    summary = summary.sort_values(
        ["mean_pauc", "experiment"],
        ascending=[False, True]
    )

    best = summary.iloc[0]

    experiment = best["experiment"]

    parameters = HYPERPARAMETERS[
        MODEL_NAME
    ][experiment]

    print("\nHYPERPARAMETER RESULTS")
    print(summary.to_string(index=False))

    print("\nSELECTED CONFIGURATION")
    print(experiment)
    print(parameters)

    # Expected configuration from Phase 4
    assert experiment == "HP4"

    return experiment, parameters


# ==========================================
# 3. VERIFY VALIDATION SET
# ==========================================

def verify_validation_set(validation):

    assert len(validation) == 71164
    assert validation["patient_id"].nunique() == 207
    assert int(validation["target"].sum()) == 83
    assert validation["isic_id"].is_unique

    current = validation[
        ["isic_id", "patient_id", "target"]
    ].copy()

    for path in [
        CATBOOST_PREDICTIONS,
        LR_PREDICTIONS
    ]:

        previous = pd.read_csv(path)

        assert previous["isic_id"].is_unique
        assert len(previous) == len(current)

        assert set(previous["isic_id"]) == set(
            current["isic_id"]
        )

        merged = current.merge(
            previous[
                ["isic_id", "patient_id", "target"]
            ],
            on="isic_id",
            suffixes=("_current", "_previous"),
            validate="one_to_one"
        )

        assert len(merged) == len(current)

        assert (
            merged["target_current"]
            == merged["target_previous"]
        ).all()

        assert (
            merged["patient_id_current"].astype(str)
            == merged["patient_id_previous"].astype(str)
        ).all()

        print(f"Validation set verified: {path}")


# ==========================================
# 4. PATIENT-LEVEL BOOTSTRAP
# ==========================================

def patient_bootstrap(predictions):

    print("\nSTARTING PATIENT-LEVEL BOOTSTRAP")

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    y_true = predictions["target"].to_numpy()

    probabilities = predictions[
        "probability"
    ].to_numpy()

    patients, patient_indices = np.unique(
        predictions["patient_id"].to_numpy(),
        return_inverse=True
    )

    n_patients = len(patients)

    bootstrap_results = []

    for iteration in range(N_BOOTSTRAP):

        sampled_patients = rng.integers(
            0,
            n_patients,
            size=n_patients
        )

        multiplicities = np.bincount(
            sampled_patients,
            minlength=n_patients
        )

        weights = multiplicities[
            patient_indices
        ].astype(float)

        # Both classes must be represented
        if (
            weights[y_true == 1].sum() == 0
            or weights[y_true == 0].sum() == 0
        ):
            continue

        pauc = weighted_pauc(
            y_true,
            probabilities,
            weights
        )

        bootstrap_results.append({
            "iteration": iteration + 1,
            "pauc": float(pauc)
        })

        if (iteration + 1) % 100 == 0:

            print(
                f"Bootstrap: "
                f"{iteration + 1}/{N_BOOTSTRAP}",
                flush=True
            )

    bootstrap_df = pd.DataFrame(
        bootstrap_results
    )

    assert len(bootstrap_df) > 0

    bootstrap_df.to_csv(
        OUTPUT_DIR / "bootstrap_results.csv",
        index=False
    )

    lower, upper = np.percentile(
        bootstrap_df["pauc"],
        [2.5, 97.5]
    )

    observed_pauc = weighted_pauc(
        y_true,
        probabilities,
        np.ones(len(y_true))
    )

    confidence_interval = {
        "model": MODEL_NAME,
        "pauc": float(observed_pauc),
        "bootstrap_mean": float(
            bootstrap_df["pauc"].mean()
        ),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "valid_bootstraps": len(bootstrap_df)
    }

    pd.DataFrame(
        [confidence_interval]
    ).to_csv(
        OUTPUT_DIR / "confidence_intervals.csv",
        index=False
    )

    return confidence_interval


# ==========================================
# 5. MAIN
# ==========================================

def main():

    # Prevent overwriting previous results
    if OUTPUT_DIR.exists() and any(
        OUTPUT_DIR.iterdir()
    ):
        raise FileExistsError(
            f"{OUTPUT_DIR} already contains results. "
            "Existing results will not be overwritten."
        )

    print("\nFINAL XGBOOST METADATA MODEL")

    # --------------------------------------
    # Load original metadata
    # --------------------------------------

    metadata = read_metadata(
        DATA_DIR / "train-metadata.csv",
        training=True
    )

    test_metadata = read_metadata(
        DATA_DIR / "test-metadata.csv",
        training=False
    )

    development, validation = split_metadata(
        metadata,
        seed=SEED
    )

    # --------------------------------------
    # Verify original split
    # --------------------------------------

    assert len(development) == 329895
    assert len(validation) == 71164

    assert development["patient_id"].nunique() == 835

    assert int(development["target"].sum()) == 310

    assert not (
        set(development["patient_id"])
        & set(validation["patient_id"])
    )

    verify_validation_set(validation)

    print("\nDATA SPLIT")

    print(
        f"Development lesions: {len(development)}"
    )

    print(
        f"Validation lesions: {len(validation)}"
    )

    # --------------------------------------
    # Original metadata features
    # --------------------------------------

    original_features = [
        col for col in development.columns
        if col in test_metadata.columns
        and col not in excluded_columns
    ]

    # --------------------------------------
    # Select optimal hyperparameters
    # --------------------------------------

    experiment, parameters = (
        select_best_hyperparameters()
    )

    # --------------------------------------
    # Feature preparation
    # --------------------------------------

    (
        fit_df,
        val_df,
        available_features,
        cluster_features,
        feature_groups
    ) = prepare_features(
        development.copy(),
        validation.copy(),
        original_features
    )

    features = select_features(
        fit_df,
        available_features,
        feature_groups,
        cluster_features,
        MODEL_NAME
    )

    # Verify XGBoost ablation configuration
    assert not any(
        col.startswith("fe_patient_abs_z_")
        for col in features
    )

    print("\nSELECTED FEATURES")
    print(f"Number of features: {len(features)}")

    for feature in features:
        print(feature)

    # --------------------------------------
    # Train final model
    # --------------------------------------

    print("\nTRAINING FINAL XGBOOST MODEL")

    (
        result,
        probabilities,
        model,
        category_levels
    ) = train_model(
        MODEL_NAME,
        fit_df,
        val_df,
        features,
        parameters,
        model_seed=MODEL_SEED
    )

    assert len(probabilities) == len(validation)
    assert np.isfinite(probabilities).all()
    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    # --------------------------------------
    # Save predictions and model
    # --------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    predictions = val_df[
        ["isic_id", "patient_id", "target"]
    ].copy()

    predictions["probability"] = probabilities

    verify_validation_set(predictions)

    predictions.to_csv(
        OUTPUT_DIR / "final_predictions.csv",
        index=False
    )

    joblib.dump(
        model,
        OUTPUT_DIR / "final_model.joblib"
    )

    model.save_model(
        str(OUTPUT_DIR / "final_model.json")
    )

    # --------------------------------------
    # Save configuration
    # --------------------------------------

    configuration = {
        "model": MODEL_NAME,
        "experiment": experiment,
        "model_seed": MODEL_SEED,
        "hyperparameters": parameters,
        "selected_features": features,
        "categorical_features": list(category_levels),
        "category_levels": category_levels,
        "original_features": available_features,
        "cluster_features": cluster_features,
        "feature_groups": feature_groups,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "n_bootstrap": N_BOOTSTRAP,
        "development_size": len(development),
        "validation_size": len(validation),
        "independent_test_set": False
    }

    save_json(
        OUTPUT_DIR / "final_configuration.json",
        configuration
    )

    pd.DataFrame([result]).to_csv(
        OUTPUT_DIR / "final_metrics.csv",
        index=False
    )

    print("\nFINAL VALIDATION RESULTS")

    print(
        pd.DataFrame([result]).to_string(
            index=False
        )
    )

    # --------------------------------------
    # Bootstrap confidence interval
    # --------------------------------------

    ci = patient_bootstrap(predictions)

    assert np.isclose(
        ci["pauc"],
        result["pauc"],
        atol=1e-8
    )

    # --------------------------------------
    # Final summary
    # --------------------------------------

    summary = {
        **result,
        "ci_lower": ci["ci_lower"],
        "ci_upper": ci["ci_upper"],
        "valid_bootstraps": ci["valid_bootstraps"]
    }

    summary_df = pd.DataFrame([summary])

    summary_df.to_csv(
        OUTPUT_DIR / "final_summary.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("FINAL XGBOOST RESULTS")
    print("=" * 70)

    print(summary_df.to_string(index=False))

    print(
        "\nNote: the original validation set "
        "was previously explored and is not "
        "an independent test set."
    )

    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()