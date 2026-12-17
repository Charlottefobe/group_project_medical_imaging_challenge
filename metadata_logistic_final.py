
from pathlib import Path
import json
import joblib

import numpy as np
import pandas as pd

from metadata_model import (
    DATA_DIR,
    SEED,
    OUTER_SEED,
    INNER_SEED,
    N_OUTER_FOLDS,
    N_INNER_FOLDS,
    excluded_columns,
    read_metadata,
    split_metadata
)

from metadata_final_new import (
    HYPERPARAMETERS,
    select_features,
    save_json,
    file_hash
)

from metadata_evaluation import (
    prepare_features,
    train_model
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

PHASE4_DIR = Path("outputs/metadata_phase4")

PHASE5_DIR = Path("outputs/metadata_phase5")

OUTPUT_DIR = Path("outputs/metadata_logistic_final")

MODEL_NAME = "LogisticRegression"

MODEL_SEED = 42


# ==========================================
# 2. SOURCE VALIDATION
# ==========================================

def validate_source_hashes(manifest, phase_name):

    for name, expected_hash in (
        manifest["source_hashes"].items()
    ):

        path = Path(name)

        if not path.exists():

            raise FileNotFoundError(
                f"{phase_name}: missing source file {name}"
            )

        actual_hash = file_hash(path)

        if actual_hash.lower() != expected_hash.lower():

            raise RuntimeError(
                f"{phase_name} source changed: {name}\n"
                f"Expected: {expected_hash}\n"
                f"Actual:   {actual_hash}"
            )

        print(f"Verified: {name}")


# ==========================================
# 3. FINAL LOGISTIC REGRESSION
# ==========================================

def run_final_logistic():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nFINAL LOGISTIC REGRESSION MODEL")

    # ======================================
    # 4. LOAD PHASE 4 RESULTS
    # ======================================

    phase4_path = PHASE4_DIR / "results.json"

    phase4_manifest_path = (
        PHASE4_DIR / "manifest.json"
    )

    phase5_manifest_path = (
        PHASE5_DIR / "manifest.json"
    )

    phase4_results = pd.DataFrame(
        json.loads(
            phase4_path.read_text(encoding="utf-8")
        )
    )

    phase4_manifest = json.loads(
        phase4_manifest_path.read_text(
            encoding="utf-8"
        )
    )

    phase5_manifest = json.loads(
        phase5_manifest_path.read_text(
            encoding="utf-8"
        )
    )

    logistic_results = phase4_results.loc[
        phase4_results["model"] == MODEL_NAME
    ].copy()

    expected_keys = {
        (outer, inner, experiment)
        for outer in range(1, N_OUTER_FOLDS + 1)
        for inner in range(1, N_INNER_FOLDS + 1)
        for experiment in HYPERPARAMETERS[MODEL_NAME]
    }

    actual_keys = set(
        logistic_results[
            ["outer_fold", "inner_fold", "experiment"]
        ].itertuples(index=False, name=None)
    )

    assert actual_keys == expected_keys

    assert len(logistic_results) == len(expected_keys)

    # ======================================
    # 5. SELECT BEST HYPERPARAMETERS
    # ======================================

    summary = (
        logistic_results.groupby("experiment")
        .agg(
            mean_pauc=("pauc", "mean"),
            std_pauc=("pauc", "std"),
            folds=("pauc", "size")
        )
        .reset_index()
        .sort_values(
            ["mean_pauc", "experiment"],
            ascending=[False, True]
        )
    )

    assert (
        summary["folds"]
        == N_OUTER_FOLDS * N_INNER_FOLDS
    ).all()

    best = summary.iloc[0]

    experiment = best["experiment"]

    parameters = HYPERPARAMETERS[
        MODEL_NAME
    ][experiment]

    print("\nHYPERPARAMETER SUMMARY")

    print(summary.to_string(index=False))

    print("\nSELECTED CONFIGURATION")

    print(f"Model: {MODEL_NAME}")

    print(f"Experiment: {experiment}")

    print(f"Hyperparameters: {parameters}")

    print(
        f"Inner mean pAUC: "
        f"{best['mean_pauc']:.6f}"
    )

    # ======================================
    # 6. VALIDATE PHASE 4 CONFIGURATION
    # ======================================

    assert phase4_manifest["seed"] == SEED

    assert phase4_manifest["outer_seed"] == OUTER_SEED

    assert phase4_manifest["inner_seed"] == INNER_SEED

    assert (
        phase4_manifest["outer_folds"]
        == N_OUTER_FOLDS
    )

    assert (
        phase4_manifest["inner_folds"]
        == N_INNER_FOLDS
    )

    assert (
        phase4_manifest["model_seed"]
        == MODEL_SEED
    )

    assert (
        phase4_manifest["hyperparameters"]
        == HYPERPARAMETERS
    )

    # ======================================
    # 7. VALIDATE SOURCE FILES
    # ======================================

    print("\nVERIFYING PHASE 4 SOURCE FILES")

    # Phase 4 recorded metadata_final.py.
    # Validate the original registered filenames.

    validate_source_hashes(
        phase4_manifest,
        "Phase 4"
    )

    print("\nVERIFYING PHASE 5 SOURCE FILES")

    # Phase 5 used metadata_final_new.py
    # and metadata_evaluation.py.

    assert (
        "metadata_final_new.py"
        in phase5_manifest["source_hashes"]
    )

    assert (
        "metadata_evaluation.py"
        in phase5_manifest["source_hashes"]
    )

    validate_source_hashes(
        phase5_manifest,
        "Phase 5"
    )

    print(
        "\nPhase 4 and phase 5 "
        "source hashes verified."
    )

    # ======================================
    # 8. VALIDATE DATA FILES
    # ======================================

    train_path = DATA_DIR / "train-metadata.csv"

    test_path = DATA_DIR / "test-metadata.csv"

    data_hashes = {
        "train": file_hash(train_path),
        "test": file_hash(test_path)
    }

    assert (
        phase4_manifest["data_hashes"]
        == data_hashes
    )

    print("\nData hashes verified.")

    # ======================================
    # 9. LOAD ORIGINAL DATA SPLIT
    # ======================================

    metadata = read_metadata(
        train_path,
        training=True
    )

    test_metadata = read_metadata(
        test_path,
        training=False
    )

    development, validation = split_metadata(
        metadata,
        seed=SEED
    )

    assert not (
        set(development["patient_id"])
        & set(validation["patient_id"])
    )

    assert development["isic_id"].is_unique

    assert validation["isic_id"].is_unique

    print("\nDATA SPLIT")

    print(
        f"Training samples: {len(development)}"
    )

    print(
        f"Validation samples: {len(validation)}"
    )

    print(
        f"Training malignant: "
        f"{development['target'].sum()}"
    )

    print(
        f"Validation malignant: "
        f"{validation['target'].sum()}"
    )

    original_features = [
        col for col in development.columns
        if col in test_metadata.columns
        and col not in excluded_columns
    ]

    assert (
        phase4_manifest["features"]
        == original_features
    )

    # ======================================
    # 10. REPRODUCIBILITY MANIFEST
    # ======================================

    manifest = {
        "model": MODEL_NAME,
        "experiment": experiment,
        "hyperparameters": parameters,
        "model_seed": MODEL_SEED,
        "seed": SEED,
        "outer_seed": OUTER_SEED,
        "inner_seed": INNER_SEED,
        "outer_folds": N_OUTER_FOLDS,
        "inner_folds": N_INNER_FOLDS,
        "phase4_hash": file_hash(phase4_path),
        "phase4_manifest_hash": file_hash(
            phase4_manifest_path
        ),
        "phase5_manifest_hash": file_hash(
            phase5_manifest_path
        ),
        "data_hashes": data_hashes,
        "source_hashes": {
            name: file_hash(Path(name))
            for name in [
                "metadata_logistic_final.py",
                "metadata_evaluation.py",
                "metadata_final_new.py",
                "metadata_final.py",
                "metadata_model.py",
                "metadata_feature_engineering.py",
                "dataset.py"
            ]
        },
        "provenance_note": (
            "Phase 4 registered metadata_final.py. "
            "Phase 5 registered metadata_final_new.py. "
            "Both manifests were validated separately."
        )
    }

    manifest_path = OUTPUT_DIR / "manifest.json"

    if manifest_path.exists():

        old_manifest = json.loads(
            manifest_path.read_text(
                encoding="utf-8"
            )
        )

        if old_manifest != manifest:

            raise RuntimeError(
                "Configuration changed. "
                "Existing results cannot be reused."
            )

    else:

        if any(OUTPUT_DIR.iterdir()):

            raise RuntimeError(
                "Output files exist without manifest."
            )

        save_json(
            manifest_path,
            manifest
        )

    # ======================================
    # 11. CHECK COMPLETION
    # ======================================

    completed_path = OUTPUT_DIR / "completed.json"

    if completed_path.exists():

        required_files = [
            "final_model.joblib",
            "final_predictions.csv",
            "final_configuration.json",
            "final_metrics.csv",
            "hyperparameter_summary.csv"
        ]

        assert all(
            (OUTPUT_DIR / name).exists()
            for name in required_files
        )

        print("\nMODEL ALREADY COMPLETED")

        print(
            pd.read_csv(
                OUTPUT_DIR / "final_metrics.csv"
            ).to_string(index=False)
        )

        return

    # ======================================
    # 12. FEATURE PREPARATION
    # ======================================

    print("\nFEATURE PREPARATION")

    (
        fit_df,
        val_df,
        available_features,
        cluster_features,
        feature_groups
    ) = prepare_features(
        development,
        validation,
        original_features
    )

    # ======================================
    # 13. FEATURE SELECTION
    # ======================================

    features = select_features(
        fit_df,
        available_features,
        feature_groups,
        cluster_features,
        MODEL_NAME
    )

    assert len(features) > 0

    assert len(features) == len(set(features))

    assert "target" not in features

    assert "patient_id" not in features

    assert "isic_id" not in features

    assert not (
        set(features) & set(excluded_columns)
    )

    print("\nSELECTED FEATURES")

    for feature in features:

        print(feature)

    print(
        f"\nTotal features: {len(features)}"
    )

    # ======================================
    # 14. TRAIN FINAL MODEL
    # ======================================

    print(
        "\nTRAINING FINAL LOGISTIC REGRESSION"
    )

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

    probabilities = np.asarray(probabilities)

    assert len(probabilities) == len(validation)

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    # ======================================
    # 15. SAVE VALIDATION PREDICTIONS
    # ======================================

    predictions = val_df[
        ["isic_id", "patient_id", "target"]
    ].copy()

    predictions["probability"] = probabilities

    assert predictions["isic_id"].is_unique

    assert set(predictions["isic_id"]) == set(
        validation["isic_id"]
    )

    # Verify alignment with the original split.

    original_labels = validation[
        ["isic_id", "patient_id", "target"]
    ]

    checked = predictions.merge(
        original_labels,
        on="isic_id",
        suffixes=("_pred", "_original"),
        validate="one_to_one"
    )

    assert len(checked) == len(validation)

    assert (
        checked["target_pred"]
        == checked["target_original"]
    ).all()

    assert (
        checked["patient_id_pred"]
        == checked["patient_id_original"]
    ).all()

    predictions.to_csv(
        OUTPUT_DIR / "final_predictions.csv",
        index=False
    )

    # ======================================
    # 16. SAVE TRAINED MODEL
    # ======================================

    joblib.dump(
        model,
        OUTPUT_DIR / "final_model.joblib"
    )

    # ======================================
    # 17. SAVE MODEL CONFIGURATION
    # ======================================

    configuration = {
        "model": MODEL_NAME,
        "experiment": experiment,
        "model_seed": MODEL_SEED,
        "hyperparameters": parameters,
        "selected_features": features,
        "categorical_features": [
            col for col in features
            if not pd.api.types.is_numeric_dtype(
                fit_df[col]
            )
        ],
        "category_levels": category_levels,
        "original_features": available_features,
        "cluster_features": cluster_features,
        "feature_groups": feature_groups,
        "training_samples": len(development),
        "validation_samples": len(validation),
        "validation_note": (
            "The original validation set was "
            "previously explored and is not "
            "an independent test set."
        )
    }

    save_json(
        OUTPUT_DIR / "final_configuration.json",
        configuration
    )

    # ======================================
    # 18. SAVE EVALUATION RESULTS
    # ======================================

    result_df = pd.DataFrame([result])

    result_df.to_csv(
        OUTPUT_DIR / "final_metrics.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "hyperparameter_summary.csv",
        index=False
    )

    save_json(
        completed_path,
        {"completed": True}
    )

    # ======================================
    # 19. PRINT FINAL RESULTS
    # ======================================

    print("\nFINAL MODEL")

    print(f"Model: {MODEL_NAME}")

    print(f"Configuration: {experiment}")

    print(f"Features: {len(features)}")

    print(f"Hyperparameters: {parameters}")

    print("\nORIGINAL VALIDATION RESULTS")

    print(
        result_df.to_string(index=False)
    )

    print(
        "\nNote: the original validation set was "
        "previously explored and is not "
        "an independent test set."
    )

    print(
        "\nFINAL LOGISTIC REGRESSION COMPLETED"
    )

    print(
        f"Results saved in: {OUTPUT_DIR}"
    )


# ==========================================
# 20. MAIN
# ==========================================

if __name__ == "__main__":

    run_final_logistic()
