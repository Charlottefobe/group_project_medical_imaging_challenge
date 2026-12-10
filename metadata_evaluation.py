from pathlib import Path
import json
import time
import hashlib
import joblib

import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from catboost import CatBoostClassifier
from xgboost import XGBClassifier

from metadata_model import (
    DATA_DIR,
    SEED,
    OUTER_SEED,
    INNER_SEED,
    N_OUTER_FOLDS,
    N_INNER_FOLDS,
    excluded_columns,
    read_metadata,
    split_metadata,
    StratifiedGroupKFold,
    patient_cluster_analysis,
    evaluate_predictions
)

from metadata_feature_engineering import extract_new_features

from metadata_final_new import (
    MODELS,
    HYPERPARAMETERS,
    select_features,
    save_json,
    file_hash
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

PHASE4_DIR = Path("outputs/metadata_phase4")
OUTPUT_DIR = Path("outputs/metadata_phase5")

MODEL_SEEDS = [42, 123, 456, 789, 2026]

BOOTSTRAP_SEED = 2026
N_BOOTSTRAP = 2000


# ==========================================
# 2. FEATURE PREPARATION
# ==========================================

def prepare_features(fit_df, val_df, original_features):

    available_features = [
        col for col in original_features
        if fit_df[col].nunique(dropna=False) > 1
    ]

    cluster_report = patient_cluster_analysis(
        fit_df,
        available_features
    )

    significant = set(
        cluster_report.loc[
            cluster_report["cluster_significant"].eq(True),
            "parameter"
        ]
    )

    cluster_features = [
        col for col in available_features
        if col in significant
    ]

    assert cluster_features

    fit_df, feature_groups = extract_new_features(fit_df)
    val_df, val_groups = extract_new_features(val_df)

    assert feature_groups == val_groups

    return (
        fit_df,
        val_df,
        available_features,
        cluster_features,
        feature_groups
    )


# ==========================================
# 3. MODEL TRAINING
# ==========================================

def train_model(
    model_name,
    fit_df,
    evaluation_df,
    features,
    hyperparameters,
    model_seed
):

    start_time = time.perf_counter()

    X_train = fit_df[features].copy()
    y_train = fit_df["target"]

    X_val = evaluation_df[features].copy()
    y_val = evaluation_df["target"]

    numerical_cols = [
        col for col in features
        if pd.api.types.is_numeric_dtype(X_train[col])
    ]

    categorical_cols = [
        col for col in features
        if col not in numerical_cols
    ]

    for col in categorical_cols:

        X_train[col] = (
            X_train[col].fillna("unknown").astype(str)
        )

        X_val[col] = (
            X_val[col].fillna("unknown").astype(str)
        )

    n_positive = int(y_train.sum())
    n_negative = len(y_train) - n_positive

    assert n_positive > 0

    scale_pos_weight = n_negative / n_positive

    category_levels = {
        col: X_train[col].unique().tolist()
        for col in categorical_cols
    }

    # --------------------------------------
    # Logistic Regression
    # --------------------------------------

    if model_name == "LogisticRegression":

        numerical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        categorical_pipeline = Pipeline([
            ("encoder", OneHotEncoder(
                handle_unknown="ignore"
            ))
        ])

        preprocessor = ColumnTransformer([
            (
                "numerical",
                numerical_pipeline,
                numerical_cols
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_cols
            )
        ])

        model = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=model_seed,
                **hyperparameters
            ))
        ])

        model.fit(X_train, y_train)

    # --------------------------------------
    # XGBoost
    # --------------------------------------

    elif model_name == "XGBoost":

        for col in categorical_cols:

            categories = category_levels[col]

            X_train[col] = pd.Categorical(
                X_train[col],
                categories=categories
            )

            X_val[col] = pd.Categorical(
                X_val[col],
                categories=categories
            )

        model = XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            enable_categorical=True,
            random_state=model_seed,
            n_jobs=4,
            verbosity=0,
            **hyperparameters
        )

        model.fit(X_train, y_train)

    # --------------------------------------
    # CatBoost
    # --------------------------------------

    elif model_name == "CatBoost":

        model = CatBoostClassifier(
            auto_class_weights="Balanced",
            loss_function="Logloss",
            random_seed=model_seed,
            task_type="CPU",
            thread_count=4,
            verbose=False,
            allow_writing_files=False,
            **hyperparameters
        )

        model.fit(
            X_train,
            y_train,
            cat_features=categorical_cols
        )

    else:

        raise ValueError(model_name)

    # --------------------------------------
    # Evaluation
    # --------------------------------------

    probabilities = model.predict_proba(X_val)[:, 1]

    assert np.isfinite(probabilities).all()

    metrics = evaluate_predictions(
        y_val,
        probabilities
    )

    result = {
        "model": model_name,
        "n_features": len(features),
        "roc_auc": float(metrics["roc_auc"]),
        "pauc": float(metrics["pauc"]),
        "average_precision": float(
            metrics["average_precision"]
        ),
        "time_seconds": float(
            time.perf_counter() - start_time
        )
    }

    return (
        result,
        probabilities,
        model,
        category_levels
    )


# ==========================================
# 4. HYPERPARAMETER SELECTION
# ==========================================

def select_outer_hyperparameters(
    phase4_results,
    outer_fold,
    model_name
):

    subset = phase4_results.loc[
        (phase4_results["outer_fold"] == outer_fold)
        & (phase4_results["model"] == model_name)
    ]

    summary = (
        subset.groupby("experiment")
        .agg(
            mean_pauc=("pauc", "mean"),
            folds=("pauc", "size")
        )
        .reset_index()
    )

    assert set(summary["experiment"]) == set(
        HYPERPARAMETERS[model_name]
    )

    assert (
        summary["folds"] == N_INNER_FOLDS
    ).all()

    best = summary.sort_values(
        ["mean_pauc", "experiment"],
        ascending=[False, True]
    ).iloc[0]

    experiment = best["experiment"]

    return (
        experiment,
        HYPERPARAMETERS[model_name][experiment],
        float(best["mean_pauc"])
    )


# ==========================================
# 5. PATIENT-LEVEL BOOTSTRAP
# ==========================================

def weighted_pauc(y_true, probabilities, weights):

    max_fpr = 0.2

    standardized_pauc = roc_auc_score(
        1 - y_true,
        1 - probabilities,
        max_fpr=max_fpr,
        sample_weight=weights
    )

    return (
        0.5 * max_fpr ** 2
        + (standardized_pauc - 0.5)
        * (max_fpr - 0.5 * max_fpr ** 2)
        / 0.5
    )


def patient_bootstrap(predictions):

    print("\nPATIENT-LEVEL BOOTSTRAP", flush=True)

    reference_model = "CatBoost"

    reference = predictions.loc[
        predictions["model"] == reference_model,
        ["isic_id", "patient_id", "target", "probability"]
    ].copy()

    reference = reference.rename(
        columns={"probability": reference_model}
    )

    for model_name in MODELS:

        if model_name == reference_model:
            continue

        model_predictions = predictions.loc[
            predictions["model"] == model_name,
            ["isic_id", "patient_id", "target", "probability"]
        ].copy()

        model_predictions = model_predictions.rename(
            columns={"probability": model_name}
        )

        assert set(reference["isic_id"]) == set(
            model_predictions["isic_id"]
        )

        n_before = len(reference)

        reference = reference.merge(
            model_predictions,
            on=["isic_id", "patient_id", "target"],
            validate="one_to_one"
        )

        assert len(reference) == n_before

    patients, patient_indices = np.unique(
        reference["patient_id"].to_numpy(),
        return_inverse=True
    )

    n_patients = len(patients)

    y_true = reference["target"].to_numpy()

    probabilities = {
        model_name: reference[model_name].to_numpy()
        for model_name in MODELS
    }

    rng = np.random.default_rng(BOOTSTRAP_SEED)

    bootstrap_results = []

    checkpoint_path = OUTPUT_DIR / "bootstrap_checkpoint.json"

    if checkpoint_path.exists():

        checkpoint = json.loads(
            checkpoint_path.read_text(encoding="utf-8")
        )

        bootstrap_results = checkpoint["results"]
        start_iteration = checkpoint["next_iteration"]

        rng.bit_generator.state = checkpoint["rng_state"]

    else:

        start_iteration = 0

    for iteration in range(start_iteration, N_BOOTSTRAP):

        sampled_patients = rng.integers(
            0,
            n_patients,
            size=n_patients
        )

        counts = np.bincount(
            sampled_patients,
            minlength=n_patients
        )

        weights = counts[patient_indices]

        if np.unique(y_true[weights > 0]).size == 2:

            result = {
                "iteration": iteration
            }

            for model_name in MODELS:

                result[model_name] = float(
                    weighted_pauc(
                        y_true,
                        probabilities[model_name],
                        weights
                    )
                )

            bootstrap_results.append(result)

        if (
            (iteration + 1) % 50 == 0
            or iteration + 1 == N_BOOTSTRAP
        ):

            save_json(
                checkpoint_path,
                {
                    "results": bootstrap_results,
                    "next_iteration": iteration + 1,
                    "rng_state": rng.bit_generator.state
                }
            )

            print(
                f"Bootstrap: {iteration + 1}/{N_BOOTSTRAP}",
                flush=True
            )

    bootstrap_df = pd.DataFrame(bootstrap_results)

    assert len(bootstrap_df) > 0

    bootstrap_df.to_csv(
        OUTPUT_DIR / "bootstrap_results.csv",
        index=False
    )

    # --------------------------------------
    # Confidence intervals
    # --------------------------------------

    confidence_intervals = []

    point_estimates = {}

    for model_name in MODELS:

        point_estimate = weighted_pauc(
            y_true,
            probabilities[model_name],
            np.ones(len(y_true))
        )

        point_estimates[model_name] = point_estimate

        lower, upper = np.percentile(
            bootstrap_df[model_name],
            [2.5, 97.5]
        )

        confidence_intervals.append({
            "model": model_name,
            "pauc": point_estimate,
            "ci_lower": lower,
            "ci_upper": upper,
            "valid_bootstraps": len(bootstrap_df)
        })

    ci_df = pd.DataFrame(confidence_intervals)

    ci_df.to_csv(
        OUTPUT_DIR / "confidence_intervals.csv",
        index=False
    )

    print("\n95% CONFIDENCE INTERVALS")
    print(ci_df.to_string(index=False))

    # --------------------------------------
    # Paired comparisons
    # --------------------------------------

    comparisons = []

    for model_name in MODELS:

        if model_name == reference_model:
            continue

        differences = (
            bootstrap_df[reference_model]
            - bootstrap_df[model_name]
        )

        lower, upper = np.percentile(
            differences,
            [2.5, 97.5]
        )

        comparisons.append({
            "comparison": f"CatBoost - {model_name}",
            "observed_difference": (
                point_estimates[reference_model]
                - point_estimates[model_name]
            ),
            "bootstrap_mean_difference": differences.mean(),
            "ci_lower": lower,
            "ci_upper": upper
        })

    comparison_df = pd.DataFrame(comparisons)

    comparison_df.to_csv(
        OUTPUT_DIR / "paired_comparisons.csv",
        index=False
    )

    print("\nPAIRED MODEL COMPARISONS")
    print(comparison_df.to_string(index=False))


# ==========================================
# 6. FINAL METADATA MODEL
# ==========================================

def train_final_model(
    development,
    validation,
    original_features,
    phase4_results
):

    print("\nTRAINING FINAL METADATA MODEL", flush=True)

    # Select using inner-validation results only.

    tuning_summary = (
        phase4_results.groupby(
            ["model", "experiment"]
        )
        .agg(
            mean_pauc=("pauc", "mean"),
            folds=("pauc", "size")
        )
        .reset_index()
    )

    assert (
        tuning_summary["folds"]
        == N_OUTER_FOLDS * N_INNER_FOLDS
    ).all()

    best = tuning_summary.sort_values(
        ["mean_pauc", "model", "experiment"],
        ascending=[False, True, True]
    ).iloc[0]

    model_name = best["model"]
    experiment = best["experiment"]

    parameters = HYPERPARAMETERS[
        model_name
    ][experiment]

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

    features = select_features(
        fit_df,
        available_features,
        feature_groups,
        cluster_features,
        model_name
    )

    (
        result,
        probabilities,
        model,
        category_levels
    ) = train_model(
        model_name,
        fit_df,
        val_df,
        features,
        parameters,
        model_seed=MODEL_SEEDS[0]
    )

    predictions = val_df[
        ["isic_id", "patient_id", "target"]
    ].copy()

    predictions["probability"] = probabilities

    assert predictions["isic_id"].is_unique

    predictions.to_csv(
        OUTPUT_DIR / "final_predictions.csv",
        index=False
    )

    joblib.dump(
        model,
        OUTPUT_DIR / "final_model.joblib"
    )

    if model_name == "CatBoost":

        model.save_model(
            str(OUTPUT_DIR / "final_model.cbm")
        )

    configuration = {
        "model": model_name,
        "experiment": experiment,
        "model_seed": MODEL_SEEDS[0],
        "hyperparameters": parameters,
        "selected_features": features,
        "categorical_features": list(category_levels),
        "category_levels": category_levels,
        "original_features": available_features,
        "cluster_features": cluster_features,
        "feature_groups": feature_groups
    }

    save_json(
        OUTPUT_DIR / "final_configuration.json",
        configuration
    )

    pd.DataFrame([result]).to_csv(
        OUTPUT_DIR / "final_metrics.csv",
        index=False
    )

    print("\nFINAL MODEL")
    print(f"Model: {model_name}")
    print(f"Configuration: {experiment}")
    print(f"Features: {len(features)}")
    print(f"Hyperparameters: {parameters}")

    print("\nORIGINAL VALIDATION RESULTS")
    print(pd.DataFrame([result]).to_string(index=False))

    print(
        "\nNote: the original validation set was "
        "previously explored and is not an independent test set."
    )


# ==========================================
# 7. MAIN EVALUATION
# ==========================================

def run_phase5():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    prediction_dir = OUTPUT_DIR / "predictions"

    prediction_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    phase4_path = PHASE4_DIR / "results.json"

    phase4_results = pd.DataFrame(
        json.loads(
            phase4_path.read_text(encoding="utf-8")
        )
    )

    expected_keys = {
        (outer, inner, model, experiment)
        for outer in range(1, N_OUTER_FOLDS + 1)
        for inner in range(1, N_INNER_FOLDS + 1)
        for model in MODELS
        for experiment in HYPERPARAMETERS[model]
    }

    actual_keys = set(
        phase4_results[
            ["outer_fold", "inner_fold", "model", "experiment"]
        ].itertuples(index=False, name=None)
    )

    assert actual_keys == expected_keys
    assert len(phase4_results) == len(expected_keys)

    train_path = DATA_DIR / "train-metadata.csv"
    test_path = DATA_DIR / "test-metadata.csv"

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

    original_features = [
        col for col in development.columns
        if col in test_metadata.columns
        and col not in excluded_columns
    ]

    # ======================================
    # Validate phase 4 configuration
    # ======================================

    phase4_manifest = json.loads(
        (PHASE4_DIR / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    assert phase4_manifest["seed"] == SEED
    assert phase4_manifest["outer_seed"] == OUTER_SEED
    assert phase4_manifest["inner_seed"] == INNER_SEED
    assert phase4_manifest["outer_folds"] == N_OUTER_FOLDS
    assert phase4_manifest["inner_folds"] == N_INNER_FOLDS
    assert phase4_manifest["model_seed"] == MODEL_SEEDS[0]

    assert (
        phase4_manifest["hyperparameters"]
        == HYPERPARAMETERS
    )

    assert (
        phase4_manifest["features"]
        == original_features
    )

    data_hashes = {
        "train": file_hash(train_path),
        "test": file_hash(test_path)
    }

    assert phase4_manifest["data_hashes"] == data_hashes

    for name, expected_hash in (
        phase4_manifest["source_hashes"].items()
    ):

        assert file_hash(Path(name)) == expected_hash, (
            f"Phase 4 source changed: {name}"
        )

    # ======================================
    # Checkpoint validation
    # ======================================

    manifest_path = OUTPUT_DIR / "manifest.json"
    results_path = OUTPUT_DIR / "results.json"

    manifest = {
        "seed": SEED,
        "outer_seed": OUTER_SEED,
        "inner_seed": INNER_SEED,
        "outer_folds": N_OUTER_FOLDS,
        "inner_folds": N_INNER_FOLDS,
        "model_seeds": MODEL_SEEDS,
        "models": MODELS,
        "hyperparameters": HYPERPARAMETERS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "n_bootstrap": N_BOOTSTRAP,
        "features": original_features,
        "phase4_hash": file_hash(phase4_path),
        "source_hashes": {
            name: file_hash(Path(name))
            for name in [
                "metadata_evaluation.py",
                "metadata_final_new.py",
                "metadata_model.py",
                "metadata_feature_engineering.py",
                "dataset.py"
            ]
        },
        "data_hashes": data_hashes
    }

    if manifest_path.exists():

        old_manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        if old_manifest != manifest:

            raise RuntimeError(
                "Configuration changed. "
                "Existing checkpoints cannot be reused."
            )

    else:

        if (
            results_path.exists()
            or (OUTPUT_DIR / "bootstrap_checkpoint.json").exists()
        ):

            raise RuntimeError(
                "Checkpoints exist without manifest."
            )

        save_json(manifest_path, manifest)

    if results_path.exists():

        results = json.loads(
            results_path.read_text(encoding="utf-8")
        )

    else:

        results = []

    completed = {
        (
            row["outer_fold"],
            row["model"],
            row["model_seed"]
        )
        for row in results
    }

    total = (
        N_OUTER_FOLDS
        * len(MODELS)
        * len(MODEL_SEEDS)
    )

    assert len(completed) == len(results)

    print("\nPHASE 5: FINAL EVALUATION")

    print(
        f"Already completed: {len(completed)}/{total}",
        flush=True
    )

    # ======================================
    # Outer cross-validation
    # ======================================

    outer_cv = StratifiedGroupKFold(
        n_splits=N_OUTER_FOLDS,
        shuffle=True,
        random_state=OUTER_SEED
    )

    outer_splits = outer_cv.split(
        development,
        development["target"],
        groups=development["patient_id"]
    )

    for outer_fold, (fit_idx, test_idx) in enumerate(
        outer_splits,
        start=1
    ):

        fold_keys = {
            (outer_fold, model_name, model_seed)
            for model_name in MODELS
            for model_seed in MODEL_SEEDS
        }

        if fold_keys.issubset(completed):
            continue

        print(
            f"\nOUTER FOLD {outer_fold}",
            flush=True
        )

        fit_df = development.iloc[fit_idx].copy()
        test_df = development.iloc[test_idx].copy()

        assert not (
            set(fit_df["patient_id"])
            & set(test_df["patient_id"])
        )

        (
            fit_df,
            test_df,
            available_features,
            cluster_features,
            feature_groups
        ) = prepare_features(
            fit_df,
            test_df,
            original_features
        )

        for model_name in MODELS:

            (
                experiment,
                parameters,
                inner_pauc
            ) = select_outer_hyperparameters(
                phase4_results,
                outer_fold,
                model_name
            )

            features = select_features(
                fit_df,
                available_features,
                feature_groups,
                cluster_features,
                model_name
            )

            for model_seed in MODEL_SEEDS:

                key = (
                    outer_fold,
                    model_name,
                    model_seed
                )

                if key in completed:
                    continue

                print(
                    f"Training {model_name} | "
                    f"{experiment} | "
                    f"Seed {model_seed} | "
                    f"{len(features)} features",
                    flush=True
                )

                (
                    result,
                    probabilities,
                    trained_model,
                    _
                ) = train_model(
                    model_name,
                    fit_df,
                    test_df,
                    features,
                    parameters,
                    model_seed
                )

                result.update({
                    "outer_fold": outer_fold,
                    "model_seed": model_seed,
                    "experiment": experiment,
                    "inner_pauc": inner_pauc,
                    "hyperparameters": parameters,
                    "selected_features": features
                })

                predictions = test_df[
                    ["isic_id", "patient_id", "target"]
                ].copy()

                predictions["probability"] = probabilities
                predictions["outer_fold"] = outer_fold
                predictions["model"] = model_name
                predictions["model_seed"] = model_seed

                prediction_path = (
                    prediction_dir
                    / (
                        f"outer_{outer_fold}_"
                        f"{model_name}_"
                        f"seed_{model_seed}.csv"
                    )
                )

                temporary_path = prediction_path.with_suffix(
                    ".tmp"
                )

                predictions.to_csv(
                    temporary_path,
                    index=False
                )

                temporary_path.replace(prediction_path)

                results.append(result)

                save_json(results_path, results)

                completed.add(key)

                del trained_model

                print(
                    f"Outer pAUC: {result['pauc']:.6f}",
                    flush=True
                )

                print(
                    f"Progress: {len(completed)}/{total} "
                    f"({100 * len(completed) / total:.1f}%)",
                    flush=True
                )

    # ======================================
    # 8. Outer evaluation results
    # ======================================

    results_df = pd.DataFrame(results)

    assert len(results_df) == total

    results_df.to_csv(
        OUTPUT_DIR / "outer_results.csv",
        index=False
    )

    primary_results = results_df.loc[
        results_df["model_seed"] == MODEL_SEEDS[0]
    ]

    primary_summary = (
        primary_results.groupby("model")
        .agg(
            folds=("pauc", "size"),
            mean_features=("n_features", "mean"),
            mean_pauc=("pauc", "mean"),
            std_pauc=("pauc", "std"),
            mean_roc=("roc_auc", "mean"),
            mean_ap=("average_precision", "mean"),
            mean_time=("time_seconds", "mean")
        )
        .reset_index()
        .sort_values("mean_pauc", ascending=False)
    )

    print("\nPRIMARY OUTER CROSS-VALIDATION RESULTS")
    print(primary_summary.to_string(index=False))

    primary_summary.to_csv(
        OUTPUT_DIR / "primary_summary.csv",
        index=False
    )

    # ======================================
    # 9. Random seed robustness
    # ======================================

    seed_summary = (
        results_df.groupby(["model", "model_seed"])
        .agg(
            mean_pauc=("pauc", "mean"),
            std_pauc=("pauc", "std"),
            mean_roc=("roc_auc", "mean"),
            mean_ap=("average_precision", "mean")
        )
        .reset_index()
    )

    robustness_summary = (
        seed_summary.groupby("model")
        .agg(
            mean_pauc=("mean_pauc", "mean"),
            std_between_seeds=("mean_pauc", "std"),
            min_seed_pauc=("mean_pauc", "min"),
            max_seed_pauc=("mean_pauc", "max")
        )
        .reset_index()
        .sort_values("mean_pauc", ascending=False)
    )

    print("\nRESULTS PER RANDOM SEED")
    print(seed_summary.to_string(index=False))

    print("\nSEED ROBUSTNESS")
    print(robustness_summary.to_string(index=False))

    seed_summary.to_csv(
        OUTPUT_DIR / "seed_summary.csv",
        index=False
    )

    robustness_summary.to_csv(
        OUTPUT_DIR / "robustness_summary.csv",
        index=False
    )

    # ======================================
    # 10. Out-of-fold predictions
    # ======================================

    oof_results = []
    primary_predictions = []

    for model_name in MODELS:

        for model_seed in MODEL_SEEDS:

            prediction_files = [
                prediction_dir
                / (
                    f"outer_{outer_fold}_"
                    f"{model_name}_"
                    f"seed_{model_seed}.csv"
                )
                for outer_fold in range(
                    1,
                    N_OUTER_FOLDS + 1
                )
            ]

            assert all(
                path.exists()
                for path in prediction_files
            )

            subset = pd.concat(
                [
                    pd.read_csv(path)
                    for path in prediction_files
                ],
                ignore_index=True
            )

            assert len(subset) == len(development)
            assert subset["isic_id"].is_unique

            assert set(subset["isic_id"]) == set(
                development["isic_id"]
            )

            assert np.isfinite(
                subset["probability"]
            ).all()

            metrics = evaluate_predictions(
                subset["target"],
                subset["probability"].to_numpy()
            )

            oof_results.append({
                "model": model_name,
                "model_seed": model_seed,
                **metrics
            })

            if model_seed == MODEL_SEEDS[0]:

                primary_predictions.append(subset)

    oof_df = pd.DataFrame(oof_results)

    print("\nPOOLED OUT-OF-FOLD RESULTS")
    print(oof_df.to_string(index=False))

    oof_df.to_csv(
        OUTPUT_DIR / "oof_metrics.csv",
        index=False
    )

    primary_predictions = pd.concat(
        primary_predictions,
        ignore_index=True
    )

    primary_predictions.to_csv(
        OUTPUT_DIR / "primary_oof_predictions.csv",
        index=False
    )

    # ======================================
    # 11. Confidence intervals
    # ======================================

    patient_bootstrap(primary_predictions)

    # ======================================
    # 12. Train final metadata model
    # ======================================

    train_final_model(
        development,
        validation,
        original_features,
        phase4_results
    )

    print("\nPHASE 5 COMPLETED")

    print(
        f"Results saved in: {OUTPUT_DIR}"
    )


if __name__ == "__main__":

    run_phase5()