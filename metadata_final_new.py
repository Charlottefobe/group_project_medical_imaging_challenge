from pathlib import Path
import json
import hashlib
import time

import numpy as np
import pandas as pd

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


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_SEED = 42

OUTPUT_DIR = Path("outputs/metadata_phase4")

MODELS = [
    "LogisticRegression",
    "XGBoost",
    "CatBoost"
]

HYPERPARAMETERS = {

    "LogisticRegression": {
        "HP0_reference": {"C": 1.0},
        "HP1": {"C": 0.01},
        "HP2": {"C": 0.1},
        "HP3": {"C": 0.5},
        "HP4": {"C": 5.0},
        "HP5": {"C": 10.0}
    },

    "XGBoost": {
        "HP0_reference": {
            "max_depth": 6,
            "learning_rate": 0.05,
            "n_estimators": 500
        },
        "HP1": {
            "max_depth": 3,
            "learning_rate": 0.05,
            "n_estimators": 500
        },
        "HP2": {
            "max_depth": 4,
            "learning_rate": 0.05,
            "n_estimators": 500
        },
        "HP3": {
            "max_depth": 4,
            "learning_rate": 0.03,
            "n_estimators": 500
        },
        "HP4": {
            "max_depth": 4,
            "learning_rate": 0.03,
            "n_estimators": 500,
            "reg_lambda": 10
        },
        "HP5": {
            "max_depth": 6,
            "learning_rate": 0.03,
            "n_estimators": 500,
            "reg_lambda": 10
        }
    },

    "CatBoost": {
        "HP0_reference": {
            "depth": 6,
            "learning_rate": 0.05,
            "iterations": 500,
            "l2_leaf_reg": 3
        },
        "HP1": {
            "depth": 3,
            "learning_rate": 0.05,
            "iterations": 500,
            "l2_leaf_reg": 3
        },
        "HP2": {
            "depth": 4,
            "learning_rate": 0.05,
            "iterations": 500,
            "l2_leaf_reg": 3
        },
        "HP3": {
            "depth": 4,
            "learning_rate": 0.03,
            "iterations": 500,
            "l2_leaf_reg": 3
        },
        "HP4": {
            "depth": 4,
            "learning_rate": 0.03,
            "iterations": 500,
            "l2_leaf_reg": 10
        },
        "HP5": {
            "depth": 6,
            "learning_rate": 0.03,
            "iterations": 500,
            "l2_leaf_reg": 10
        }
    }
}


# ==========================================
# 2. CHECKPOINT FUNCTIONS
# ==========================================

def save_json(path, data):

    temporary_path = path.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    temporary_path.replace(path)


def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


# ==========================================
# 3. FEATURE CONFIGURATIONS
# ==========================================

def select_features(
    fit_df,
    original_features,
    feature_groups,
    cluster_features,
    model_name
):

    if model_name == "LogisticRegression":

        # FE7 without interaction features

        features = (
            cluster_features
            + feature_groups["geometry"]
            + feature_groups["color"]
            + feature_groups["patient"]
        )

    elif model_name == "XGBoost":

        # FE7 without absolute z-scores

        patient_features = [
            col for col in feature_groups["patient"]
            if not col.startswith("fe_patient_abs_z_")
        ]

        features = (
            cluster_features
            + feature_groups["geometry"]
            + feature_groups["color"]
            + feature_groups["interactions"]
            + patient_features
        )

    elif model_name == "CatBoost":

        # FE5: original + patient features

        features = (
            original_features
            + feature_groups["patient"]
        )

    else:

        raise ValueError(model_name)

    features = list(dict.fromkeys(features))

    # Remove constant features using training only

    features = [
        col for col in features
        if fit_df[col].nunique(dropna=False) > 1
    ]

    return features


# ==========================================
# 4. TRAINING FUNCTION
# ==========================================

def train_model(
    model_name,
    fit_df,
    evaluation_df,
    features,
    hyperparameters,
    model_seed=MODEL_SEED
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
            X_train[col]
            .fillna("unknown")
            .astype(str)
        )

        X_val[col] = (
            X_val[col]
            .fillna("unknown")
            .astype(str)
        )

    n_positive = int(y_train.sum())
    n_negative = len(y_train) - n_positive

    scale_pos_weight = n_negative / n_positive

    # ======================================
    # LOGISTIC REGRESSION
    # ======================================

    if model_name == "LogisticRegression":

        numerical_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy="median"
            )),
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

    # ======================================
    # XGBOOST
    # ======================================

    elif model_name == "XGBoost":

        for col in categorical_cols:

            categories = X_train[col].unique()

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

    # ======================================
    # CATBOOST
    # ======================================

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

    # ======================================
    # EVALUATION
    # ======================================

    probabilities = model.predict_proba(X_val)[:, 1]

    assert np.isfinite(probabilities).all()

    metrics = evaluate_predictions(
        y_val,
        probabilities
    )

    return {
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


# ==========================================
# 5. HYPERPARAMETER OPTIMIZATION
# ==========================================

def run_phase4():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results_path = OUTPUT_DIR / "results.json"
    manifest_path = OUTPUT_DIR / "manifest.json"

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

    development, _ = split_metadata(
        metadata,
        seed=SEED
    )

    original_features = [
        col for col in development.columns
        if col in test_metadata.columns
        and col not in excluded_columns
    ]

    # ======================================
    # CHECKPOINT VALIDATION
    # ======================================

    manifest = {
        "seed": SEED,
        "outer_seed": OUTER_SEED,
        "inner_seed": INNER_SEED,
        "model_seed": MODEL_SEED,
        "outer_folds": N_OUTER_FOLDS,
        "inner_folds": N_INNER_FOLDS,
        "hyperparameters": HYPERPARAMETERS,
        "features": original_features,
        "source_hashes": {
            name: file_hash(Path(name))
            for name in [
                "metadata_final.py",
                "metadata_model.py",
                "metadata_feature_engineering.py",
                "dataset.py"
            ]
        },
        "data_hashes": {
            "train": file_hash(train_path),
            "test": file_hash(test_path)
        }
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

        if results_path.exists():

            raise RuntimeError(
                "Results exist without manifest."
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
            row["inner_fold"],
            row["model"],
            row["experiment"]
        )
        for row in results
    }

    total = (
        N_OUTER_FOLDS
        * N_INNER_FOLDS
        * sum(
            len(HYPERPARAMETERS[model])
            for model in MODELS
        )
    )

    print("\nPHASE 4: HYPERPARAMETER OPTIMIZATION")

    print(
        f"Already completed: {len(completed)}/{total}",
        flush=True
    )

    # ======================================
    # OUTER CROSS-VALIDATION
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

    for outer_fold, (outer_train_idx, _) in enumerate(
        outer_splits,
        start=1
    ):

        outer_train = development.iloc[
            outer_train_idx
        ].copy()

        inner_cv = StratifiedGroupKFold(
            n_splits=N_INNER_FOLDS,
            shuffle=True,
            random_state=INNER_SEED
        )

        inner_splits = inner_cv.split(
            outer_train,
            outer_train["target"],
            groups=outer_train["patient_id"]
        )

        # ==================================
        # INNER CROSS-VALIDATION
        # ==================================

        for inner_fold, (fit_idx, val_idx) in enumerate(
            inner_splits,
            start=1
        ):

            fold_keys = {
                (
                    outer_fold,
                    inner_fold,
                    model,
                    experiment
                )
                for model in MODELS
                for experiment in HYPERPARAMETERS[model]
            }

            if fold_keys.issubset(completed):

                continue

            print(
                f"\nOUTER {outer_fold} | "
                f"INNER {inner_fold}",
                flush=True
            )

            fit_df = outer_train.iloc[fit_idx].copy()
            val_df = outer_train.iloc[val_idx].copy()

            assert not (
                set(fit_df["patient_id"])
                & set(val_df["patient_id"])
            )

            available_features = [
                col for col in original_features
                if fit_df[col].nunique(dropna=False) > 1
            ]

            # ==============================
            # CLUSTER FEATURE SELECTION
            # ==============================

            selection_path = (
                OUTPUT_DIR
                / f"selection_{outer_fold}_{inner_fold}.json"
            )

            if selection_path.exists():

                cluster_features = json.loads(
                    selection_path.read_text(
                        encoding="utf-8"
                    )
                )

            else:

                cluster_report = patient_cluster_analysis(
                    fit_df,
                    available_features
                )

                significant = set(
                    cluster_report.loc[
                        cluster_report[
                            "cluster_significant"
                        ].eq(True),
                        "parameter"
                    ]
                )

                cluster_features = [
                    col for col in available_features
                    if col in significant
                ]

                save_json(
                    selection_path,
                    cluster_features
                )

            assert cluster_features

            assert set(cluster_features).issubset(
                available_features
            )

            # ==============================
            # FEATURE ENGINEERING
            # ==============================

            fit_df, feature_groups = extract_new_features(
                fit_df
            )

            val_df, val_groups = extract_new_features(
                val_df
            )

            assert feature_groups == val_groups

            # ==============================
            # MODEL OPTIMIZATION
            # ==============================

            for model_name in MODELS:

                features = select_features(
                    fit_df,
                    available_features,
                    feature_groups,
                    cluster_features,
                    model_name
                )

                for experiment, parameters in (
                    HYPERPARAMETERS[model_name].items()
                ):

                    key = (
                        outer_fold,
                        inner_fold,
                        model_name,
                        experiment
                    )

                    if key in completed:

                        continue

                    print(
                        f"Training {model_name} | "
                        f"{experiment} | "
                        f"{len(features)} features",
                        flush=True
                    )

                    result = train_model(
                        model_name,
                        fit_df,
                        val_df,
                        features,
                        parameters
                    )

                    result.update({
                        "outer_fold": outer_fold,
                        "inner_fold": inner_fold,
                        "experiment": experiment,
                        "hyperparameters": parameters,
                        "selected_features": features
                    })

                    results.append(result)

                    save_json(
                        results_path,
                        results
                    )

                    completed.add(key)

                    print(
                        f"pAUC: {result['pauc']:.6f}",
                        flush=True
                    )

                    print(
                        f"Progress: {len(completed)}/{total} "
                        f"({100 * len(completed) / total:.1f}%)",
                        flush=True
                    )

    # ======================================
    # 6. RESULTS
    # ======================================

    results_df = pd.DataFrame(results)

    assert len(results_df) == total

    reference = results_df.loc[
        results_df["experiment"] == "HP0_reference",
        [
            "model",
            "outer_fold",
            "inner_fold",
            "pauc"
        ]
    ].rename(
        columns={"pauc": "reference_pauc"}
    )

    results_df = results_df.merge(
        reference,
        on=[
            "model",
            "outer_fold",
            "inner_fold"
        ],
        validate="many_to_one"
    )

    results_df["delta_pauc"] = (
        results_df["pauc"]
        - results_df["reference_pauc"]
    )

    summary = (
        results_df.groupby(
            ["model", "experiment"]
        )
        .agg(
            folds=("pauc", "size"),
            mean_features=("n_features", "mean"),
            mean_pauc=("pauc", "mean"),
            std_pauc=("pauc", "std"),
            mean_delta=("delta_pauc", "mean"),
            mean_roc=("roc_auc", "mean"),
            mean_ap=("average_precision", "mean"),
            mean_time=("time_seconds", "mean")
        )
        .reset_index()
        .sort_values(
            "mean_pauc",
            ascending=False
        )
    )

    print("\nALL HYPERPARAMETER RESULTS")

    print(
        results_df.drop(
            columns=["selected_features"]
        ).to_string(index=False)
    )

    print("\nHYPERPARAMETER SUMMARY")

    print(summary.to_string(index=False))

    # ======================================
    # 7. BEST CONFIGURATION PER MODEL
    # ======================================

    best_per_model = (
        summary.sort_values(
            ["mean_pauc", "experiment"],
            ascending=[False, True]
        )
        .groupby("model", sort=False)
        .head(1)
    )

    print("\nBEST CONFIGURATION PER MODEL")

    print(
        best_per_model.to_string(index=False)
    )

    # ======================================
    # 8. BEST CONFIGURATION PER OUTER FOLD
    # ======================================

    outer_summary = (
        results_df.groupby([
            "outer_fold",
            "model",
            "experiment"
        ])
        .agg(
            folds=("pauc", "size"),
            mean_pauc=("pauc", "mean"),
            mean_roc=("roc_auc", "mean"),
            mean_ap=("average_precision", "mean")
        )
        .reset_index()
    )

    assert (
        outer_summary["folds"] == N_INNER_FOLDS
    ).all()

    best_per_outer = (
        outer_summary.sort_values(
            ["mean_pauc", "model", "experiment"],
            ascending=[False, True, True]
        )
        .groupby("outer_fold", sort=True)
        .head(1)
        .sort_values("outer_fold")
    )

    print("\nBEST CONFIGURATION PER OUTER TRAINING SET")

    print(
        best_per_outer.to_string(index=False)
    )

    # ======================================
    # 9. SAVE RESULTS
    # ======================================

    results_df.to_csv(
        OUTPUT_DIR / "results.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "summary.csv",
        index=False
    )

    best_per_model.to_csv(
        OUTPUT_DIR / "best_per_model.csv",
        index=False
    )

    best_per_outer.to_csv(
        OUTPUT_DIR / "best_per_outer.csv",
        index=False
    )

    print("\nPHASE 4 COMPLETED")

    print(
        f"Results saved in: {OUTPUT_DIR}"
    )


if __name__ == "__main__":

    run_phase4()