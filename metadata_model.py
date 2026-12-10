from pathlib import Path

import pandas as pd

import numpy as np

from sklearn.model_selection import StratifiedGroupKFold

from dataset import read_metadata, split_metadata

DATA_DIR = Path(r"C:\Data\isic-2024-challenge")

SEED = 42

OUTER_SEED = 42

INNER_SEED = 123

N_OUTER_FOLDS = 5

N_INNER_FOLDS = 3

def summarize_dataset(df, name):

    malignant = df[df["target"] == 1]

    return {
        "dataset": name,
        "lesions": len(df),
        "patients": df["patient_id"].nunique(),
        "benign": int((df["target"] == 0).sum()),
        "malignant": len(malignant),
        "malignant_patients": malignant["patient_id"].nunique(),
        "malignant_pct": 100 * len(malignant) / len(df)
    }

excluded_columns = [
    "target",
    "isic_id",
    "patient_id",
    "lesion_id",
    "iddx_full",
    "iddx_1",
    "iddx_2",
    "iddx_3",
    "iddx_4",
    "iddx_5",
    "mel_mitotic_index",
    "mel_thick_mm",
    "copyright_license",
    "attribution"
]

from scipy.stats import mannwhitneyu, chi2_contingency

from dataset import analyze_metadata

def statistical_analysis(df, features):

    # Reuse the original statistical analysis
    report = analyze_metadata(
        df[features + ["target"]].copy()
    )

    report["p_adjusted_BH"] = np.nan
    report["significant_BH"] = False
    report["effect_size"] = np.nan
    report["effect_type"] = ""
    report["min_expected_count"] = np.nan
    report["expected_below_5_pct"] = np.nan

    # ======================================
    # BENJAMINI-HOCHBERG CORRECTION
    # ======================================

    valid = report["p-waarde"].notna()

    p_values = report.loc[
        valid, "p-waarde"
    ].to_numpy(dtype=float)

    m = len(p_values)

    if m > 0:

        order = np.argsort(p_values)

        sorted_p = p_values[order]

        adjusted_sorted = (
            sorted_p * m / np.arange(1, m + 1)
        )

        adjusted_sorted = np.minimum.accumulate(
            adjusted_sorted[::-1]
        )[::-1]

        adjusted_sorted = np.clip(
            adjusted_sorted, 0, 1
        )

        adjusted_p = np.empty(m)
        adjusted_p[order] = adjusted_sorted

        report.loc[
            valid, "p_adjusted_BH"
        ] = adjusted_p

    report["significant_BH"] = (
        report["p_adjusted_BH"] <= 0.05
    )

    # ======================================
    # EFFECT SIZES
    # ======================================

    for idx, row in report.iterrows():

        col = row["parameter"]

        if pd.isna(row["p-waarde"]):
            continue

        valid_data = df[
            [col, "target"]
        ].dropna()

        # Numerical features

        if pd.api.types.is_numeric_dtype(
            valid_data[col]
        ):

            benign = valid_data.loc[
                valid_data["target"] == 0, col
            ]

            malignant = valid_data.loc[
                valid_data["target"] == 1, col
            ]

            if len(benign) == 0 or len(malignant) == 0:
                continue

            u, _ = mannwhitneyu(
                malignant,
                benign,
                alternative="two-sided"
            )

            effect = (
                2 * u / (len(benign) * len(malignant))
                - 1
            )

            report.loc[idx, "effect_size"] = effect

            report.loc[
                idx, "effect_type"
            ] = "Rank-biserial correlation"

        # Categorical features

        else:

            table = pd.crosstab(
                valid_data[col],
                valid_data["target"]
            )

            r, c = table.shape

            if min(r, c) < 2:
                continue

            chi2, _, _, expected = chi2_contingency(
                table,
                correction=False
            )

            n = table.to_numpy().sum()

            cramers_v = np.sqrt(
                chi2 / (n * min(r - 1, c - 1))
            )

            report.loc[
                idx, "effect_size"
            ] = cramers_v

            report.loc[
                idx, "effect_type"
            ] = "Cramer's V"

            report.loc[
                idx, "min_expected_count"
            ] = expected.min()

            report.loc[
                idx, "expected_below_5_pct"
            ] = 100 * (expected < 5).mean()

    report["absolute_effect"] = (
        report["effect_size"].abs()
    )

    return report

import statsmodels.api as sm

import warnings

from statsmodels.stats.multitest import multipletests

def patient_cluster_analysis(df, features):

    results = []

    for col in features:

        print(f"Analyzing: {col}", flush=True)

        data = df[
            [col, "target", "patient_id"]
        ].dropna().copy()

        result = {
            "parameter": col,
            "cluster_p_value": np.nan,
            "odds_ratio": np.nan,
            "CI_lower": np.nan,
            "CI_upper": np.nan,
            "status": "OK"
        }

        # Skip constant features

        if data[col].nunique() < 2:

            result["status"] = "Constant feature"
            results.append(result)
            continue

        if data["target"].nunique() < 2:

            result["status"] = "Only one target class"
            results.append(result)
            continue

        is_numeric = pd.api.types.is_numeric_dtype(
            data[col]
        )

        # ======================================
        # NUMERICAL FEATURES
        # ======================================

        if is_numeric:

            # Express effects per standard deviation

            std = data[col].std()

            if not np.isfinite(std) or std == 0:

                result["status"] = "Invalid variance"
                results.append(result)
                continue

            X = pd.DataFrame({
                "feature": (
                    data[col] - data[col].mean()
                ) / std
            })

        # ======================================
        # CATEGORICAL FEATURES
        # ======================================

        else:

            table = pd.crosstab(
                data[col],
                data["target"]
            )

            # Avoid unstable estimates caused
            # by very rare categories

            if (table < 5).any().any():

                result["status"] = "Sparse categories"
                results.append(result)
                continue

            X = pd.get_dummies(
                data[col],
                drop_first=True,
                dtype=float
            )

        X = sm.add_constant(
            X,
            has_constant="add"
        )

        y = data["target"]

        groups = data["patient_id"]

        # ======================================
        # LOGISTIC REGRESSION
        # ======================================

        try:

            with warnings.catch_warnings(
                record=True
            ) as caught:

                warnings.simplefilter("always")

                model = sm.GLM(
                    y,
                    X,
                    family=sm.families.Binomial()
                )

                fitted = model.fit(
                    cov_type="cluster",
                    cov_kwds={
                        "groups": groups
                    },
                    maxiter=100
                )

            if not fitted.converged:

                result["status"] = "Not converged"
                results.append(result)
                continue

            if caught:

                result["status"] = "; ".join(
                    str(w.message) for w in caught
                )

                results.append(result)
                continue

            if not (
                np.isfinite(fitted.params).all()
                and np.isfinite(fitted.bse).all()
                and (fitted.bse > 0).all()
            ):

                result["status"] = "Invalid estimates"
                results.append(result)
                continue

            # Numerical feature:
            # test its individual coefficient

            if is_numeric:

                result["cluster_p_value"] = (
                    fitted.pvalues.iloc[1]
                )

                beta = fitted.params.iloc[1]

                ci = fitted.conf_int().iloc[1]

                result["odds_ratio"] = np.exp(beta)

                result["CI_lower"] = np.exp(ci.iloc[0])

                result["CI_upper"] = np.exp(ci.iloc[1])

            # Categorical feature:
            # joint Wald test of all coefficients

            else:

                n_coefficients = X.shape[1]

                R = np.eye(n_coefficients)[1:]

                covariance = (
                    R @ fitted.cov_params().to_numpy() @ R.T
                )

                if np.linalg.matrix_rank(covariance) < len(R):

                    result["status"] = "Singular covariance"
                    results.append(result)
                    continue

                wald = fitted.wald_test(
                    R,
                    scalar=True
                )

                result["cluster_p_value"] = float(
                    wald.pvalue
                )

        except Exception as error:

            result["status"] = str(error)

        results.append(result)

    cluster_report = pd.DataFrame(results)

    # ======================================
    # MULTIPLE TESTING CORRECTION
    # ======================================

    valid = (
        cluster_report["cluster_p_value"].notna()
        & np.isfinite(cluster_report["cluster_p_value"])
    )

    cluster_report["cluster_p_BH"] = np.nan

    if valid.any():

        adjusted = multipletests(
            cluster_report.loc[
                valid, "cluster_p_value"
            ],
            alpha=0.05,
            method="fdr_bh"
        )[1]

        cluster_report.loc[
            valid, "cluster_p_BH"
        ] = adjusted

    cluster_report["cluster_significant"] = (
        cluster_report["cluster_p_BH"]
        .le(0.05)
        .where(valid)
    )

    return cluster_report

import time

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

from sklearn.compose import ColumnTransformer

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression

from catboost import CatBoostClassifier

from xgboost import XGBClassifier

from lightgbm import LGBMClassifier

MODEL_SEED = 42

MODEL_NAMES = [
    "LogisticRegression",
    "CatBoost",
    "XGBoost",
    "LightGBM"
]

def evaluate_predictions(y_true, probabilities):

    roc_auc = roc_auc_score(
        y_true, probabilities
    )

    ap = average_precision_score(
        y_true, probabilities
    )

    max_fpr = 0.2

    partial_auc = roc_auc_score(
        1 - y_true,
        1 - probabilities,
        max_fpr=max_fpr
    )

    pauc = (
        0.5 * max_fpr**2
        + (partial_auc - 0.5)
        * (max_fpr - 0.5 * max_fpr**2)
        / 0.5
    )

    return {
        "roc_auc": roc_auc,
        "pauc": pauc,
        "average_precision": ap
    }

def train_baseline(
    model_name,
    fit_df,
    evaluation_df,
    features,
    model_seed=MODEL_SEED
):

    start_time = time.perf_counter()

    # Remove constant features using training only

    selected_features = [
        col for col in features
        if fit_df[col].nunique(dropna=False) > 1
    ]

    X_train = fit_df[selected_features].copy()
    y_train = fit_df["target"]

    X_val = evaluation_df[selected_features].copy()
    y_val = evaluation_df["target"]

    numerical_cols = [
        col for col in selected_features
        if pd.api.types.is_numeric_dtype(
            X_train[col]
        )
    ]

    categorical_cols = [
        col for col in selected_features
        if col not in numerical_cols
    ]

    # Handle categorical missing values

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
    # M1. LOGISTIC REGRESSION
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
                random_state=model_seed
            ))
        ])

        model.fit(X_train, y_train)

    # ======================================
    # M2. CATBOOST
    # ======================================

    elif model_name == "CatBoost":

        model = CatBoostClassifier(
            iterations=500,
            depth=6,
            learning_rate=0.05,
            l2_leaf_reg=3,
            auto_class_weights="Balanced",
            loss_function="Logloss",
            random_seed=model_seed,
            task_type="CPU",
            thread_count=4,
            verbose=False,
            allow_writing_files=False
        )

        model.fit(
            X_train,
            y_train,
            cat_features=categorical_cols
        )

    # ======================================
    # M3. XGBOOST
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
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            enable_categorical=True,
            random_state=model_seed,
            n_jobs=4,
            verbosity=0
        )

        model.fit(X_train, y_train)

    # ======================================
    # M4. LIGHTGBM
    # ======================================

    elif model_name == "LightGBM":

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

        model = LGBMClassifier(
            n_estimators=500,
            max_depth=6,
            num_leaves=31,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            objective="binary",
            random_state=model_seed,
            n_jobs=4,
            verbosity=-1
        )

        model.fit(X_train, y_train)

    else:

        raise ValueError(
            f"Unknown model: {model_name}"
        )

    # ======================================
    # EVALUATION
    # ======================================

    probabilities = model.predict_proba(
        X_val
    )[:, 1]

    assert np.isfinite(probabilities).all()

    metrics = evaluate_predictions(
        y_val,
        probabilities
    )

    elapsed_time = (
        time.perf_counter() - start_time
    )

    return {
        "model": model_name,
        "n_features": len(selected_features),
        **metrics,
        "time_seconds": elapsed_time
    }

def main():
    metadata = read_metadata(
        DATA_DIR / "train-metadata.csv",
        training=True
    )

    test_metadata = read_metadata(
        DATA_DIR / "test-metadata.csv",
        training=False
    )

    assert metadata["isic_id"].is_unique

    train_df, val_df = split_metadata(
        metadata,
        seed=SEED
    )

    summary = pd.DataFrame([
        summarize_dataset(metadata, "Full dataset"),
        summarize_dataset(train_df, "Development"),
        summarize_dataset(val_df, "Original validation")
    ])

    print("\nDATASET SUMMARY")

    print(summary.to_string(index=False))

    available_features = [
        col for col in train_df.columns
        if col in test_metadata.columns
        and col not in excluded_columns
    ]

    print("\nAVAILABLE FEATURES:", len(available_features))

    print("\nEXCLUDED COLUMNS:")

    for col in train_df.columns:
        if col not in available_features:
            print(col)

    feature_summary = pd.DataFrame({
        "feature": available_features,
        "dtype": [
            str(train_df[col].dtype)
            for col in available_features
        ],
        "missing_pct": [
            100 * train_df[col].isna().mean()
            for col in available_features
        ],
        "unique_values": [
            train_df[col].nunique()
            for col in available_features
        ]
    })

    feature_summary = feature_summary.sort_values(
        "missing_pct",
        ascending=False
    )

    print("\nFEATURE SUMMARY")

    print(feature_summary.to_string(index=False))

    outer_cv = StratifiedGroupKFold(
        n_splits=N_OUTER_FOLDS,
        shuffle=True,
        random_state=OUTER_SEED
    )

    outer_results = []

    inner_results = []

    outer_counts = np.zeros(len(train_df), dtype=int)

    for outer_fold, (outer_train_idx, outer_val_idx) in enumerate(
        outer_cv.split(
            train_df,
            train_df["target"],
            train_df["patient_id"]
        ),
        start=1
    ):

        outer_train = train_df.iloc[outer_train_idx]
        outer_val = train_df.iloc[outer_val_idx]

        outer_counts[outer_val_idx] += 1

        assert not (
            set(outer_train["patient_id"])
            & set(outer_val["patient_id"])
        )

        assert outer_train["target"].nunique() == 2
        assert outer_val["target"].nunique() == 2

        outer_results.append(
            summarize_dataset(
                outer_train,
                f"Outer {outer_fold} train"
            )
        )

        outer_results.append(
            summarize_dataset(
                outer_val,
                f"Outer {outer_fold} validation"
            )
        )

        inner_cv = StratifiedGroupKFold(
            n_splits=N_INNER_FOLDS,
            shuffle=True,
            random_state=INNER_SEED
        )

        inner_counts = np.zeros(len(outer_train), dtype=int)

        for inner_fold, (inner_train_idx, inner_val_idx) in enumerate(
            inner_cv.split(
                outer_train,
                outer_train["target"],
                outer_train["patient_id"]
            ),
            start=1
        ):

            inner_train = outer_train.iloc[inner_train_idx]
            inner_val = outer_train.iloc[inner_val_idx]

            inner_counts[inner_val_idx] += 1

            assert not (
                set(inner_train["patient_id"])
                & set(inner_val["patient_id"])
            )

            assert inner_train["target"].nunique() == 2
            assert inner_val["target"].nunique() == 2

            inner_results.append(
                summarize_dataset(
                    inner_train,
                    f"Outer {outer_fold} - Inner {inner_fold} train"
                )
            )

            inner_results.append(
                summarize_dataset(
                    inner_val,
                    f"Outer {outer_fold} - Inner {inner_fold} val"
                )
            )

        assert np.all(inner_counts == 1)

    assert np.all(outer_counts == 1)

    print("\nOUTER CROSS-VALIDATION")

    print(pd.DataFrame(outer_results).to_string(index=False))

    print("\nINNER CROSS-VALIDATION")

    print(pd.DataFrame(inner_results).to_string(index=False))

    print("\nALL SPLIT CHECKS PASSED")

    report = statistical_analysis(
        train_df,
        available_features
    )

    print("\n" + "=" * 80)

    print("STATISTICAL FEATURE ANALYSIS")

    print("=" * 80)

    print(
        report[[
            "parameter",
            "p-waarde",
            "p_adjusted_BH",
            "significant_BH",
            "effect_size",
            "effect_type"
        ]]
        .sort_values("p_adjusted_BH")
        .to_string(index=False)
    )

    n_tested = report["p-waarde"].notna().sum()

    n_original = (
        report["p-waarde"] <= 0.05
    ).sum()

    n_corrected = report["significant_BH"].sum()

    print("\nMULTIPLE TESTING SUMMARY")

    print("Number of features tested:", n_tested)

    print("Significant before correction:", n_original)

    print("Significant after BH correction:", n_corrected)

    print("Removed by correction:", n_original - n_corrected)

    print("\nTOP 10 NUMERICAL FEATURES BY EFFECT SIZE")

    numerical_report = report[
        report["effect_type"] == "Rank-biserial correlation"
    ]

    print(
        numerical_report[[
            "parameter",
            "effect_size",
            "p_adjusted_BH"
        ]]
        .sort_values(
            "effect_size",
            key=lambda x: x.abs(),
            ascending=False
        )
        .head(10)
        .to_string(index=False)
    )

    print("\nCATEGORICAL FEATURES BY EFFECT SIZE")

    categorical_report = report[
        report["effect_type"] == "Cramer's V"
    ]

    print(
        categorical_report[[
            "parameter",
            "effect_size",
            "p_adjusted_BH",
            "min_expected_count",
            "expected_below_5_pct"
        ]]
        .sort_values(
            "effect_size",
            ascending=False
        )
        .to_string(index=False)
    )

    print("\nSTATISTICAL ANALYSIS COMPLETED")

    cluster_report = patient_cluster_analysis(
        train_df,
        available_features
    )

    print("\n" + "=" * 80)

    print("PATIENT-CLUSTERED ANALYSIS")

    print("=" * 80)

    print(
        cluster_report
        .sort_values("cluster_p_BH")
        .to_string(index=False)
    )

    statistical_comparison = report.merge(
        cluster_report,
        on="parameter",
        how="left"
    )

    print("\nCOMPARISON OF STATISTICAL METHODS")

    print(
        statistical_comparison[[
            "parameter",
            "p-waarde",
            "p_adjusted_BH",
            "cluster_p_value",
            "cluster_p_BH",
            "cluster_significant",
            "status"
        ]]
        .sort_values("cluster_p_BH")
        .to_string(index=False)
    )

    print("\nSTATISTICAL SUMMARY")

    print(
        "Original significant:",
        (report["p-waarde"] <= 0.05).sum()
    )

    print(
        "Significant after BH:",
        report["significant_BH"].sum()
    )

    print(
        "Successfully tested with clustered regression:",
        cluster_report["cluster_p_value"].notna().sum()
    )

    print(
        "Significant after clustered regression and BH:",
        (cluster_report["cluster_significant"] == True).sum()
    )

    print(
        "Features without valid clustered p-value:",
        cluster_report["cluster_p_value"].isna().sum()
    )

    print("\nPATIENT-CLUSTERED ANALYSIS COMPLETED")

    baseline_results = []

    outer_cv = StratifiedGroupKFold(
        n_splits=N_OUTER_FOLDS,
        shuffle=True,
        random_state=OUTER_SEED
    )

    total_fits = (
        N_OUTER_FOLDS
        * N_INNER_FOLDS
        * len(MODEL_NAMES)
    )

    fit_number = 0

    for outer_fold, (outer_train_idx, _) in enumerate(
        outer_cv.split(
            train_df,
            train_df["target"],
            train_df["patient_id"]
        ),
        start=1
    ):

        outer_train = train_df.iloc[
            outer_train_idx
        ]

        inner_cv = StratifiedGroupKFold(
            n_splits=N_INNER_FOLDS,
            shuffle=True,
            random_state=INNER_SEED
        )

        for inner_fold, (
            inner_train_idx,
            inner_val_idx
        ) in enumerate(
            inner_cv.split(
                outer_train,
                outer_train["target"],
                outer_train["patient_id"]
            ),
            start=1
        ):

            inner_train = outer_train.iloc[
                inner_train_idx
            ]

            inner_val = outer_train.iloc[
                inner_val_idx
            ]

            assert not (
                set(inner_train["patient_id"])
                & set(inner_val["patient_id"])
            )

            for model_name in MODEL_NAMES:

                fit_number += 1

                print(
                    f"\nFit {fit_number}/{total_fits}"
                    f" | Outer {outer_fold}"
                    f" | Inner {inner_fold}"
                    f" | {model_name}",
                    flush=True
                )

                result = train_baseline(
                    model_name,
                    inner_train,
                    inner_val,
                    available_features
                )

                result["outer_fold"] = outer_fold
                result["inner_fold"] = inner_fold

                baseline_results.append(result)

                print(
                    f"ROC AUC: {result['roc_auc']:.6f}"
                )

                print(
                    f"pAUC: {result['pauc']:.6f}"
                )

                print(
                    "Average Precision: "
                    f"{result['average_precision']:.6f}"
                )

                print(
                    f"Time: {result['time_seconds']:.1f}s"
                )

    baseline_df = pd.DataFrame(
        baseline_results
    )

    print("\nALL BASELINE RESULTS")

    print(
        baseline_df.to_string(index=False)
    )

    outer_summary = (
        baseline_df
        .groupby(["outer_fold", "model"])
        .agg(
            mean_pauc=("pauc", "mean"),
            std_pauc=("pauc", "std"),
            mean_roc_auc=("roc_auc", "mean"),
            mean_ap=("average_precision", "mean")
        )
        .reset_index()
    )

    print("\nBASELINE RESULTS PER OUTER FOLD")

    print(
        outer_summary.to_string(index=False)
    )

    best_per_outer = outer_summary.loc[
        outer_summary
        .groupby("outer_fold")["mean_pauc"]
        .idxmax()
    ]

    print("\nBEST BASELINE PER OUTER FOLD")

    print(
        best_per_outer.to_string(index=False)
    )

    baseline_summary = (
        baseline_df
        .groupby("model")
        .agg(
            mean_pauc=("pauc", "mean"),
            std_pauc=("pauc", "std"),
            mean_roc_auc=("roc_auc", "mean"),
            std_roc_auc=("roc_auc", "std"),
            mean_ap=("average_precision", "mean"),
            std_ap=("average_precision", "std"),
            mean_time=("time_seconds", "mean")
        )
        .sort_values(
            "mean_pauc",
            ascending=False
        )
    )

    print("\n" + "=" * 80)

    print("BASELINE MODEL COMPARISON")

    print("=" * 80)

    print(baseline_summary.to_string())

    print("\nBASELINE ANALYSIS COMPLETED")

if __name__ == "__main__":
    main()
