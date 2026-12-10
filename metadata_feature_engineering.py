from io import StringIO
import numpy as np
import pandas as pd
from pathlib import Path
import json
import hashlib
from metadata_model import (
    DATA_DIR, SEED, OUTER_SEED, INNER_SEED,
    N_OUTER_FOLDS, N_INNER_FOLDS, excluded_columns,
    read_metadata, split_metadata, StratifiedGroupKFold,
    statistical_analysis, patient_cluster_analysis, train_baseline
)

EPS = 1e-8
MODELS = ["LogisticRegression", "CatBoost", "XGBoost"]
MODE = "3B"
OUTPUT_DIR = Path("outputs/metadata_phase3b")

# Previous phase 2 terminal results (rounded as printed).
BASELINE_CSV = """model,n_features,roc_auc,pauc,average_precision,time_seconds,outer_fold,inner_fold
LogisticRegression,39,0.883503,0.121519,0.036926,15.898852,1,1
CatBoost,39,0.894412,0.126603,0.021099,93.428305,1,1
XGBoost,39,0.928712,0.150254,0.028248,29.200782,1,1
LightGBM,39,0.668456,0.030858,0.003654,10.952342,1,1
LogisticRegression,39,0.855598,0.105222,0.015984,18.060617,1,2
CatBoost,39,0.875886,0.110926,0.023962,108.329233,1,2
XGBoost,39,0.900888,0.126115,0.027291,9.620607,1,2
LightGBM,39,0.576926,0.021442,0.002288,5.164765,1,2
LogisticRegression,39,0.835764,0.090544,0.013513,14.934163,1,3
CatBoost,39,0.902368,0.131390,0.033784,60.513555,1,3
XGBoost,39,0.868078,0.109715,0.030089,10.566183,1,3
LightGBM,39,0.695060,0.038739,0.002037,4.738757,1,3
LogisticRegression,39,0.876072,0.111229,0.043364,12.789236,2,1
CatBoost,39,0.877962,0.100165,0.035349,65.079615,2,1
XGBoost,39,0.898411,0.115428,0.049379,10.570947,2,1
LightGBM,39,0.729963,0.040837,0.003218,2.849941,2,1
LogisticRegression,39,0.859954,0.100023,0.014320,8.469148,2,2
CatBoost,39,0.900272,0.128881,0.034133,51.542132,2,2
XGBoost,39,0.880477,0.118026,0.016555,10.952547,2,2
LightGBM,39,0.688041,0.033209,0.003449,5.278470,2,2
LogisticRegression,39,0.882242,0.119000,0.021855,8.746254,2,3
CatBoost,39,0.903983,0.127804,0.034979,51.599121,2,3
XGBoost,39,0.909350,0.132909,0.044098,9.278909,2,3
LightGBM,39,0.764713,0.046805,0.004933,3.915256,2,3
LogisticRegression,39,0.873331,0.114970,0.011797,11.961021,3,1
CatBoost,39,0.895267,0.115343,0.032508,51.276061,3,1
XGBoost,39,0.903833,0.121187,0.031652,10.915169,3,1
LightGBM,39,0.742890,0.039918,0.009207,4.289505,3,1
LogisticRegression,39,0.870619,0.098932,0.018354,10.364155,3,2
CatBoost,39,0.880203,0.102691,0.051067,64.176604,3,2
XGBoost,39,0.898432,0.126299,0.034512,11.903100,3,2
LightGBM,39,0.708439,0.036899,0.002997,4.881645,3,2
LogisticRegression,39,0.858166,0.101249,0.025105,8.311531,3,3
CatBoost,39,0.908327,0.135841,0.028112,61.173692,3,3
XGBoost,39,0.913918,0.133095,0.026409,13.330044,3,3
LightGBM,39,0.616149,0.027780,0.001349,5.173492,3,3
LogisticRegression,39,0.853917,0.092416,0.018944,8.484343,4,1
CatBoost,39,0.874858,0.109004,0.053401,62.242552,4,1
XGBoost,39,0.867062,0.098778,0.057372,12.384431,4,1
LightGBM,39,0.615002,0.030055,0.001765,5.052902,4,1
LogisticRegression,39,0.847707,0.099916,0.025125,7.360911,4,2
CatBoost,39,0.859706,0.100470,0.030100,61.419436,4,2
XGBoost,39,0.890269,0.120091,0.032516,12.186004,4,2
LightGBM,39,0.709411,0.036445,0.002766,7.247856,4,2
LogisticRegression,39,0.903930,0.131213,0.035918,9.181771,4,3
CatBoost,39,0.917181,0.140234,0.065386,65.112821,4,3
XGBoost,39,0.926650,0.147410,0.034762,12.907663,4,3
LightGBM,39,0.664844,0.030735,0.003487,6.453116,4,3
LogisticRegression,39,0.883906,0.116009,0.022785,8.786958,5,1
CatBoost,39,0.879605,0.104130,0.027337,60.782158,5,1
XGBoost,39,0.911741,0.129915,0.048834,12.394709,5,1
LightGBM,39,0.724468,0.039244,0.003908,5.813611,5,1
LogisticRegression,39,0.868987,0.108035,0.027064,10.066172,5,2
CatBoost,39,0.884153,0.117487,0.022857,58.147189,5,2
XGBoost,39,0.861716,0.112882,0.028555,12.065622,5,2
LightGBM,39,0.670839,0.031708,0.003209,6.708349,5,2
LogisticRegression,39,0.885462,0.116674,0.018295,8.742336,5,3
CatBoost,39,0.869424,0.099959,0.032563,63.111373,5,3
XGBoost,39,0.860430,0.093608,0.026032,13.459961,5,3
LightGBM,39,0.643801,0.028576,0.002716,6.441883,5,3
"""

def extract_new_features(df):

    df = df.copy()

    # --------------------------------------
    # A. GEOMETRICAL FEATURES
    # --------------------------------------

    df["fe_circularity"] = (
        4 * np.pi * df["tbp_lv_areaMM2"]
        / (df["tbp_lv_perimeterMM"] ** 2 + EPS)
    )

    df["fe_aspect_ratio"] = (
        df["tbp_lv_minorAxisMM"]
        / (df["clin_size_long_diam_mm"] + EPS)
    )

    df["fe_relative_area"] = (
        df["tbp_lv_areaMM2"]
        / (
            np.pi
            * (df["clin_size_long_diam_mm"] / 2) ** 2
            + EPS
        )
    )

    geometry_features = [
        "fe_circularity",
        "fe_aspect_ratio",
        "fe_relative_area"
    ]

    # --------------------------------------
    # B. COLOR FEATURES
    # --------------------------------------

    df["fe_total_color_contrast"] = np.sqrt(
        df["tbp_lv_deltaA"] ** 2
        + df["tbp_lv_deltaB"] ** 2
        + df["tbp_lv_deltaL"] ** 2
    )

    df["fe_chromatic_contrast"] = np.sqrt(
        df["tbp_lv_deltaA"] ** 2
        + df["tbp_lv_deltaB"] ** 2
    )

    df["fe_relative_luminance_variation"] = (
        df["tbp_lv_stdL"]
        / (df["tbp_lv_L"].abs() + EPS)
    )

    df["fe_luminance_variation_ratio"] = (
        df["tbp_lv_stdL"]
        / (df["tbp_lv_stdLExt"].abs() + EPS)
    )

    df["fe_color_variation_contrast"] = (
        df["tbp_lv_color_std_mean"]
        * df["fe_total_color_contrast"]
    )

    color_features = [
        "fe_total_color_contrast",
        "fe_chromatic_contrast",
        "fe_relative_luminance_variation",
        "fe_luminance_variation_ratio",
        "fe_color_variation_contrast"
    ]

    # --------------------------------------
    # C. INTERACTION FEATURES
    # --------------------------------------

    df["fe_size_color"] = (
        df["clin_size_long_diam_mm"]
        * df["tbp_lv_color_std_mean"]
    )

    df["fe_size_asymmetry"] = (
        df["clin_size_long_diam_mm"]
        * df["tbp_lv_symm_2axis"]
    )

    df["fe_border_color"] = (
        df["tbp_lv_norm_border"]
        * df["tbp_lv_norm_color"]
    )

    df["fe_shape_color"] = (
        df["tbp_lv_eccentricity"]
        * df["fe_total_color_contrast"]
    )

    df["fe_asymmetry_color"] = (
        df["tbp_lv_symm_2axis"]
        * df["tbp_lv_color_std_mean"]
    )

    df["fe_shape_asymmetry"] = (
        df["tbp_lv_eccentricity"]
        * df["tbp_lv_symm_2axis"]
    )

    interaction_features = [
        "fe_size_color",
        "fe_size_asymmetry",
        "fe_border_color",
        "fe_shape_color",
        "fe_asymmetry_color",
        "fe_shape_asymmetry"
    ]

    # --------------------------------------
    # D. PATIENT-RELATIVE FEATURES
    # --------------------------------------

    patient_features = []

    df["fe_patient_lesion_count"] = (
        df.groupby("patient_id")["isic_id"]
        .transform("size")
    )

    patient_features.append(
        "fe_patient_lesion_count"
    )

    patient_columns = [
        "clin_size_long_diam_mm",
        "tbp_lv_areaMM2",
        "tbp_lv_H",
        "tbp_lv_deltaA",
        "tbp_lv_deltaB",
        "tbp_lv_deltaL",
        "tbp_lv_color_std_mean",
        "tbp_lv_norm_border",
        "tbp_lv_symm_2axis",
        "tbp_lv_eccentricity"
    ]

    for col in patient_columns:

        patient_mean = (
            df.groupby("patient_id")[col]
            .transform("mean")
        )

        patient_std = (
            df.groupby("patient_id")[col]
            .transform("std")
        )

        # Relative deviation from patient mean
        z_name = f"fe_patient_z_{col}"

        df[z_name] = (
            (df[col] - patient_mean)
            / (patient_std + EPS)
        )

        # Absolute deviation
        abs_name = f"fe_patient_abs_z_{col}"

        df[abs_name] = df[z_name].abs()

        # Percentile within patient
        rank_name = f"fe_patient_rank_{col}"

        df[rank_name] = (
            df.groupby("patient_id")[col]
            .rank(pct=True)
        )

        patient_features.extend([
            z_name,
            abs_name,
            rank_name
        ])

    # Combine feature groups
    feature_groups = {
        "geometry": geometry_features,
        "color": color_features,
        "interactions": interaction_features,
        "patient": patient_features
    }

    new_features = (
        geometry_features
        + color_features
        + interaction_features
        + patient_features
    )

    # Replace invalid numerical values
    df[new_features] = df[new_features].replace(
        [np.inf, -np.inf],
        np.nan
    )

    return df, feature_groups

def main():
    metadata = read_metadata(DATA_DIR / "train-metadata.csv", training=True)
    test = read_metadata(DATA_DIR / "test-metadata.csv", training=False)
    development, _ = split_metadata(metadata, seed=SEED)
    features = [c for c in development.columns
                if c in test.columns and c not in excluded_columns]
    baseline = pd.read_csv(StringIO(BASELINE_CSV))
    results = []
    outer = StratifiedGroupKFold(n_splits=N_OUTER_FOLDS, shuffle=True,
                                random_state=OUTER_SEED)
    for o, (ti, _) in enumerate(outer.split(development, development.target,
                                            development.patient_id), 1):
        outer_train = development.iloc[ti]
        inner = StratifiedGroupKFold(n_splits=N_INNER_FOLDS, shuffle=True,
                                    random_state=INNER_SEED)
        for i, (tr, va) in enumerate(inner.split(outer_train, outer_train.target,
                                                outer_train.patient_id), 1):
            fit = outer_train.iloc[tr]
            val = outer_train.iloc[va]
            assert not set(fit.patient_id) & set(val.patient_id)
            cols = [c for c in features if fit[c].nunique(dropna=False) > 1]
            print(f"\nOuter {o}, inner {i}: feature selection", flush=True)
            report = statistical_analysis(fit, cols)
            cluster = patient_cluster_analysis(fit, cols)
            ranked = report.dropna(subset=["p-waarde"]).sort_values(
                ["p-waarde", "parameter"])["parameter"].tolist()
            selections = {
                "F0_all": cols,
                "F1_significant": report.loc[report["p-waarde"] <= .05, "parameter"].tolist(),
                "F2_BH": report.loc[report["significant_BH"], "parameter"].tolist(),
                "F3_cluster_BH": cluster.loc[cluster["cluster_significant"].eq(True), "parameter"].tolist(),
                **{f"F{j}_top{k}": ranked[:k] for j, k in [(4,10),(5,20),(6,30)]}
            }
            for model in MODELS:
                previous = baseline.loc[(baseline.model == model) &
                    (baseline.outer_fold == o) & (baseline.inner_fold == i)]
                assert len(previous) == 1
                old = previous.iloc[0].to_dict()
                assert old["n_features"] == len(cols)
                cache = {tuple(cols): old}
                for name, selected in selections.items():
                    # Keep original column order, including for duplicate sets.
                    key = tuple(c for c in cols if c in selected)
                    if not key:
                        print(f"Skipping {name}: empty selection")
                        continue
                    if key not in cache:
                        print(f"Training {model} | {name} | {len(key)} features", flush=True)
                        cache[key] = train_baseline(model, fit, val, list(key))
                    result = dict(cache[key], outer_fold=o, inner_fold=i,
                                  experiment=name)
                    results.append(result)
                    print(f"{model} | {name}: pAUC {result['pauc']:.6f}", flush=True)
    df = pd.DataFrame(results)
    ref = df[df.experiment == "F0_all"][["model", "outer_fold", "inner_fold", "pauc"]]
    df = df.merge(ref.rename(columns={"pauc":"baseline_pauc"}),
                  on=["model", "outer_fold", "inner_fold"], validate="many_to_one")
    df["delta_pauc"] = df.pauc - df.baseline_pauc
    print("\nALL FEATURE SELECTION RESULTS")
    print(df.to_string(index=False))
    summary = df.groupby(["model", "experiment"]).agg(
        folds=("pauc", "size"), mean_features=("n_features", "mean"),
        mean_pauc=("pauc", "mean"), std_pauc=("pauc", "std"),
        mean_delta=("delta_pauc", "mean"), mean_roc=("roc_auc", "mean"),
        mean_ap=("average_precision", "mean")).reset_index()
    print("\nFEATURE SELECTION SUMMARY")
    print(summary.sort_values(["model", "mean_pauc"], ascending=[True,False]).to_string(index=False))
    per_outer = df.groupby(["outer_fold", "model", "experiment"]).agg(
        folds=("pauc", "size"), mean_pauc=("pauc", "mean")).reset_index()
    complete = per_outer[per_outer.folds == N_INNER_FOLDS]
    print("\nBEST FEATURE SELECTION PER OUTER TRAINING SET")
    print(complete.loc[complete.groupby("outer_fold").mean_pauc.idxmax()].to_string(index=False))


    
def run_phase3b():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_path = OUTPUT_DIR / "results.json"
    manifest_path = OUTPUT_DIR / "manifest.json"

    def save_json(path, data):
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(data, indent=2, allow_nan=False),
            encoding="utf-8"
        )
        temporary.replace(path)

    # Load original metadata
    metadata = read_metadata(
        DATA_DIR / "train-metadata.csv",
        training=True
    )

    test = read_metadata(
        DATA_DIR / "test-metadata.csv",
        training=False
    )

    development, _ = split_metadata(
        metadata, seed=SEED
    )

    features = [
        c for c in development.columns
        if c in test.columns
        and c not in excluded_columns
    ]

    baseline = pd.read_csv(StringIO(BASELINE_CSV))

    # Check that saved results belong to this configuration
    manifest = {
        "seed": SEED,
        "outer_seed": OUTER_SEED,
        "inner_seed": INNER_SEED,
        "outer_folds": N_OUTER_FOLDS,
        "inner_folds": N_INNER_FOLDS,
        "models": MODELS,
        "features": features,
        "source_hashes": {
            name: hashlib.sha256(
                Path(name).read_bytes()
            ).hexdigest()
            for name in [
                "metadata_feature_engineering.py",
                "metadata_model.py",
                "dataset.py"
            ]
        },
        "data_hashes": {
            name: hashlib.sha256(
                (DATA_DIR / name).read_bytes()
            ).hexdigest()
            for name in [
                "train-metadata.csv",
                "test-metadata.csv"
            ]
        }
    }

    if manifest_path.exists():
        previous_manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        if previous_manifest != manifest:
            raise RuntimeError(
                "Configuration changed. Use a new output directory."
            )
    else:
        if results_path.exists():
            raise RuntimeError("Checkpoint manifest missing.")

        save_json(manifest_path, manifest)

    # Resume completed experiments
    results = (
        json.loads(results_path.read_text(encoding="utf-8"))
        if results_path.exists()
        else []
    )

    completed = {
        (
            r["outer_fold"],
            r["inner_fold"],
            r["model"],
            r["experiment"]
        )
        for r in results
    }

    total = (
        N_OUTER_FOLDS
        * N_INNER_FOLDS
        * len(MODELS)
        * 8
    )

    print("\nPHASE 3B: FEATURE ENGINEERING")
    print(f"Already completed: {len(completed)}/{total}")

    outer = StratifiedGroupKFold(
        n_splits=N_OUTER_FOLDS,
        shuffle=True,
        random_state=OUTER_SEED
    )

    for o, (ti, _) in enumerate(
        outer.split(
            development,
            development.target,
            development.patient_id
        ), 1
    ):
        outer_train = development.iloc[ti]

        inner = StratifiedGroupKFold(
            n_splits=N_INNER_FOLDS,
            shuffle=True,
            random_state=INNER_SEED
        )

        for i, (tr, va) in enumerate(
            inner.split(
                outer_train,
                outer_train.target,
                outer_train.patient_id
            ), 1
        ):
            print(f"\nOUTER {o} | INNER {i}", flush=True)

            fold_results = [
                r for r in results
                if r["outer_fold"] == o
                and r["inner_fold"] == i
            ]

            if len(fold_results) == len(MODELS) * 8:
                print("Fold already completed.")
                continue

            fit = outer_train.iloc[tr].copy()
            val = outer_train.iloc[va].copy()

            assert not (
                set(fit.patient_id) & set(val.patient_id)
            )

            cols = [
                c for c in features
                if fit[c].nunique(dropna=False) > 1
            ]

            # Cluster-based selection: training data only
            selection_path = (
                OUTPUT_DIR / f"selection_{o}_{i}.json"
            )

            if selection_path.exists():
                cluster_cols = json.loads(
                    selection_path.read_text(
                        encoding="utf-8"
                    )
                )
            else:
                cluster = patient_cluster_analysis(
                    fit, cols
                )

                selected = cluster.loc[
                    cluster["cluster_significant"].eq(True),
                    "parameter"
                ].tolist()

                cluster_cols = [
                    c for c in cols if c in selected
                ]

                save_json(selection_path, cluster_cols)

            assert cluster_cols
            assert set(cluster_cols).issubset(cols)

            # Engineer features separately
            fit, groups = extract_new_features(fit)
            val, val_groups = extract_new_features(val)

            assert groups == val_groups

            all_new = (
                groups["geometry"]
                + groups["color"]
                + groups["interactions"]
                + groups["patient"]
            )

            assert len(all_new) == 45

            experiments = {
                "FE0_all": cols,
                "FE1_cluster_BH": cluster_cols,
                "FE2_geometry": cols + groups["geometry"],
                "FE3_color": cols + groups["color"],
                "FE4_interactions": cols + groups["interactions"],
                "FE5_patient": cols + groups["patient"],
                "FE6_all_extended": cols + all_new,
                "FE7_cluster_extended": cluster_cols + all_new
            }

            for model in MODELS:
                for name, selected_features in experiments.items():

                    key = (o, i, model, name)

                    if key in completed:
                        print(f"Skipping {model} | {name}")
                        continue

                    if name == "FE0_all":
                        previous = baseline.loc[
                            (baseline.model == model)
                            & (baseline.outer_fold == o)
                            & (baseline.inner_fold == i)
                        ]

                        assert len(previous) == 1

                        result = previous.iloc[0].to_dict()

                        assert result["n_features"] == len(cols)

                    else:
                        print(
                            f"Training {model} | {name} | "
                            f"{len(selected_features)} features",
                            flush=True
                        )

                        result = train_baseline(
                            model,
                            fit,
                            val,
                            selected_features
                        )

                    result = dict(
                        result,
                        outer_fold=o,
                        inner_fold=i,
                        experiment=name,
                        selected_features=selected_features
                    )

                    # Save immediately after each model
                    results.append(result)
                    save_json(results_path, results)
                    completed.add(key)

                    print(
                        f"{model} | {name}: "
                        f"pAUC {result['pauc']:.6f}",
                        flush=True
                    )

                    print(
                        f"Progress: {len(completed)}/{total} "
                        f"({100 * len(completed) / total:.1f}%)",
                        flush=True
                    )

    # Final results
    df = pd.DataFrame(results)

    assert len(df) == total

    reference = df.loc[
        df.experiment == "FE0_all",
        ["model", "outer_fold", "inner_fold", "pauc"]
    ]

    df = df.merge(
        reference.rename(
            columns={"pauc": "baseline_pauc"}
        ),
        on=["model", "outer_fold", "inner_fold"],
        validate="many_to_one"
    )

    df["delta_pauc"] = (
        df["pauc"] - df["baseline_pauc"]
    )

    summary = df.groupby(
        ["model", "experiment"]
    ).agg(
        folds=("pauc", "size"),
        mean_features=("n_features", "mean"),
        mean_pauc=("pauc", "mean"),
        std_pauc=("pauc", "std"),
        mean_delta=("delta_pauc", "mean"),
        mean_roc=("roc_auc", "mean"),
        mean_ap=("average_precision", "mean"),
        mean_time=("time_seconds", "mean")
    ).reset_index()

    summary = summary.sort_values(
        ["model", "mean_pauc"],
        ascending=[True, False]
    )

    print("\nALL FEATURE ENGINEERING RESULTS")
    print(
        df.drop(columns="selected_features")
        .to_string(index=False)
    )

    print("\nFEATURE ENGINEERING SUMMARY")
    print(summary.to_string(index=False))

    per_outer = df.groupby(
        ["outer_fold", "model", "experiment"]
    ).agg(
        folds=("pauc", "size"),
        mean_pauc=("pauc", "mean")
    ).reset_index()

    complete = per_outer[
        per_outer.folds == N_INNER_FOLDS
    ]

    best_per_outer = complete.loc[
        complete.groupby("outer_fold")
        .mean_pauc.idxmax()
    ]

    print("\nBEST CONFIGURATION PER OUTER TRAINING SET")
    print(best_per_outer.to_string(index=False))

    df.to_csv(
        OUTPUT_DIR / "results.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "summary.csv",
        index=False
    )

    best_per_outer.to_csv(
        OUTPUT_DIR / "best_per_outer.csv",
        index=False
    )

    print("\nPHASE 3B COMPLETED")
    print(f"Results saved in {OUTPUT_DIR}")

if __name__ == "__main__":
    if MODE == "3A":
        main()
    elif MODE == "3B":
        run_phase3b()
    else:
        raise ValueError(f"Unknown mode: {MODE}")