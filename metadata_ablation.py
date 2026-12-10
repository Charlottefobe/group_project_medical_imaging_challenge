
from pathlib import Path
import json
import hashlib
import pandas as pd

from metadata_feature_engineering import (
    extract_new_features,
    DATA_DIR,
    SEED,
    OUTER_SEED,
    INNER_SEED,
    N_OUTER_FOLDS,
    N_INNER_FOLDS,
    read_metadata,
    split_metadata,
    StratifiedGroupKFold,
    train_baseline
)

SOURCE_DIR = Path("outputs/metadata_phase3b")
OUTPUT_DIR = Path("outputs/metadata_phase3c")

REFERENCES = {
    "LogisticRegression": "FE7_cluster_extended",
    "XGBoost": "FE7_cluster_extended",
    "CatBoost": "FE5_patient"
}


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8"
    )
    temporary.replace(path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_phase3c():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_path = OUTPUT_DIR / "results.json"
    manifest_path = OUTPUT_DIR / "manifest.json"

    # --------------------------------------
    # 1. LOAD AND VERIFY PHASE 3B
    # --------------------------------------

    previous = load_json(SOURCE_DIR / "results.json")
    old_manifest = load_json(SOURCE_DIR / "manifest.json")

    for name, expected in old_manifest["source_hashes"].items():
        if file_hash(Path(name)) != expected:
            raise RuntimeError(f"Source file changed: {name}")

    for name, expected in old_manifest["data_hashes"].items():
        if file_hash(DATA_DIR / name) != expected:
            raise RuntimeError(f"Dataset changed: {name}")

    previous_index = {
        (
            r["outer_fold"],
            r["inner_fold"],
            r["model"],
            r["experiment"]
        ): r
        for r in previous
    }

    assert len(previous) == len(previous_index) == 360

    manifest = {
        "phase3b_results_hash": file_hash(
            SOURCE_DIR / "results.json"
        ),
        "phase3b_manifest_hash": file_hash(
            SOURCE_DIR / "manifest.json"
        ),
        "source_hash": file_hash(Path(__file__)),
        "references": REFERENCES
    }

    if manifest_path.exists():
        if load_json(manifest_path) != manifest:
            raise RuntimeError(
                "Configuration changed. Use a new output directory."
            )
    else:
        if results_path.exists():
            raise RuntimeError("Checkpoint manifest missing.")

        save_json(manifest_path, manifest)

    results = (
        load_json(results_path)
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

    assert len(completed) == len(results)

    total = N_OUTER_FOLDS * N_INNER_FOLDS * 24

    print("\nPHASE 3C: ABLATION STUDY")
    print(f"Already completed: {len(completed)}/{total}")

    # --------------------------------------
    # 2. RECREATE IDENTICAL FOLDS
    # --------------------------------------

    metadata = read_metadata(
        DATA_DIR / "train-metadata.csv",
        training=True
    )

    development, _ = split_metadata(
        metadata,
        seed=SEED
    )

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

            fold_completed = sum(
                key[0] == o and key[1] == i
                for key in completed
            )

            if fold_completed == 24:
                print("Fold already completed.")
                continue

            fit = outer_train.iloc[tr].copy()
            val = outer_train.iloc[va].copy()

            assert not (
                set(fit.patient_id) & set(val.patient_id)
            )

            fit, groups = extract_new_features(fit)
            val, val_groups = extract_new_features(val)

            assert groups == val_groups

            # --------------------------------------
            # 3. DEFINE FEATURE GROUPS
            # --------------------------------------

            patient = groups["patient"]

            lesion_count = [
                "fe_patient_lesion_count"
            ]

            z_scores = [
                c for c in patient
                if c.startswith("fe_patient_z_")
            ]

            absolute_z_scores = [
                c for c in patient
                if c.startswith("fe_patient_abs_z_")
            ]

            ranks = [
                c for c in patient
                if c.startswith("fe_patient_rank_")
            ]

            assert len(patient) == 31
            assert len(z_scores) == 10
            assert len(absolute_z_scores) == 10
            assert len(ranks) == 10

            removal_groups = {
                "A0_reference": [],
                "A1_without_geometry": groups["geometry"],
                "A2_without_color": groups["color"],
                "A3_without_interactions": groups["interactions"],
                "A4_without_patient": patient,
                "A5_without_lesion_count": lesion_count,
                "A6_without_z_scores": z_scores,
                "A7_without_absolute_z": absolute_z_scores,
                "A8_without_ranks": ranks
            }

            # --------------------------------------
            # 4. TRAIN ABLATION EXPERIMENTS
            # --------------------------------------

            for model, reference_name in REFERENCES.items():

                reference = previous_index[
                    (o, i, model, reference_name)
                ]

                reference_features = reference[
                    "selected_features"
                ]

                # Reuse identical feature sets from phase 3B
                cache = {
                    tuple(r["selected_features"]): r
                    for r in previous
                    if r["outer_fold"] == o
                    and r["inner_fold"] == i
                    and r["model"] == model
                }

                for name, removed in removal_groups.items():

                    if model == "CatBoost" and name in [
                        "A1_without_geometry",
                        "A2_without_color",
                        "A3_without_interactions"
                    ]:
                        continue

                    key = (o, i, model, name)

                    if key in completed:
                        print(f"Skipping {model} | {name}")
                        continue

                    assert set(removed).issubset(
                        reference_features
                    )

                    selected = [
                        c for c in reference_features
                        if c not in removed
                    ]

                    assert selected
                    assert set(selected).issubset(fit.columns)
                    assert set(selected).issubset(val.columns)

                    feature_key = tuple(selected)

                    if feature_key in cache:

                        result = cache[feature_key].copy()
                        reused = True

                        print(
                            f"Reusing {model} | {name}",
                            flush=True
                        )

                    else:

                        print(
                            f"Training {model} | {name} | "
                            f"{len(selected)} features",
                            flush=True
                        )

                        result = train_baseline(
                            model,
                            fit,
                            val,
                            selected
                        )

                        reused = False

                    result = dict(
                        result,
                        outer_fold=o,
                        inner_fold=i,
                        experiment=name,
                        selected_features=selected,
                        removed_features=removed,
                        reference_experiment=reference_name,
                        reference_pauc=reference["pauc"],
                        delta_pauc=(
                            result["pauc"] - reference["pauc"]
                        ),
                        reused=reused
                    )

                    results.append(result)
                    save_json(results_path, results)
                    completed.add(key)

                    print(
                        f"{model} | {name}: "
                        f"pAUC {result['pauc']:.6f} | "
                        f"Delta {result['delta_pauc']:+.6f}",
                        flush=True
                    )

                    print(
                        f"Progress: {len(completed)}/{total} "
                        f"({100 * len(completed) / total:.1f}%)",
                        flush=True
                    )

    # --------------------------------------
    # 5. SUMMARIZE RESULTS
    # --------------------------------------

    df = pd.DataFrame(results)

    assert len(df) == total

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
        mean_time=("time_seconds", "mean"),
        reused_folds=("reused", "sum")
    ).reset_index()

    summary = summary.sort_values(
        ["model", "mean_pauc"],
        ascending=[True, False]
    )

    print("\nALL ABLATION RESULTS")

    print(
        df.drop(columns=[
            "selected_features",
            "removed_features"
        ]).to_string(index=False)
    )

    print("\nABLATION SUMMARY")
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

    print("\nBEST ABLATION PER OUTER TRAINING SET")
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

    print("\nPHASE 3C COMPLETED")
    print(f"New model trainings: {(~df.reused).sum()}")
    print(f"Reused results: {df.reused.sum()}")
    print(f"Results saved in {OUTPUT_DIR}")


if __name__ == "__main__":
    run_phase3c()
