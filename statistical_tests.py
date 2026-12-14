"""ISIC 2024 validation analysis. Run: python statistical_tests.py
Edit MODELS, ENSEMBLES and REFERENCE_MODEL below for your team's files.
Requires: numpy, pandas, scipy, scikit-learn.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc
from scipy.stats import rankdata

# ---- EDIT ONLY THIS SECTION ----
MODELS = {
    "ResNet50": "results/resnet50_baseline/best_predictions.csv",
    "EfficientNet": "results/efficientnet_b0_results/best_predictions.csv",
    "LR": "results/metadata/lr_predictions.csv",
    "CatBoost": "results/metadata/catboost_predictions.csv",
    "XGBoost": "results/metadata/xgboost_predictions.csv",
}
# Ensemble weights are applied to raw probabilities, not ranks.
# Add or replace entries to match the FINAL ensemble definitions.
ENSEMBLES = {
    "Metadata (probability)": {
        "method": "probability",
        "weights": {
            "LR": 1/3,
            "CatBoost": 1/3,
            "XGBoost": 1/3
        }
    },

    "EfficientNet + metadata (probability)": {
        "method": "probability",
        "weights": {
            "EfficientNet": 0.9,
            "LR": 0.1/3,
            "CatBoost": 0.1/3,
            "XGBoost": 0.1/3
        }
    },

    "EfficientNet + metadata (rank)": {
        "method": "rank",
        "weights": {
            "EfficientNet": 0.9,
            "LR": 0.1/3,
            "CatBoost": 0.1/3,
            "XGBoost": 0.1/3
        }
    }
}
REFERENCE_MODEL = "EfficientNet + metadata (probability)"  # compare all other models against this
N_BOOTSTRAPS = 2000
SEED = 42
OUTPUT_DIR = Path("results/statistical_tests")
# Optional weight sensitivity for a two-component blend: change to None to disable.
# Component names can refer to either MODELS or ENSEMBLES; no circular definitions.
WEIGHT_SWEEP = None
# ---- END EDIT SECTION ----


def pauc(y, scores):
    """ISIC 2024 unnormalized pAUC, sensitivity >= 80% (max reversed FPR = 0.2)."""
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(np.unique(y)) != 2:
        return np.nan
    fpr, tpr, _ = roc_curve(1 - y, -scores)
    max_fpr = 0.2
    stop = np.searchsorted(fpr, max_fpr, side="right")
    x = np.append(fpr[:stop], max_fpr)
    z = np.append(tpr[:stop], np.interp(max_fpr, fpr, tpr))
    return float(auc(x, z))


def load_predictions():
    frames = {}
    for name, filename in MODELS.items():
        path = Path(filename)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name}: {path}. Edit MODELS paths at top of script.")
        df = pd.read_csv(path)
        required = {"isic_id", "patient_id", "target", "probability"}
        if not required.issubset(df.columns):
            raise ValueError(f"{name}: missing columns {sorted(required - set(df.columns))}")
        if df[list(required)].isna().any().any() or df.isic_id.duplicated().any():
            raise ValueError(f"{name}: missing values or duplicate isic_id")
        df = df.set_index("isic_id").sort_index()
        df["target"] = pd.to_numeric(df.target, errors="raise")
        df["probability"] = pd.to_numeric(df.probability, errors="raise")
        if not df.target.isin([0, 1]).all() or not np.isfinite(df.probability).all() or not df.probability.between(0, 1).all():
            raise ValueError(f"{name}: invalid labels/probabilities")
        frames[name] = df
    if not frames:
        raise ValueError("Add at least one model to MODELS")
    ref = next(iter(frames.values()))
    for name, df in frames.items():
        if not ref.index.equals(df.index) or not ref.target.equals(df.target) or not ref.patient_id.equals(df.patient_id):
            raise ValueError(f"{name}: IDs, labels, or patient IDs do not match the reference set")
    return ref.target.to_numpy(dtype=int), ref.patient_id.to_numpy(), {n: f.probability.to_numpy(dtype=float) for n, f in frames.items()}


def make_ensembles(pred):
    combined = dict(pred)

    for name, config in ENSEMBLES.items():
        weights = config["weights"]
        method = config["method"]

        if name in combined:
            raise ValueError(f"Duplicate name: {name}")

        if not np.isclose(sum(weights.values()), 1.0):
            raise ValueError(f"{name}: weights must sum to 1")

        missing = set(weights) - set(combined)
        if missing:
            raise ValueError(f"{name}: missing components {missing}")

        if method == "probability":
            combined[name] = sum(
                w * combined[model]
                for model, w in weights.items()
            )

        elif method == "rank":
            combined[name] = sum(
                w * (
                    rankdata(combined[model], method="average")
                    / len(combined[model])
                )
                for model, w in weights.items()
            )

        else:
            raise ValueError(f"Unknown method: {method}")

    return combined

def main():
    y, patients, raw = load_predictions()
    scores = make_ensembles(raw)
    if REFERENCE_MODEL not in scores:
        raise ValueError(f"Unknown REFERENCE_MODEL: {REFERENCE_MODEL}")
    if N_BOOTSTRAPS < 100:
        raise ValueError("Use at least 100 bootstrap samples")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    names = list(scores)
    point = {n: pauc(y, scores[n]) for n in names}
    unique_patients, inverse = np.unique(patients, return_inverse=True)
    groups = [np.flatnonzero(inverse == i) for i in range(len(unique_patients))]
    rng = np.random.default_rng(SEED)
    boot = {n: [] for n in names}
    differences = {n: [] for n in names if n != REFERENCE_MODEL}
    skipped = 0
    for _ in range(N_BOOTSTRAPS):
        drawn = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[i] for i in drawn])
        if np.unique(y[idx]).size < 2:
            skipped += 1
            continue
        vals = {n: pauc(y[idx], scores[n][idx]) for n in names}
        for n in names:
            boot[n].append(vals[n])
        for n in differences:
            differences[n].append(vals[REFERENCE_MODEL] - vals[n])
    if len(boot[names[0]]) < 100:
        raise ValueError("Too few valid bootstrap samples; check positive cases and patient IDs")
    rows = []
    for n in names:
        lo, hi = np.percentile(boot[n], [2.5, 97.5])
        rows.append({"model": n, "pauc": point[n], "ci95_low": lo, "ci95_high": hi})
    ci = pd.DataFrame(rows).sort_values("pauc", ascending=False)
    ci.to_csv(OUTPUT_DIR / "pauc_confidence_intervals.csv", index=False)
    rows = []
    for n, ds in differences.items():
        lo, hi = np.percentile(ds, [2.5, 97.5])
        rows.append({"reference": REFERENCE_MODEL, "comparator": n,
                     "delta_pauc": point[REFERENCE_MODEL] - point[n],
                     "delta_ci95_low": lo, "delta_ci95_high": hi,
                     "ci_excludes_zero": bool(lo > 0 or hi < 0)})
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "paired_bootstrap_differences.csv", index=False)
    if WEIGHT_SWEEP is not None:
        a, b = WEIGHT_SWEEP
        if a not in scores or b not in scores:
            raise ValueError(f"Unknown WEIGHT_SWEEP components: {WEIGHT_SWEEP}")
        sweep = pd.DataFrame([{"weight_" + a: float(w), "weight_" + b: float(1-w),
                               "pauc": pauc(y, w*scores[a] + (1-w)*scores[b])}
                              for w in np.linspace(0, 1, 21)])
        sweep.to_csv(OUTPUT_DIR / "weight_sensitivity.csv", index=False)
    print(f"Validated {len(y)} lesions from {len(unique_patients)} patients")
    print(f"Bootstrap: {N_BOOTSTRAPS-skipped} valid, {skipped} skipped")
    print(ci.to_string(index=False))
    print(f"\nResults saved in: {OUTPUT_DIR}")
    print("Note: weight sweep is descriptive, not independent proof of optimal weights.")
    print("If models/weights were selected on this validation set, CIs and comparisons are exploratory.")


if __name__ == "__main__":
    main()
