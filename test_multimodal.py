import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_curve, auc

# ==========================================
# 1. BESTANDEN INLADEN
# ==========================================

RESULTS = Path("results")

files = {
    "ResNet50": RESULTS / "resnet50_baseline/best_predictions.csv",
    "EfficientNet": RESULTS / "efficientnet_b0_results/best_predictions.csv",
    "LR": RESULTS / "metadata/lr_predictions.csv",
    "CatBoost": RESULTS / "metadata/catboost_predictions.csv",
    "XGBoost": RESULTS / "metadata/xgboost_predictions.csv",
}

data = {}

for name, path in files.items():
    df = pd.read_csv(path)

    required = {"isic_id", "patient_id", "target", "probability"}
    if not required.issubset(df.columns):
        raise ValueError(f"{name}: ontbrekende kolommen")

    if df["isic_id"].isna().any() or df["isic_id"].duplicated().any():
        raise ValueError(f"{name}: ongeldige of dubbele isic_id")

    df = df.set_index("isic_id").sort_index()

    df["target"] = pd.to_numeric(df["target"])
    df["probability"] = pd.to_numeric(df["probability"])

    if df[["target", "probability"]].isna().any().any():
        raise ValueError(f"{name}: ontbrekende waarden")

    if not df["target"].isin([0, 1]).all():
        raise ValueError(f"{name}: ongeldige targets")

    if not df["probability"].between(0, 1).all():
        raise ValueError(f"{name}: ongeldige probabilities")

    data[name] = df
    print(f"{name}: {len(df)} voorspellingen geladen")

# ==========================================
# 2. CONTROLEER VALIDATIESETS
# ==========================================

reference = data["ResNet50"]

for name, df in data.items():

    if not reference.index.equals(df.index):
        raise ValueError(
            f"{name} gebruikt niet exact dezelfde isic_id's!"
        )

    if not np.array_equal(
        reference["target"].to_numpy(),
        df["target"].to_numpy()
    ):
        raise ValueError(
            f"{name} heeft verschillende targets!"
        )

    if not reference["patient_id"].equals(df["patient_id"]):
        raise ValueError(
            f"{name} heeft verschillende patient_id's!"
        )

print("\nAlle validatiesets komen overeen!")

y_true = reference["target"].to_numpy().astype(int)

# ==========================================
# 3. PAUC BEREKENEN
# ==========================================

def calculate_pauc(y_true, scores):

    # ISIC 2024 pAUC met minimum TPR = 0.80

    v_gt = abs(np.asarray(y_true) - 1)
    v_pred = -1.0 * np.asarray(scores)

    max_fpr = 0.20

    fpr, tpr, _ = roc_curve(v_gt, v_pred)

    stop = np.searchsorted(fpr, max_fpr, side="right")

    x = np.append(fpr[:stop], max_fpr)
    y = np.append(
        tpr[:stop],
        np.interp(max_fpr, fpr, tpr)
    )

    return auc(x, y)

# ==========================================
# 4. VOORSPELLINGEN OPHALEN
# ==========================================

pred = {
    name: df["probability"].to_numpy()
    for name, df in data.items()
}

metadata = (
    pred["LR"]
    + pred["CatBoost"]
    + pred["XGBoost"]
) / 3

# ==========================================
# 5. EXPERIMENTEN
# ==========================================

experiments = {

    "ResNet50":
        pred["ResNet50"],

    "EfficientNet":
        pred["EfficientNet"],

    "Metadata":
        metadata,

    "ResNet50 + metadata":
        0.9 * pred["ResNet50"]
        + 0.1 * metadata,

    "ResNet50 + EfficientNet":
        0.5 * pred["ResNet50"]
        + 0.5 * pred["EfficientNet"],

    "ResNet50 + EfficientNet + metadata":
        0.45 * pred["ResNet50"]
        + 0.45 * pred["EfficientNet"]
        + 0.10 * metadata,

    "EfficientNet + metadata (Anna)":
        0.9 * pred["EfficientNet"]
        + 0.1 * metadata,
}

# ==========================================
# 6. RESULTATEN
# ==========================================

results = []

for name, scores in experiments.items():

    score = calculate_pauc(y_true, scores)

    results.append({
        "Experiment": name,
        "pAUC": score
    })

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    "pAUC",
    ascending=False
)

print("\n========== RESULTATEN ==========")
print(results_df.to_string(index=False))

# ==========================================
# 7. OPSLAAN
# ==========================================

output = RESULTS / "multimodal_experiments.csv"

results_df.to_csv(output, index=False)

print(f"\nResultaten opgeslagen in: {output}")


# ==========================================
# 8. RANK AVERAGING EXPERIMENTEN
# ==========================================

from scipy.stats import rankdata

# Zet voorspellingen om naar relatieve rangen
def rank_normalize(scores):
    return rankdata(scores, method="average") / len(scores)

# Bereken de rangorde voor elk model
ranks = {
    name: rank_normalize(scores)
    for name, scores in pred.items()
}

# Combineer de drie metadatamodellen
metadata_rank = (
    ranks["LR"]
    + ranks["CatBoost"]
    + ranks["XGBoost"]
) / 3

# Nieuwe experimenten met rank averaging
rank_experiments = {

    "ResNet50 + metadata (rank)":
        0.9 * ranks["ResNet50"]
        + 0.1 * metadata_rank,

    "ResNet50 + EfficientNet (rank)":
        0.5 * ranks["ResNet50"]
        + 0.5 * ranks["EfficientNet"],

    "ResNet50 + EfficientNet + metadata (rank)":
        0.45 * ranks["ResNet50"]
        + 0.45 * ranks["EfficientNet"]
        + 0.10 * metadata_rank,

    "EfficientNet + metadata (rank)":
        0.9 * ranks["EfficientNet"]
        + 0.1 * metadata_rank,
}

# Bereken pAUC voor alle rank-experimenten
rank_results = []

for name, scores in rank_experiments.items():

    score = calculate_pauc(y_true, scores)

    rank_results.append({
        "Experiment": name,
        "pAUC": score
    })

# Voeg nieuwe resultaten samen met de vorige
rank_df = pd.DataFrame(rank_results)

all_results = pd.concat(
    [results_df, rank_df],
    ignore_index=True
)

all_results = all_results.sort_values(
    "pAUC",
    ascending=False
)

print("\n========== ALLE RESULTATEN ==========")
print(all_results.to_string(index=False))

# Sla alles samen op
all_results.to_csv(
    RESULTS / "multimodal_experiments.csv",
    index=False
)

print("\nAlle resultaten opgeslagen!")
