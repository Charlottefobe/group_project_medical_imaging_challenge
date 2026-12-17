
from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib

from catboost import CatBoostClassifier
from xgboost import XGBClassifier

from inference_features import extract_new_features


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_DIR = Path(__file__).resolve().parent

MODEL_NAMES = [
    "logistic_regression",
    "catboost",
    "xgboost"
]

EXPECTED_FEATURE_COUNTS = {
    "logistic_regression": 69,
    "catboost": 70,
    "xgboost": 65
}


# ==========================================
# 2. LOAD CONFIGURATION
# ==========================================

def load_configuration(model_name):

    path = (
        MODEL_DIR
        / model_name
        / "final_configuration.json"
    )

    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

def load_model(model_name):

    folder = MODEL_DIR / model_name

    if model_name == "logistic_regression":

        model = joblib.load(
            folder / "final_model.joblib"
        )

    elif model_name == "catboost":

        model = CatBoostClassifier()

        model.load_model(
            str(folder / "final_model.cbm")
        )

    elif model_name == "xgboost":

        model = XGBClassifier(
            enable_categorical=True,
            device="cpu"
        )

        model.load_model(
            str(folder / "final_model.json")
        )

        model.set_params(
            device="cpu",
            n_jobs=4
        )

    else:
        raise ValueError(model_name)

    return model


# ==========================================
# 4. PREPARE MODEL INPUT
# ==========================================

def prepare_model_input(
    df,
    configuration,
    model_name
):

    features = configuration["selected_features"]

    categorical_cols = configuration[
        "categorical_features"
    ]

    assert len(features) == (
        EXPECTED_FEATURE_COUNTS[model_name]
    )

    missing = [
        col for col in features
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing features: {missing}"
        )

    X = df[features].copy()

    for col in categorical_cols:

        X[col] = (
            X[col]
            .fillna("unknown")
            .astype(str)
        )

        if model_name == "xgboost":

            X[col] = pd.Categorical(
                X[col],
                categories=configuration[
                    "category_levels"
                ][col]
            )

    return X


# ==========================================
# 5. METADATA INFERENCE
# ==========================================

def predict_metadata(df):

    assert df["isic_id"].is_unique
    assert df["patient_id"].notna().all()

    df_fe, feature_groups = extract_new_features(df)

    assert sum(
        len(group)
        for group in feature_groups.values()
    ) == 45

    predictions = df[["isic_id"]].copy()

    for model_name in MODEL_NAMES:

        print(f"\nLoading {model_name}...")

        configuration = load_configuration(
            model_name
        )

        model = load_model(model_name)

        X = prepare_model_input(
            df_fe,
            configuration,
            model_name
        )

        print("Input shape:", X.shape)

        assert list(model.classes_) == [0, 1]

        if model_name == "catboost":
            probabilities = model.predict_proba(
                X,
                task_type="CPU"
            )[:, 1]
        else:
            probabilities = model.predict_proba(X)[:, 1]

        assert len(probabilities) == len(df)
        assert np.isfinite(probabilities).all()
        assert ((probabilities >= 0) &
                (probabilities <= 1)).all()

        predictions[model_name] = probabilities

        print("Prediction successful!")
        print("Min:", probabilities.min())
        print("Max:", probabilities.max())
        print("Mean:", probabilities.mean())

    # Probability averaging
    predictions["metadata_probability"] = (
        predictions[MODEL_NAMES].mean(axis=1)
    )

    return predictions


# ==========================================
# 6. LOCAL TEST
# ==========================================

if __name__ == "__main__":

    DATA_DIR = Path(
        r"C:\Data\isic-2024-challenge"
    )

    test_df = pd.read_csv(
        DATA_DIR / "test-metadata.csv"
    )

    predictions = predict_metadata(test_df)

    print("\nFINAL PREDICTIONS")
    print(predictions.to_string(index=False))

    print("\nINFERENCE COMPLETED SUCCESSFULLY!")

