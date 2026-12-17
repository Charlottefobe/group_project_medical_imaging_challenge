import numpy as np
import pandas as pd

EPS = 1e-8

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
