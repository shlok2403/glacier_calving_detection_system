"""Shared feature definitions and cryospheric feature engineering."""

import numpy as np
import pandas as pd

BASE_FEATURE_COLS = [
    "temperature_c",
    "humidity_pct",
    "glacier_thickness_m",
    "ice_velocity_m_day",
    "snowfall_mm",
    "rainfall_mm",
    "wind_speed_kmh",
    "ocean_temp_c",
    "air_pressure_hpa",
    "days_since_last_event",
]

ENGINEERED_FEATURE_COLS = [
    "melt_index",
    "thermal_ocean_stress",
    "hydro_fracture_risk",
    "velocity_thickness_ratio",
    "storm_instability",
    "overhang_strain",
]

ALL_FEATURE_COLS = BASE_FEATURE_COLS + ENGINEERED_FEATURE_COLS

CLASS_NAMES = ["LOW", "MEDIUM", "HIGH"]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute physically motivated cryospheric interaction features."""
    out = df[BASE_FEATURE_COLS].copy()

    positive_temp = np.maximum(0.0, out["temperature_c"])
    warmth_above_minus2 = np.maximum(0.0, out["temperature_c"] + 2.0)

    # Surface melt intensified by liquid rain
    out["melt_index"] = positive_temp * (1.0 + out["rainfall_mm"] / 20.0)

    # Submarine thermal undercutting coupled with glacier flow speed
    out["thermal_ocean_stress"] = np.maximum(0.0, out["ocean_temp_c"] + 2.0) * out["ice_velocity_m_day"]

    # Crevasse hydro-fracturing from liquid precipitation & warm surface air
    out["hydro_fracture_risk"] = out["rainfall_mm"] * warmth_above_minus2

    # Thin fast-moving ice shelves experience higher extensional strain
    out["velocity_thickness_ratio"] = out["ice_velocity_m_day"] / (out["glacier_thickness_m"] / 100.0)

    # Low atmospheric pressure + high wind destabilizes the calving front
    pressure_drop = np.maximum(0.0, 1013.0 - out["air_pressure_hpa"])
    out["storm_instability"] = (pressure_drop / 20.0) * (out["wind_speed_kmh"] / 50.0)

    # Cumulative frontal overhang strain since last calving event
    out["overhang_strain"] = np.log1p(out["days_since_last_event"]) * np.sqrt(out["ice_velocity_m_day"])

    return out[ALL_FEATURE_COLS]
