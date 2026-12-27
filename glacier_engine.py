"""Core AI Inference, Explainability (XAI), Forecasting, and Batch Engine."""

import json
import os
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from glacier_features import (
    BASE_FEATURE_COLS,
    CLASS_NAMES,
    add_engineered_features,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "glacier_model.joblib")
META_PATH = os.path.join(BASE_DIR, "model_meta.json")

FEATURE_BOUNDS = {
    "temperature_c": (-40.0, 15.0),
    "humidity_pct": (40.0, 100.0),
    "glacier_thickness_m": (50.0, 600.0),
    "ice_velocity_m_day": (0.1, 15.0),
    "snowfall_mm": (0.0, 80.0),
    "rainfall_mm": (0.0, 60.0),
    "wind_speed_kmh": (0.0, 120.0),
    "ocean_temp_c": (-2.0, 15.0),
    "air_pressure_hpa": (970.0, 1040.0),
    "days_since_last_event": (1.0, 365.0),
}

FEATURE_LABELS = {
    "temperature_c": "Air Temperature (°C)",
    "humidity_pct": "Relative Humidity (%)",
    "glacier_thickness_m": "Ice Thickness (m)",
    "ice_velocity_m_day": "Ice Velocity (m/day)",
    "snowfall_mm": "Snowfall (mm)",
    "rainfall_mm": "Liquid Rainfall (mm)",
    "wind_speed_kmh": "Wind Speed (km/h)",
    "ocean_temp_c": "Ocean Temp (°C)",
    "air_pressure_hpa": "Air Pressure (hPa)",
    "days_since_last_event": "Dormancy Days",
}

SAFE_BASELINE = {
    "temperature_c": -12.0,
    "humidity_pct": 60.0,
    "glacier_thickness_m": 380.0,
    "ice_velocity_m_day": 0.9,
    "snowfall_mm": 12.0,
    "rainfall_mm": 0.0,
    "wind_speed_kmh": 15.0,
    "ocean_temp_c": -0.4,
    "air_pressure_hpa": 1018.0,
    "days_since_last_event": 25.0,
}

_MODEL = None
_META = None


def load_model_bundle():
    global _MODEL, _META
    if _MODEL is None:
        _MODEL = joblib.load(MODEL_PATH)
    if _META is None:
        with open(META_PATH, "r", encoding="utf-8") as f:
            _META = json.load(f)
    return _MODEL, _META


def sanitize_features(raw: Dict[str, Any]) -> Dict[str, float]:
    clean: Dict[str, float] = {}
    for col in BASE_FEATURE_COLS:
        lo, hi = FEATURE_BOUNDS[col]
        val = float(raw.get(col, SAFE_BASELINE[col]))
        clean[col] = float(np.clip(val, lo, hi))
    return clean


def _score_from_probs(probs: np.ndarray) -> float:
    return float((probs[1] * 0.48 + probs[2] * 1.00) * 100.0)


def _predict_raw(features: Dict[str, float]) -> tuple[np.ndarray, pd.DataFrame]:
    model, _ = load_model_bundle()
    df_base = pd.DataFrame([features])
    df_eng = add_engineered_features(df_base)
    probs = model.predict_proba(df_eng)[0]
    return probs, df_eng


def compute_xai_drivers(features: Dict[str, float], current_score: float) -> List[Dict[str, Any]]:
    """Model-backed sensitivity attribution: risk delta when resetting each feature to safe baseline."""
    model, _ = load_model_bundle()
    perturbed_rows = []
    for col in BASE_FEATURE_COLS:
        alt = dict(features)
        alt[col] = SAFE_BASELINE[col]
        perturbed_rows.append(alt)

    df_alt = add_engineered_features(pd.DataFrame(perturbed_rows))
    alt_probs = model.predict_proba(df_alt)

    drivers = []
    for idx, col in enumerate(BASE_FEATURE_COLS):
        alt_score = _score_from_probs(alt_probs[idx])
        impact = round(current_score - alt_score, 1)
        drivers.append(
            {
                "feature": col,
                "label": FEATURE_LABELS[col],
                "value": round(features[col], 2),
                "impact_pct": impact,
                "direction": "risk_up" if impact > 0.4 else ("risk_down" if impact < -0.4 else "neutral"),
            }
        )

    drivers.sort(key=lambda d: abs(d["impact_pct"]), reverse=True)
    return drivers


def build_mitigations(
    features: Dict[str, float],
    risk_level: str,
    probability: float,
    drivers: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    actions: List[Dict[str, str]] = []

    if risk_level == "HIGH" or probability >= 65.0:
        actions.append(
            {
                "priority": "CRITICAL",
                "title": "Issue Maritime Exclusion & Tsunami Alert",
                "detail": "Broadcast Level-3 iceberg calving & displacement wave warning within 15 km fjord radius.",
            }
        )
    elif risk_level == "MEDIUM":
        actions.append(
            {
                "priority": "ELEVATED",
                "title": "Increase Terminus Radar Sweep Rate",
                "detail": "Switch interferometric radar & acoustic buoys to 5-minute high-frequency telemetry.",
            }
        )
    else:
        actions.append(
            {
                "priority": "NOMINAL",
                "title": "Maintain Standard Autonomous Patrol",
                "detail": "Cryospheric front remains stable; keep routine 30-minute telemetry sampling.",
            }
        )

    if features["ocean_temp_c"] >= 3.0:
        actions.append(
            {
                "priority": "HIGH" if features["ocean_temp_c"] >= 6.0 else "MEDIUM",
                "title": "Submarine Undercutting Detected",
                "detail": f"Warm water intrusion ({features['ocean_temp_c']:.1f}°C) accelerating basal notch erosion at waterline.",
            }
        )

    if features["rainfall_mm"] >= 10.0 and features["temperature_c"] > -1.0:
        actions.append(
            {
                "priority": "HIGH",
                "title": "Crevasse Hydro-Fracture Hazard",
                "detail": "Liquid rainfall + above-freezing air infiltrating surface crevasses, increasing basal water pressure.",
            }
        )

    if features["ice_velocity_m_day"] >= 5.0:
        actions.append(
            {
                "priority": "HIGH",
                "title": "Glacial Surge / Extensional Strain",
                "detail": f"Terminus flow speed at {features['ice_velocity_m_day']:.1f} m/day; expect rapid overhang detachment.",
            }
        )

    if len(actions) < 3 and drivers:
        top = drivers[0]
        actions.append(
            {
                "priority": "INFO",
                "title": f"Primary AI Driver: {top['label']}",
                "detail": f"Contributing {top['impact_pct']:+.1f}% shift to current calving risk index.",
            }
        )

    return actions[:4]


def predict_calving_risk(raw_features: Dict[str, Any]) -> Dict[str, Any]:
    features = sanitize_features(raw_features)
    probs, df_eng = _predict_raw(features)
    pred_idx = int(np.argmax(probs))
    risk_level = CLASS_NAMES[pred_idx]
    calving_prob = round(_score_from_probs(probs), 1)

    # Physical calving volume & displacement wave heuristics
    thickness = features["glacier_thickness_m"]
    velocity = features["ice_velocity_m_day"]
    est_volume_m3 = int(round((thickness * 18.0) * (0.6 + velocity / 4.0) * (0.4 + calving_prob / 100.0) * 12.0))
    tsunami_risk = "ELEVATED" if (est_volume_m3 > 120000 and calving_prob >= 60) else (
        "MODERATE" if (est_volume_m3 > 65000 and calving_prob >= 38) else "LOW"
    )

    drivers = compute_xai_drivers(features, calving_prob)
    mitigations = build_mitigations(features, risk_level, calving_prob, drivers)

    eng_row = df_eng.iloc[0]
    engineered_metrics = {
        "melt_index": round(float(eng_row["melt_index"]), 2),
        "thermal_ocean_stress": round(float(eng_row["thermal_ocean_stress"]), 2),
        "hydro_fracture_risk": round(float(eng_row["hydro_fracture_risk"]), 2),
        "velocity_thickness_ratio": round(float(eng_row["velocity_thickness_ratio"]), 3),
        "storm_instability": round(float(eng_row["storm_instability"]), 3),
        "overhang_strain": round(float(eng_row["overhang_strain"]), 2),
    }

    return {
        "risk_level": risk_level,
        "calving_probability": calving_prob,
        "class_probabilities": {
            "LOW": round(float(probs[0]) * 100.0, 1),
            "MEDIUM": round(float(probs[1]) * 100.0, 1),
            "HIGH": round(float(probs[2]) * 100.0, 1),
        },
        "features": features,
        "engineered_metrics": engineered_metrics,
        "estimated_volume_m3": est_volume_m3,
        "tsunami_hazard": tsunami_risk,
        "xai_drivers": drivers,
        "mitigation_actions": mitigations,
    }


def simulate_7day_forecast(raw_features: Dict[str, Any], scenario: str = "current_trend") -> Dict[str, Any]:
    """Simulate a 7-day calving risk trajectory under different climate scenarios."""
    base = sanitize_features(raw_features)
    model, _ = load_model_bundle()

    deltas = {
        "current_trend": {"temp": 0.35, "ocean": 0.12, "vel": 0.18, "rain": 0.8, "press": -0.8, "wind": 1.5},
        "heatwave_surge": {"temp": 1.45, "ocean": 0.45, "vel": 0.65, "rain": 2.8, "press": -1.5, "wind": 2.5},
        "arctic_storm": {"temp": 0.50, "ocean": 0.25, "vel": 0.55, "rain": 4.8, "press": -4.8, "wind": 9.0},
        "cooling_stabilization": {"temp": -1.25, "ocean": -0.35, "vel": -0.30, "rain": -1.5, "press": 2.0, "wind": -2.5},
    }
    step = deltas.get(scenario, deltas["current_trend"])

    rows = []
    for day in range(8):
        f = dict(base)
        f["temperature_c"] += step["temp"] * day
        f["ocean_temp_c"] += step["ocean"] * day
        f["ice_velocity_m_day"] += step["vel"] * day
        f["rainfall_mm"] += step["rain"] * day
        f["air_pressure_hpa"] += step["press"] * day
        f["wind_speed_kmh"] += step["wind"] * day
        f["days_since_last_event"] += day
        rows.append(sanitize_features(f))

    df_eng = add_engineered_features(pd.DataFrame(rows))
    probs_all = model.predict_proba(df_eng)

    forecast = []
    time_to_critical = None
    for day, probs in enumerate(probs_all):
        score = round(_score_from_probs(probs), 1)
        level = CLASS_NAMES[int(np.argmax(probs))]
        if time_to_critical is None and (level == "HIGH" or score >= 65.0):
            time_to_critical = day
        forecast.append(
            {
                "day": day,
                "label": "Today" if day == 0 else f"Day +{day}",
                "probability": score,
                "risk_level": level,
                "temperature_c": round(rows[day]["temperature_c"], 1),
                "ice_velocity_m_day": round(rows[day]["ice_velocity_m_day"], 2),
                "ocean_temp_c": round(rows[day]["ocean_temp_c"], 1),
            }
        )

    return {
        "scenario": scenario,
        "time_to_critical_days": time_to_critical,
        "forecast": forecast,
    }


def predict_batch_dataframe(df_input: pd.DataFrame) -> Dict[str, Any]:
    """Run batch inference across an uploaded CSV DataFrame."""
    missing = [c for c in BASE_FEATURE_COLS if c not in df_input.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    clean_df = df_input[BASE_FEATURE_COLS].copy()
    for col in BASE_FEATURE_COLS:
        lo, hi = FEATURE_BOUNDS[col]
        clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce").fillna(SAFE_BASELINE[col]).clip(lo, hi)

    model, _ = load_model_bundle()
    X_eng = add_engineered_features(clean_df)
    probs = model.predict_proba(X_eng)
    preds = np.argmax(probs, axis=1)

    scores = [round(_score_from_probs(p), 1) for p in probs]
    labels = [CLASS_NAMES[int(i)] for i in preds]

    result_df = clean_df.copy()
    result_df["predicted_risk"] = labels
    result_df["calving_probability_pct"] = scores
    result_df["prob_low_pct"] = np.round(probs[:, 0] * 100.0, 1)
    result_df["prob_medium_pct"] = np.round(probs[:, 1] * 100.0, 1)
    result_df["prob_high_pct"] = np.round(probs[:, 2] * 100.0, 1)

    counts = {lvl: int((result_df["predicted_risk"] == lvl).sum()) for lvl in CLASS_NAMES}
    return {
        "total_rows": int(len(result_df)),
        "counts": counts,
        "avg_probability": round(float(np.mean(scores)), 1) if scores else 0.0,
        "max_probability": round(float(np.max(scores)), 1) if scores else 0.0,
        "records": result_df.head(200).to_dict(orient="records"),
        "csv_text": result_df.to_csv(index=False),
    }
