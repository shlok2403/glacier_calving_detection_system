"""Generate a physically grounded synthetic glacier calving dataset."""

import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_CSV = os.path.join(BASE_DIR, "glacier_data.csv")


def generate_glacier_dataset(n_samples: int = 8000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Mix across polar, temperate tidewater, and surge-regime conditions
    regime = rng.choice(["polar", "temperate", "surge"], size=n_samples, p=[0.35, 0.45, 0.20])

    temperature_c = np.where(
        regime == "polar",
        rng.normal(-14.0, 6.5, n_samples),
        np.where(regime == "temperate", rng.normal(1.5, 5.5, n_samples), rng.normal(-2.0, 6.0, n_samples)),
    )
    humidity_pct = rng.uniform(42.0, 99.0, n_samples)
    glacier_thickness_m = np.where(
        regime == "polar",
        rng.uniform(220.0, 600.0, n_samples),
        rng.uniform(60.0, 480.0, n_samples),
    )
    ice_velocity_m_day = np.where(
        regime == "surge",
        rng.gamma(3.2, 2.2, n_samples),
        rng.exponential(1.8, n_samples) + 0.2,
    )
    snowfall_mm = np.where(temperature_c < 1.0, rng.exponential(8.0, n_samples), rng.exponential(1.5, n_samples))
    rainfall_mm = np.where(temperature_c > -2.0, rng.exponential(6.5, n_samples), rng.exponential(0.5, n_samples))
    wind_speed_kmh = rng.weibull(2.0, n_samples) * 28.0
    ocean_temp_c = np.where(
        regime == "polar",
        rng.normal(-0.3, 1.8, n_samples),
        rng.normal(3.8, 3.0, n_samples),
    )
    air_pressure_hpa = rng.normal(1008.0, 12.0, n_samples)
    days_since_last = rng.integers(1, 366, n_samples).astype(float)

    # Clip to physical sensor operating bounds
    temperature_c = np.clip(temperature_c, -40.0, 15.0)
    humidity_pct = np.clip(humidity_pct, 40.0, 100.0)
    glacier_thickness_m = np.clip(glacier_thickness_m, 50.0, 600.0)
    ice_velocity_m_day = np.clip(ice_velocity_m_day, 0.1, 15.0)
    snowfall_mm = np.clip(snowfall_mm, 0.0, 80.0)
    rainfall_mm = np.clip(rainfall_mm, 0.0, 60.0)
    wind_speed_kmh = np.clip(wind_speed_kmh, 0.0, 120.0)
    ocean_temp_c = np.clip(ocean_temp_c, -2.0, 15.0)
    air_pressure_hpa = np.clip(air_pressure_hpa, 970.0, 1040.0)

    # Normalized physical stress drivers
    temp_factor = np.clip((temperature_c + 12.0) / 27.0, 0.0, 1.0)
    velocity_factor = np.clip(ice_velocity_m_day / 12.0, 0.0, 1.0)
    thickness_vulnerability = np.clip(1.0 - (glacier_thickness_m - 50.0) / 550.0, 0.0, 1.0)
    ocean_factor = np.clip((ocean_temp_c + 2.0) / 14.0, 0.0, 1.0)
    rain_factor = np.clip(rainfall_mm / 45.0, 0.0, 1.0)
    snow_stabilization = np.clip(snowfall_mm / 60.0, 0.0, 1.0)
    dormancy_factor = np.clip(days_since_last / 365.0, 0.0, 1.0)
    pressure_drop_factor = np.clip((1015.0 - air_pressure_hpa) / 45.0, 0.0, 1.0)
    wind_factor = np.clip(wind_speed_kmh / 110.0, 0.0, 1.0)

    # Nonlinear physical couplings
    hydro_fracture = rain_factor * np.clip((temperature_c + 2.0) / 15.0, 0.0, 1.0)
    submarine_undercut = ocean_factor * (0.5 + 0.5 * velocity_factor)
    storm_trigger = pressure_drop_factor * wind_factor

    stress_score = (
        0.22 * temp_factor
        + 0.21 * velocity_factor
        + 0.13 * thickness_vulnerability
        + 0.15 * submarine_undercut
        + 0.11 * hydro_fracture
        + 0.07 * dormancy_factor
        + 0.06 * storm_trigger
        + 0.03 * np.clip((humidity_pct - 40.0) / 60.0, 0.0, 1.0)
        - 0.05 * snow_stabilization
    )

    # Realistic sensor & natural variability noise
    noise = rng.normal(0.0, 0.025, n_samples)
    stress_score = np.clip(stress_score + noise, 0.0, 1.0)

    # Calibrated thresholds for well-balanced LOW / MEDIUM / HIGH regimes
    q1, q2 = np.quantile(stress_score, [0.34, 0.69])
    risk_level = np.where(stress_score < q1, 0, np.where(stress_score < q2, 1, 2))

    df = pd.DataFrame(
        {
            "temperature_c": np.round(temperature_c, 2),
            "humidity_pct": np.round(humidity_pct, 1),
            "glacier_thickness_m": np.round(glacier_thickness_m, 1),
            "ice_velocity_m_day": np.round(ice_velocity_m_day, 3),
            "snowfall_mm": np.round(snowfall_mm, 2),
            "rainfall_mm": np.round(rainfall_mm, 2),
            "wind_speed_kmh": np.round(wind_speed_kmh, 1),
            "ocean_temp_c": np.round(ocean_temp_c, 2),
            "air_pressure_hpa": np.round(air_pressure_hpa, 1),
            "days_since_last_event": days_since_last.astype(int),
            "risk_level": risk_level,
        }
    )

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Dataset saved to {OUTPUT_CSV}! Total samples: {len(df)}")
    print("Class distribution:\n", df["risk_level"].value_counts().sort_index())
    return df


if __name__ == "__main__":
    generate_glacier_dataset()
