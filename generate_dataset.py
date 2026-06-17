import numpy as np
import pandas as pd

np.random.seed(42)

def generate_glacier_dataset(n_samples=2000):
    temperature_c       = np.random.normal(-5, 8, n_samples)
    humidity_pct        = np.random.uniform(40, 100, n_samples)
    glacier_thickness_m = np.random.uniform(50, 600, n_samples)
    ice_velocity_m_day  = np.random.exponential(1.5, n_samples)
    snowfall_mm         = np.random.exponential(5, n_samples)
    rainfall_mm         = np.random.exponential(3, n_samples)
    wind_speed_kmh      = np.random.weibull(2, n_samples) * 25
    ocean_temp_c        = np.random.normal(2, 3, n_samples)
    air_pressure_hpa    = np.random.normal(1013, 10, n_samples)
    days_since_last     = np.random.randint(1, 365, n_samples).astype(float)

    temperature_c       = np.clip(temperature_c, -40, 15)
    humidity_pct        = np.clip(humidity_pct, 40, 100)
    ice_velocity_m_day  = np.clip(ice_velocity_m_day, 0.1, 15)
    snowfall_mm         = np.clip(snowfall_mm, 0, 80)
    rainfall_mm         = np.clip(rainfall_mm, 0, 60)
    wind_speed_kmh      = np.clip(wind_speed_kmh, 0, 120)
    ocean_temp_c        = np.clip(ocean_temp_c, -2, 15)

    temp_factor         = np.clip((temperature_c + 5) / 20, 0, 1)
    velocity_factor     = np.clip(ice_velocity_m_day / 10, 0, 1)
    thickness_factor    = np.clip(1 - glacier_thickness_m / 600, 0, 1)
    ocean_factor        = np.clip((ocean_temp_c + 2) / 17, 0, 1)
    rain_factor         = np.clip(rainfall_mm / 60, 0, 1)
    humidity_factor     = np.clip((humidity_pct - 40) / 60, 0, 1)
    dormancy_factor     = np.clip(days_since_last / 365, 0, 1)

    stress_score = (
        0.25 * temp_factor
        + 0.20 * velocity_factor
        + 0.15 * thickness_factor
        + 0.15 * ocean_factor
        + 0.10 * rain_factor
        + 0.08 * humidity_factor
        + 0.07 * dormancy_factor
    )

    noise = np.random.normal(0, 0.08, n_samples)
    stress_score = np.clip(stress_score + noise, 0, 1)

    risk_level = np.where(stress_score < 0.25, 0,
             np.where(stress_score < 0.45, 1, 2))

    df = pd.DataFrame({
        "temperature_c":        np.round(temperature_c, 2),
        "humidity_pct":         np.round(humidity_pct, 1),
        "glacier_thickness_m":  np.round(glacier_thickness_m, 1),
        "ice_velocity_m_day":   np.round(ice_velocity_m_day, 3),
        "snowfall_mm":          np.round(snowfall_mm, 2),
        "rainfall_mm":          np.round(rainfall_mm, 2),
        "wind_speed_kmh":       np.round(wind_speed_kmh, 1),
        "ocean_temp_c":         np.round(ocean_temp_c, 2),
        "air_pressure_hpa":     np.round(air_pressure_hpa, 1),
        "days_since_last_event":days_since_last.astype(int),
        "risk_level":           risk_level,
    })

    df.to_csv("glacier_data.csv", index=False)
    print("Dataset saved! Total samples:", len(df))
    print(df["risk_level"].value_counts())
    return df

generate_glacier_dataset()