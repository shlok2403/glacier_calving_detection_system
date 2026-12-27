"""Monitored glacier sectors, sensor network, weather service, and persistent event log."""

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EVENTS_PATH = os.path.join(BASE_DIR, "events_log.json")

GLACIER_SECTORS: List[Dict[str, Any]] = [
    {
        "id": "jakobshavn",
        "name": "Jakobshavn Isbræ",
        "sector": "Sector Alpha",
        "region": "Ilulissat, Greenland",
        "city": "Ilulissat",
        "lat": 69.167,
        "lon": -49.833,
        "terrain_seed": 11,
        "baseline_features": {
            "temperature_c": 2.4,
            "humidity_pct": 82.0,
            "glacier_thickness_m": 215.0,
            "ice_velocity_m_day": 8.4,
            "snowfall_mm": 2.5,
            "rainfall_mm": 12.0,
            "wind_speed_kmh": 42.0,
            "ocean_temp_c": 3.8,
            "air_pressure_hpa": 996.0,
            "days_since_last_event": 95,
        },
        "sensors": [
            {"id": "GS-N1", "name": "Terminus North Radar", "status": "ON", "freq_ghz": "14.2 GHz", "signal": 94},
            {"id": "GS-C2", "name": "Calving Front Beacon", "status": "CRIT", "freq_ghz": "9.8 GHz", "signal": 88},
            {"id": "GS-S3", "name": "Submarine Sonar Sill", "status": "ON", "freq_ghz": "2.4 GHz", "signal": 91},
            {"id": "GS-U4", "name": "Upper Crevasse GPS", "status": "WARN", "freq_ghz": "5.8 GHz", "signal": 76},
            {"id": "GS-L5", "name": "Lateral Shear Array", "status": "ON", "freq_ghz": "4.1 GHz", "signal": 89},
        ],
    },
    {
        "id": "pine_island",
        "name": "Pine Island Glacier",
        "sector": "Sector Bravo",
        "region": "Amundsen Sea, Antarctica",
        "city": "Punta Arenas",
        "lat": -75.167,
        "lon": -100.0,
        "terrain_seed": 23,
        "baseline_features": {
            "temperature_c": -8.5,
            "humidity_pct": 74.0,
            "glacier_thickness_m": 320.0,
            "ice_velocity_m_day": 6.2,
            "snowfall_mm": 14.0,
            "rainfall_mm": 0.5,
            "wind_speed_kmh": 58.0,
            "ocean_temp_c": 2.9,
            "air_pressure_hpa": 989.0,
            "days_since_last_event": 140,
        },
        "sensors": [
            {"id": "PI-N1", "name": "Ice Shelf Edge Radar", "status": "ON", "freq_ghz": "12.6 GHz", "signal": 92},
            {"id": "PI-C2", "name": "Basal Cavity Mooring", "status": "WARN", "freq_ghz": "1.8 GHz", "signal": 81},
            {"id": "PI-S3", "name": "Grounding Line Acoustic", "status": "ON", "freq_ghz": "3.2 GHz", "signal": 87},
            {"id": "PI-U4", "name": "Rift Shear Extensometer", "status": "ON", "freq_ghz": "5.2 GHz", "signal": 90},
            {"id": "PI-L5", "name": "Margin Weather Mast", "status": "OFF", "freq_ghz": "0.0 GHz", "signal": 0},
        ],
    },
    {
        "id": "columbia",
        "name": "Columbia Glacier",
        "sector": "Sector Charlie",
        "region": "Prince William Sound, Alaska",
        "city": "Valdez",
        "lat": 61.13,
        "lon": -147.06,
        "terrain_seed": 37,
        "baseline_features": {
            "temperature_c": 5.1,
            "humidity_pct": 88.0,
            "glacier_thickness_m": 165.0,
            "ice_velocity_m_day": 4.9,
            "snowfall_mm": 1.0,
            "rainfall_mm": 22.0,
            "wind_speed_kmh": 34.0,
            "ocean_temp_c": 6.2,
            "air_pressure_hpa": 1001.0,
            "days_since_last_event": 48,
        },
        "sensors": [
            {"id": "CG-N1", "name": "Forebay LiDAR Tower", "status": "ON", "freq_ghz": "15.0 GHz", "signal": 96},
            {"id": "CG-C2", "name": "Hydro-Fracture Piezo", "status": "CRIT", "freq_ghz": "6.4 GHz", "signal": 85},
            {"id": "CG-S3", "name": "Fjord CTD Buoy", "status": "ON", "freq_ghz": "2.4 GHz", "signal": 93},
            {"id": "CG-U4", "name": "Meltwater Conduit Probe", "status": "WARN", "freq_ghz": "4.8 GHz", "signal": 79},
            {"id": "CG-L5", "name": "Seismic Geophone Pod", "status": "ON", "freq_ghz": "3.7 GHz", "signal": 91},
        ],
    },
    {
        "id": "perito_moreno",
        "name": "Perito Moreno",
        "sector": "Sector Delta",
        "region": "Santa Cruz, Patagonia",
        "city": "El Calafate",
        "lat": -50.496,
        "lon": -73.137,
        "terrain_seed": 53,
        "baseline_features": {
            "temperature_c": -1.5,
            "humidity_pct": 66.0,
            "glacier_thickness_m": 410.0,
            "ice_velocity_m_day": 1.9,
            "snowfall_mm": 9.0,
            "rainfall_mm": 3.5,
            "wind_speed_kmh": 38.0,
            "ocean_temp_c": 1.8,
            "air_pressure_hpa": 1011.0,
            "days_since_last_event": 22,
        },
        "sensors": [
            {"id": "PM-N1", "name": "North Wall Interferometer", "status": "ON", "freq_ghz": "11.4 GHz", "signal": 95},
            {"id": "PM-C2", "name": "Ice Dam Arch Sensor", "status": "ON", "freq_ghz": "7.2 GHz", "signal": 92},
            {"id": "PM-S3", "name": "Canal Hydrophone", "status": "ON", "freq_ghz": "2.1 GHz", "signal": 89},
            {"id": "PM-U4", "name": "Ablation Zone AWS", "status": "ON", "freq_ghz": "5.0 GHz", "signal": 94},
            {"id": "PM-L5", "name": "South Moraine Tiltmeter", "status": "ON", "freq_ghz": "3.3 GHz", "signal": 90},
        ],
    },
    {
        "id": "helheim",
        "name": "Helheim Glacier",
        "sector": "Sector Echo",
        "region": "Sermilik Fjord, Greenland",
        "city": "Tasiilaq",
        "lat": 66.35,
        "lon": -38.2,
        "terrain_seed": 71,
        "baseline_features": {
            "temperature_c": -3.2,
            "humidity_pct": 76.0,
            "glacier_thickness_m": 280.0,
            "ice_velocity_m_day": 5.6,
            "snowfall_mm": 7.5,
            "rainfall_mm": 4.0,
            "wind_speed_kmh": 46.0,
            "ocean_temp_c": 2.4,
            "air_pressure_hpa": 1002.0,
            "days_since_last_event": 64,
        },
        "sensors": [
            {"id": "HH-N1", "name": "Sermilik Terminus Cam", "status": "ON", "freq_ghz": "13.1 GHz", "signal": 90},
            {"id": "HH-C2", "name": "Glacial Earthquake Array", "status": "WARN", "freq_ghz": "8.5 GHz", "signal": 82},
            {"id": "HH-S3", "name": "Sub-Surface Thermal Line", "status": "ON", "freq_ghz": "2.9 GHz", "signal": 88},
            {"id": "HH-U4", "name": "Crevasse Strain Gauge", "status": "ON", "freq_ghz": "5.5 GHz", "signal": 91},
            {"id": "HH-L5", "name": "East Margin Relay", "status": "OFF", "freq_ghz": "0.0 GHz", "signal": 0},
        ],
    },
]


def get_sector(sector_id: str) -> Dict[str, Any]:
    for s in GLACIER_SECTORS:
        if s["id"] == sector_id:
            return s
    return GLACIER_SECTORS[0]


def fetch_live_weather(
    city: Optional[str] = None,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    api_key: str = "",
) -> Dict[str, Any]:
    """Fetch live weather via OpenWeatherMap, with automatic Open-Meteo fallback."""
    if api_key and city:
        try:
            url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
            resp = requests.get(url, timeout=6)
            if resp.status_code == 200:
                data = resp.json()
                return {
                    "source": f"OpenWeatherMap ({data.get('name', city)})",
                    "temperature_c": round(float(data["main"]["temp"]), 2),
                    "humidity_pct": round(float(data["main"]["humidity"]), 1),
                    "wind_speed_kmh": round(float(data["wind"]["speed"]) * 3.6, 1),
                    "air_pressure_hpa": round(float(data["main"]["pressure"]), 1),
                    "rainfall_mm": round(float(data.get("rain", {}).get("1h", 0.0)), 2),
                    "snowfall_mm": round(float(data.get("snow", {}).get("1h", 0.0)), 2),
                    "condition": data.get("weather", [{}])[0].get("description", "Clear").title(),
                }
        except Exception:
            pass

    # Fallback: Open-Meteo (free, coordinate-based, no API key required)
    if lat is not None and lon is not None:
        try:
            url = (
                "https://api.open-meteo.com/v1/forecast"
                f"?latitude={lat}&longitude={lon}"
                "&current=temperature_2m,relative_humidity_2m,rain,snowfall,surface_pressure,wind_speed_10m"
            )
            resp = requests.get(url, timeout=6)
            if resp.status_code == 200:
                cur = resp.json().get("current", {})
                return {
                    "source": f"Open-Meteo Satellite ({lat:.2f}, {lon:.2f})",
                    "temperature_c": round(float(cur.get("temperature_2m", -4.0)), 2),
                    "humidity_pct": round(float(cur.get("relative_humidity_2m", 75.0)), 1),
                    "wind_speed_kmh": round(float(cur.get("wind_speed_10m", 25.0)), 1),
                    "air_pressure_hpa": round(float(cur.get("surface_pressure", 1010.0)), 1),
                    "rainfall_mm": round(float(cur.get("rain", 0.0)), 2),
                    "snowfall_mm": round(float(cur.get("snowfall", 0.0)) * 10.0, 2),
                    "condition": "Satellite Telemetry Sync",
                }
        except Exception:
            pass

    raise RuntimeError("Unable to reach OpenWeatherMap or Open-Meteo weather services.")


def load_events() -> List[Dict[str, Any]]:
    if not os.path.exists(EVENTS_PATH):
        default_events = [
            {
                "id": "evt-001",
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                "sector": "Jakobshavn Isbræ (Sector Alpha)",
                "severity": "HIGH",
                "title": "Fracture Acceleration Detected",
                "detail": "Calving front velocity reached 8.4 m/day; GS-C2 beacon triggered priority watch.",
                "acknowledged": False,
            },
            {
                "id": "evt-002",
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                "sector": "Columbia Glacier (Sector Charlie)",
                "severity": "MEDIUM",
                "title": "Hydro-Fracture Rainfall Spike",
                "detail": "22 mm liquid precipitation infiltrating surface crevasse network.",
                "acknowledged": False,
            },
        ]
        save_events(default_events)
        return default_events

    with open(EVENTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_events(events: List[Dict[str, Any]]) -> None:
    with open(EVENTS_PATH, "w", encoding="utf-8") as f:
        json.dump(events[:100], f, indent=2)


def append_event(sector_name: str, severity: str, title: str, detail: str) -> Dict[str, Any]:
    events = load_events()
    entry = {
        "id": f"evt-{int(datetime.now(timezone.utc).timestamp() * 1000) % 1000000}",
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "sector": sector_name,
        "severity": severity,
        "title": title,
        "detail": detail,
        "acknowledged": False,
    }
    events.insert(0, entry)
    save_events(events)
    return entry


def generate_incident_report(sector: Dict[str, Any], prediction: Dict[str, Any], model_meta: Dict[str, Any]) -> str:
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    drivers_md = "\n".join(
        f"- **{d['label']}** (`{d['value']}`): `{d['impact_pct']:+.1f}%` risk contribution"
        for d in prediction["xai_drivers"][:5]
    )
    actions_md = "\n".join(
        f"- **[{a['priority']}] {a['title']}**: {a['detail']}"
        for a in prediction["mitigation_actions"]
    )
    return f"""# GlacierSentry AI — Cryospheric Calving Risk Briefing

**Generated:** {now_str}  
**Monitored Glacier:** {sector['name']} ({sector['sector']}) — {sector['region']}  
**Coordinates:** {sector['lat']:.3f}, {sector['lon']:.3f}  
**Production AI Model:** {model_meta.get('active_model', 'Ensemble')} (Test Acc: {model_meta.get('test_accuracy', 0)*100:.1f}%, ROC-AUC: {model_meta.get('roc_auc', 0):.3f})

---

## 1. Executive Risk Assessment
- **Predicted Risk Class:** `{prediction['risk_level']}`
- **Calving Probability Index:** `{prediction['calving_probability']}%`
- **Class Distribution:** LOW `{prediction['class_probabilities']['LOW']}%` | MEDIUM `{prediction['class_probabilities']['MEDIUM']}%` | HIGH `{prediction['class_probabilities']['HIGH']}%`
- **Estimated Potential Calving Volume:** `{prediction['estimated_volume_m3']:,} m³`
- **Fjord Displacement / Tsunami Hazard:** `{prediction['tsunami_hazard']}`

## 2. Top Explainable AI (XAI) Risk Drivers
{drivers_md}

## 3. Engineered Cryospheric Indicators
- **Melt Index:** `{prediction['engineered_metrics']['melt_index']}`
- **Submarine Thermal-Ocean Stress:** `{prediction['engineered_metrics']['thermal_ocean_stress']}`
- **Hydro-Fracture Risk:** `{prediction['engineered_metrics']['hydro_fracture_risk']}`
- **Velocity / Thickness Ratio:** `{prediction['engineered_metrics']['velocity_thickness_ratio']}`
- **Storm Instability:** `{prediction['engineered_metrics']['storm_instability']}`

## 4. Recommended Tactical Mitigations
{actions_md}
"""
