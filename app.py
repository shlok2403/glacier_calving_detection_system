"""GlacierSentry AI — Streamlit Tactical Command Center (Synchronized with Starlette UI)."""

import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from glacier_engine import (
    load_model_bundle,
    predict_batch_dataframe,
    predict_calving_risk,
    simulate_7day_forecast,
)
from sectors import (
    GLACIER_SECTORS,
    append_event,
    fetch_live_weather,
    generate_incident_report,
    get_sector,
    load_events,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

RISK_COLORS = {"LOW": "#10b981", "MEDIUM": "#f59e0b", "HIGH": "#ff4d2e"}
RISK_EMOJI = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🔴"}

st.set_page_config(
    page_title="GlacierSentry AI — Calving Command Center",
    page_icon="🧊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark smoked-glass styling matching the tactical command UI
st.markdown(
    """
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"] {
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
.stApp {
    background: radial-gradient(circle at 50% 15%, #12171f 0%, #0b0e13 65%, #080a0e 100%);
    color: #edf1f5;
}
.tac-header {
    background: rgba(17, 20, 25, 0.78);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 0.95rem 1.35rem;
    margin-bottom: 1rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.tac-card {
    background: rgba(24, 28, 35, 0.75);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 1rem 1.2rem;
}
</style>
""",
    unsafe_allow_html=True,
)

_, meta = load_model_bundle()

# Sector Selection & Live Weather Sidebar
st.sidebar.markdown("### 🛰 Sector & Telemetry")
sector_names = {s["id"]: f"{s['name']} · {s['sector']}" for s in GLACIER_SECTORS}
selected_sector_id = st.sidebar.selectbox(
    "Monitored Glacier Sector",
    options=list(sector_names.keys()),
    format_func=lambda k: sector_names[k],
)
sector = get_sector(selected_sector_id)

if st.session_state.get("loaded_sector") != selected_sector_id:
    st.session_state["loaded_sector"] = selected_sector_id
    for k, v in sector["baseline_features"].items():
        st.session_state[k] = v

api_key = os.getenv("OPENWEATHER_API_KEY", "")
city_input = st.sidebar.text_input("Weather City (optional)", value=sector["city"])
if st.sidebar.button("🔄 Sync Live Weather", use_container_width=True):
    try:
        w = fetch_live_weather(
            city=city_input.strip() or sector["city"],
            lat=sector["lat"],
            lon=sector["lon"],
            api_key=api_key,
        )
        st.session_state["temperature_c"] = w["temperature_c"]
        st.session_state["humidity_pct"] = w["humidity_pct"]
        st.session_state["wind_speed_kmh"] = w["wind_speed_kmh"]
        st.session_state["air_pressure_hpa"] = w["air_pressure_hpa"]
        st.session_state["rainfall_mm"] = w["rainfall_mm"]
        st.session_state["snowfall_mm"] = w["snowfall_mm"]
        st.sidebar.success(f"Synced: {w['source']} ({w['temperature_c']}°C)")
    except Exception as exc:
        st.sidebar.error(f"Weather sync failed: {exc}")

st.sidebar.markdown("---")
st.sidebar.markdown("### 🎛 Environmental Parameters")

features = {
    "temperature_c": st.sidebar.slider("Air Temperature (°C)", -40.0, 15.0, float(st.session_state.get("temperature_c", -5.0)), 0.5),
    "humidity_pct": st.sidebar.slider("Humidity (%)", 40.0, 100.0, float(st.session_state.get("humidity_pct", 70.0)), 1.0),
    "glacier_thickness_m": st.sidebar.slider("Ice Thickness (m)", 50.0, 600.0, float(st.session_state.get("glacier_thickness_m", 250.0)), 1.0),
    "ice_velocity_m_day": st.sidebar.slider("Ice Velocity (m/day)", 0.1, 15.0, float(st.session_state.get("ice_velocity_m_day", 2.0)), 0.1),
    "snowfall_mm": st.sidebar.slider("Snowfall (mm)", 0.0, 80.0, float(st.session_state.get("snowfall_mm", 5.0)), 0.5),
    "rainfall_mm": st.sidebar.slider("Rainfall (mm)", 0.0, 60.0, float(st.session_state.get("rainfall_mm", 2.0)), 0.5),
    "wind_speed_kmh": st.sidebar.slider("Wind Speed (km/h)", 0.0, 120.0, float(st.session_state.get("wind_speed_kmh", 25.0)), 1.0),
    "ocean_temp_c": st.sidebar.slider("Ocean Temp (°C)", -2.0, 15.0, float(st.session_state.get("ocean_temp_c", 2.0)), 0.2),
    "air_pressure_hpa": st.sidebar.slider("Air Pressure (hPa)", 970.0, 1040.0, float(st.session_state.get("air_pressure_hpa", 1013.0)), 1.0),
    "days_since_last_event": st.sidebar.slider("Days Since Last Calving", 1, 365, int(st.session_state.get("days_since_last_event", 30))),
}

prediction = predict_calving_risk(features)
risk_level = prediction["risk_level"]
prob = prediction["calving_probability"]
color = RISK_COLORS[risk_level]
emoji = RISK_EMOJI[risk_level]

active_sensors = sum(1 for n in sector["sensors"] if n["status"] != "OFF")

# Top Tactical Banner
st.markdown(
    f"""
<div class="tac-header">
  <div>
    <div style="font-size:1.15rem; font-weight:600; color:#f3f5f8; letter-spacing:-0.01em;">GlacierSentry <span style="color:#7f8a98; font-weight:400;">/ Cryospheric Telemetry</span></div>
    <div style="font-size:0.8rem; color:#7f8a98;">{sector['name']} ({sector['sector']}) · {sector['region']} · Sensors: {active_sensors}/{len(sector['sensors'])} Active</div>
  </div>
  <div style="text-align:right;">
    <span style="font-size:0.74rem; color:#7f8a98;">Calving Threat Level</span><br/>
    <span style="font-size:1.45rem; font-weight:600; color:{color};">{risk_level.title()} · {prob}%</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# Top KPI Strip
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Air Temp", f"{features['temperature_c']:.1f}°C")
k2.metric("Ice Velocity", f"{features['ice_velocity_m_day']:.1f} m/day")
k3.metric("Ocean Temp", f"{features['ocean_temp_c']:.1f}°C")
k4.metric("Est. Calving Vol", f"{prediction['estimated_volume_m3']:,} m³")
k5.metric("Tsunami Hazard", prediction["tsunami_hazard"])

tab_cmd, tab_forecast, tab_batch, tab_model = st.tabs(
    ["🗺 3D Terrain & XAI", "📈 7-Day Forecast", "📂 Batch CSV Analysis", "🤖 AI Model Lab & Logs"]
)

with tab_cmd:
    c_left, c_right = st.columns([1.35, 1.0])

    with c_left:
        st.markdown("#### 3D Topographic Fracture & Thermal Stress Map")
        gx = np.linspace(-1, 1, 45)
        gz = np.linspace(-1, 1, 35)
        X, Z = np.meshgrid(gx, gz)
        seed = sector["terrain_seed"]
        elev = (
            np.exp(-((X + 0.12) ** 2 * 4.5 + (Z + 0.18) ** 2 * 4.2)) * 1.35
            + np.exp(-((X - 0.42) ** 2 * 5.0 + (Z + 0.05) ** 2 * 4.0)) * 0.95
            + np.sin(X * 9.5 + seed) * np.cos(Z * 8.2) * 0.1
        )
        heat = np.clip((0.35 - X) * 0.8 + (Z + 0.3) * 0.4, 0, 1) * (0.35 + prob / 100.0)

        fig3d = go.Figure(
            data=[
                go.Surface(
                    x=X,
                    y=Z,
                    z=elev,
                    surfacecolor=heat,
                    colorscale=[[0, "#0a3d42"], [0.45, "#10b981"], [0.72, "#f59e0b"], [1.0, "#ff4d2e"]],
                    showscale=False,
                )
            ]
        )
        fig3d.update_layout(
            height=410,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=0, r=0, t=10, b=0),
            scene=dict(
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                zaxis=dict(visible=False),
                camera=dict(eye=dict(x=1.45, y=1.35, z=0.85)),
            ),
        )
        st.plotly_chart(fig3d, use_container_width=True)

    with c_right:
        st.markdown("#### 🔍 Explainable AI (XAI) Risk Drivers")
        top_drivers = prediction["xai_drivers"][:7]
        fig_xai = go.Figure(
            go.Bar(
                y=[d["label"] for d in top_drivers][::-1],
                x=[d["impact_pct"] for d in top_drivers][::-1],
                orientation="h",
                marker_color=["#ff4d2e" if d["impact_pct"] > 0 else "#10b981" for d in top_drivers][::-1],
                text=[f"{d['impact_pct']:+.1f}%" for d in top_drivers][::-1],
                textposition="outside",
            )
        )
        fig_xai.update_layout(
            height=260,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#eef4f8"),
            margin=dict(l=10, r=40, t=10, b=10),
        )
        st.plotly_chart(fig_xai, use_container_width=True)

        st.markdown("#### 🛡 AI Tactical Mitigations")
        for act in prediction["mitigation_actions"]:
            st.info(f"**[{act['priority']}] {act['title']}** — {act['detail']}")

with tab_forecast:
    scenario = st.selectbox(
        "Select Climate Scenario",
        ["current_trend", "heatwave_surge", "arctic_storm", "cooling_stabilization"],
        format_func=lambda s: s.replace("_", " ").title(),
    )
    f_res = simulate_7day_forecast(features, scenario)
    fdf = pd.DataFrame(f_res["forecast"])

    ttc_msg = (
        "Stable (>7 days)"
        if f_res["time_to_critical_days"] is None
        else ("CRITICAL NOW" if f_res["time_to_critical_days"] == 0 else f"Critical Threshold in {f_res['time_to_critical_days']} days")
    )
    st.markdown(f"**Projected Time-to-Critical:** `{ttc_msg}`")

    fig_fc = go.Figure()
    fig_fc.add_trace(
        go.Scatter(
            x=fdf["label"],
            y=fdf["probability"],
            mode="lines+markers+text",
            text=[f"{p}%" for p in fdf["probability"]],
            textposition="top center",
            line=dict(color="#22d3ee", width=3),
            marker=dict(size=9, color=[RISK_COLORS[r] for r in fdf["risk_level"]]),
        )
    )
    fig_fc.add_hline(y=65, line_dash="dash", line_color="#ff4d2e", annotation_text="HIGH Risk Threshold (65%)")
    fig_fc.update_layout(
        height=340,
        yaxis=dict(range=[0, 108], title="Calving Probability (%)"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#eef4f8"),
    )
    st.plotly_chart(fig_fc, use_container_width=True)

with tab_batch:
    st.markdown("#### Upload Sensor CSV for Batch Multi-Row Classification")
    uploaded = st.file_uploader("Upload CSV (requires the 10 glacier sensor columns)", type=["csv"])
    if uploaded is not None:
        df_in = pd.read_csv(uploaded)
        try:
            batch_out = predict_batch_dataframe(df_in)
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Rows Analyzed", batch_out["total_rows"])
            b2.metric("HIGH Risk", batch_out["counts"]["HIGH"])
            b3.metric("MEDIUM Risk", batch_out["counts"]["MEDIUM"])
            b4.metric("Avg Probability", f"{batch_out['avg_probability']}%")
            st.dataframe(pd.DataFrame(batch_out["records"]).head(50), use_container_width=True)
            st.download_button(
                "⬇ Download Annotated Predictions CSV",
                data=batch_out["csv_text"],
                file_name="glacier_batch_predictions.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Batch error: {exc}")

with tab_model:
    st.markdown(f"**Production Model:** `{meta.get('active_model')}` · **Test Accuracy:** `{meta.get('test_accuracy', 0)*100:.2f}%` · **ROC-AUC:** `{meta.get('roc_auc', 0):.4f}`")
    if "benchmarks" in meta:
        st.dataframe(pd.DataFrame(meta["benchmarks"]), use_container_width=True)
    m_c1, m_c2 = st.columns(2)
    with m_c1:
        cm_img = os.path.join(BASE_DIR, "confusion_matrix.png")
        if os.path.exists(cm_img):
            st.image(cm_img, caption="Confusion Matrix")
    with m_c2:
        fi_img = os.path.join(BASE_DIR, "feature_importance.png")
        if os.path.exists(fi_img):
            st.image(fi_img, caption="Global Cryospheric Feature Importance")

    report_md = generate_incident_report(sector, prediction, meta)
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        st.download_button(
            "📄 Download Incident Briefing (.md)",
            data=report_md,
            file_name=f"glaciersentry_{sector['id']}_report.md",
            mime="text/markdown",
        )
    with col_r2:
        if st.button("🚨 Log Current Risk Snapshot to Event Log"):
            append_event(
                f"{sector['name']} ({sector['sector']})",
                risk_level,
                f"Manual Snapshot ({prob}%)",
                f"Logged from Streamlit dashboard. Tsunami Hazard: {prediction['tsunami_hazard']}.",
            )
            st.success("Logged to events_log.json!")

    st.markdown("#### Recent Event Log")
    st.dataframe(pd.DataFrame(load_events()), use_container_width=True)
