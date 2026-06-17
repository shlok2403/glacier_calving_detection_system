import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

MODEL_PATH = "glacier_model.joblib"
META_PATH  = "model_meta.json"

FEATURE_COLS = [
    "temperature_c", "humidity_pct", "glacier_thickness_m",
    "ice_velocity_m_day", "snowfall_mm", "rainfall_mm",
    "wind_speed_kmh", "ocean_temp_c", "air_pressure_hpa",
    "days_since_last_event",
]
CLASS_NAMES  = ["LOW", "MEDIUM", "HIGH"]
RISK_COLORS  = {"LOW": "#2ECC71", "MEDIUM": "#F39C12", "HIGH": "#E74C3C"}
RISK_EMOJI   = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🔴"}

st.set_page_config(
    page_title="Glacier Calving Risk Monitor",
    page_icon="🧊",
    layout="wide"
)

@st.cache_resource
def load_model():
    pipeline = joblib.load(MODEL_PATH)
    with open(META_PATH) as f:
        meta = json.load(f)
    return pipeline, meta

pipeline, meta = load_model()

st.markdown("""
<div style="background:linear-gradient(135deg,#0d1b2a,#1c3a5e);
            padding:1.5rem 2rem; border-radius:12px; margin-bottom:1.5rem;">
    <h1 style="margin:0; color:#7ec8e3;">🧊 Glacier Calving Risk Monitoring System</h1>
    <p style="margin:0.3rem 0 0; color:#8baabb;">
        AI-powered real-time risk classification · by Shlok Kakde
    </p>
</div>
""", unsafe_allow_html=True)

st.sidebar.header("🎚 Input Parameters")

temperature_c        = st.sidebar.slider("Temperature (°C)",        -40,   15,   -5)
humidity_pct         = st.sidebar.slider("Humidity (%)",             40,  100,   70)
glacier_thickness_m  = st.sidebar.slider("Ice Thickness (m)",        50,  600,  250)
ice_velocity_m_day   = st.sidebar.slider("Ice Velocity (m/day)",    0.1, 15.0,  1.5)
snowfall_mm          = st.sidebar.slider("Snowfall (mm)",            0.0, 80.0,  5.0)
rainfall_mm          = st.sidebar.slider("Rainfall (mm)",            0.0, 60.0,  2.0)
wind_speed_kmh       = st.sidebar.slider("Wind Speed (km/h)",          0,  120,   25)
ocean_temp_c         = st.sidebar.slider("Ocean Temp (°C)",         -2.0, 15.0,  2.0)
air_pressure_hpa     = st.sidebar.slider("Air Pressure (hPa)",       970, 1040, 1013)
days_since_last_event= st.sidebar.slider("Days Since Last Calving",    1,  365,   30)

features = {
    "temperature_c":         temperature_c,
    "humidity_pct":          humidity_pct,
    "glacier_thickness_m":   glacier_thickness_m,
    "ice_velocity_m_day":    ice_velocity_m_day,
    "snowfall_mm":           snowfall_mm,
    "rainfall_mm":           rainfall_mm,
    "wind_speed_kmh":        wind_speed_kmh,
    "ocean_temp_c":          ocean_temp_c,
    "air_pressure_hpa":      air_pressure_hpa,
    "days_since_last_event": days_since_last_event,
}

row    = pd.DataFrame([features])
idx    = int(pipeline.predict(row)[0])
probs  = pipeline.predict_proba(row)[0]
label  = CLASS_NAMES[idx]
prob   = round((probs[1] + probs[2]) * 100, 1)
prob   = round((probs[1] + probs[2]) * 100, 1)

if prob >= 65:
    label = "HIGH"
elif prob >= 35:
    label = "MEDIUM"
else:
    label = "LOW"

color  = RISK_COLORS[label]
emoji  = RISK_EMOJI[label]

st.markdown(
    f'<div style="background:{color}22; border:2px solid {color}; '
    f'border-radius:12px; padding:1rem 1.5rem; margin-bottom:1.2rem;">'
    f'<span style="font-size:1rem; color:#8baabb;">Current Risk Level</span><br>'
    f'<span style="font-size:2.8rem; font-weight:900; color:{color};">'
    f'{emoji} {label}</span>'
    f'&nbsp;&nbsp;<span style="font-size:1.1rem;">'
    f'Calving Probability: <b>{prob}%</b></span>'
    f'</div>',
    unsafe_allow_html=True
)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Temperature",   f"{temperature_c}°C")
c2.metric("Ice Thickness", f"{glacier_thickness_m}m")
c3.metric("Ice Velocity",  f"{ice_velocity_m_day} m/day")
c4.metric("Ocean Temp",    f"{ocean_temp_c}°C")
c5.metric("Days Since",    f"{days_since_last_event}d")

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### 🎯 Risk Gauge")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob,
        number={"suffix": "%"},
        title={"text": "Calving Probability"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar":  {"color": color},
            "steps": [
                {"range": [0,  35], "color": "#1a3a2a"},
                {"range": [35, 65], "color": "#3a2e0d"},
                {"range": [65,100], "color": "#3a0d0d"},
            ],
        }
    ))
    fig.update_layout(height=280, margin=dict(t=60,b=10,l=20,r=20))
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("#### 📊 Class Probabilities")
    prob_dict = {CLASS_NAMES[i]: round(probs[i]*100, 1) for i in range(3)}
    fig2 = go.Figure(go.Bar(
        x=list(prob_dict.keys()),
        y=list(prob_dict.values()),
        marker_color=[RISK_COLORS[l] for l in prob_dict],
        text=[f"{v}%" for v in prob_dict.values()],
        textposition="outside",
    ))
    fig2.update_layout(
        height=280,
        yaxis=dict(range=[0,110]),
        margin=dict(t=20,b=10,l=10,r=10)
    )
    st.plotly_chart(fig2, use_container_width=True)

with st.expander("🔍 View Input Features"):
    st.dataframe(pd.DataFrame([features]).T.rename(columns={0:"Value"}))

with st.expander("🤖 Model Info"):
    st.write(f"**Test Accuracy:** {meta['test_accuracy']*100:.1f}%")
    if os.path.exists("confusion_matrix.png"):
        st.image("confusion_matrix.png", caption="Confusion Matrix")

#access:python -m streamlit run app.py