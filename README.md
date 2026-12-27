# GlacierSentry AI — Glacier Calving Detection & Early Warning System

AI-powered cryospheric monitoring platform using a multi-model ensemble (**Random Forest + HistGradientBoosting + XGBoost**, `87.4%` test accuracy, `0.97` ROC-AUC) with a dark glassmorphic 3D tactical command center UI.

## Key Features
- **3D Topographic Glacier Terrain UI (`server.py` + `static/`)**: Interactive 3D perspective glacier terrain with dynamic molten-orange thermal fracture zones, cool emerald/cyan icefield shading, seismic pulse wave animations, and floating glassmorphic HUD callouts.
- **Multi-Glacier & Sensor Network (`sectors.py`)**: 5 real tidewater glaciers (*Jakobshavn Isbræ, Pine Island, Columbia, Perito Moreno, Helheim*) each with 5 interactive sensor beacons and dual telemetry stations.
- **Explainable AI (XAI) & Physics Feature Engineering (`glacier_features.py`, `glacier_engine.py`)**: Per-feature sensitivity risk attribution, Melt Index, Submarine Thermal-Ocean Stress, Hydro-Fracture Risk, Overhang Strain, Estimated Calving Volume ($m^3$), and Fjord Tsunami Hazard classification.
- **7-Day Risk Trajectory Simulator**: Multi-day calving probability projections across 4 climate scenarios (*Current Trend, Heatwave Surge, Arctic Storm, Cooling Stabilization*) with Time-to-Critical estimation.
- **Live Weather Telemetry**: OpenWeatherMap API integration with automatic Open-Meteo satellite coordinate fallback.
- **Batch CSV Prediction & Incident Reporting**: Multi-row CSV classification, persistent event/alert log (`events_log.json`), and downloadable Markdown incident briefings.

## Quick Start

### 1. Retrain / Benchmark Models (Optional — pre-trained model included)
```bash
python generate_dataset.py
python train_model.py
```

### 2. Launch the Flagship Tactical 3D SaaS UI (Recommended)
```bash
python server.py
```
Open `http://127.0.0.1:8000` in your browser.

### 3. Or Launch the Synchronized Streamlit Dashboard
```bash
python -m streamlit run app.py
```
