"""Starlette + Uvicorn Backend for GlacierSentry AI Tactical Command Center."""

import io
import os
from typing import Any, Dict

import pandas as pd
import uvicorn
from dotenv import load_dotenv
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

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
    save_events,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

load_dotenv(os.path.join(BASE_DIR, ".env"))


async def index(request: Request):
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


async def api_state(request: Request):
    _, meta = load_model_bundle()
    sector_id = request.query_params.get("sector_id", GLACIER_SECTORS[0]["id"])
    sector = get_sector(sector_id)
    prediction = predict_calving_risk(sector["baseline_features"])
    forecast = simulate_7day_forecast(sector["baseline_features"], "current_trend")
    events = load_events()
    return JSONResponse(
        {
            "sectors": GLACIER_SECTORS,
            "active_sector": sector,
            "prediction": prediction,
            "forecast": forecast,
            "model_meta": meta,
            "events": events,
        }
    )


async def api_predict(request: Request):
    payload: Dict[str, Any] = await request.json()
    features = payload.get("features", payload)
    prediction = predict_calving_risk(features)
    return JSONResponse(prediction)


async def api_forecast(request: Request):
    payload: Dict[str, Any] = await request.json()
    features = payload.get("features", {})
    scenario = payload.get("scenario", "current_trend")
    forecast = simulate_7day_forecast(features, scenario)
    return JSONResponse(forecast)


async def api_weather(request: Request):
    payload: Dict[str, Any] = await request.json()
    sector_id = payload.get("sector_id", GLACIER_SECTORS[0]["id"])
    custom_city = (payload.get("city") or "").strip()
    sector = get_sector(sector_id)
    city = custom_city or sector["city"]
    api_key = os.getenv("OPENWEATHER_API_KEY", "")

    try:
        weather = fetch_live_weather(
            city=city,
            lat=sector["lat"] if not custom_city else None,
            lon=sector["lon"] if not custom_city else None,
            api_key=api_key,
        )
        append_event(
            f"{sector['name']} ({sector['sector']})",
            "INFO",
            f"Weather Telemetry Synced: {city}",
            f"{weather['source']} — {weather['temperature_c']}°C, Wind {weather['wind_speed_kmh']} km/h.",
        )
        return JSONResponse({"ok": True, "weather": weather})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


async def api_batch(request: Request):
    form = await request.form()
    upload = form.get("file")
    if upload is None:
        return JSONResponse({"ok": False, "error": "No CSV file uploaded."}, status_code=400)
    raw_bytes = await upload.read()
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
        result = predict_batch_dataframe(df)
        return JSONResponse({"ok": True, **result})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


async def api_events(request: Request):
    if request.method == "GET":
        return JSONResponse({"events": load_events()})
    payload = await request.json()
    action = payload.get("action", "add")
    if action == "ack_all":
        events = load_events()
        for e in events:
            e["acknowledged"] = True
        save_events(events)
        return JSONResponse({"events": events})
    entry = append_event(
        payload.get("sector", "System"),
        payload.get("severity", "INFO"),
        payload.get("title", "Operator Action"),
        payload.get("detail", ""),
    )
    return JSONResponse({"event": entry, "events": load_events()})


async def api_report(request: Request):
    payload = await request.json()
    sector = get_sector(payload.get("sector_id", GLACIER_SECTORS[0]["id"]))
    features = payload.get("features", sector["baseline_features"])
    prediction = predict_calving_risk(features)
    _, meta = load_model_bundle()
    md = generate_incident_report(sector, prediction, meta)
    return PlainTextResponse(
        md,
        headers={"Content-Disposition": f'attachment; filename="glaciersentry_{sector["id"]}_report.md"'},
    )


async def api_asset(request: Request):
    name = request.path_params["name"]
    allowed = {"confusion_matrix.png", "feature_importance.png"}
    if name not in allowed:
        return JSONResponse({"error": "Not found"}, status_code=404)
    path = os.path.join(BASE_DIR, name)
    if not os.path.exists(path):
        return JSONResponse({"error": "Asset not generated yet"}, status_code=404)
    return FileResponse(path)


routes = [
    Route("/", index),
    Route("/api/state", api_state),
    Route("/api/predict", api_predict, methods=["POST"]),
    Route("/api/forecast", api_forecast, methods=["POST"]),
    Route("/api/weather", api_weather, methods=["POST"]),
    Route("/api/batch", api_batch, methods=["POST"]),
    Route("/api/events", api_events, methods=["GET", "POST"]),
    Route("/api/report", api_report, methods=["POST"]),
    Route("/assets/{name}", api_asset),
    Mount("/static", app=StaticFiles(directory=STATIC_DIR), name="static"),
]

app = Starlette(debug=False, routes=routes)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


if __name__ == "__main__":
    print("Starting GlacierSentry AI Command Center at http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
