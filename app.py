"""AskMeAnything: Google TimesFM Scenario Forecaster with Dynamic AI Perspectives.
FastAPI backend providing REST APIs and serving the minimal single-page interface.
"""
import os
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from forecast_engine import TimesFMForecastEngine
from scenario_ai import analyze_hypothetical_scenario

app = FastAPI(
    title="AskMeAnything",
    description="Hypothetical scenario forecasting using Google's TimesFM and adaptive multi-domain AI.",
    version="1.0.0"
)

forecast_engine = TimesFMForecastEngine(context_len=30, horizon=24)

# Mount static files
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

class ScenarioRequest(BaseModel):
    query: str

@app.get("/")
def serve_index():
    root_index = os.path.join(os.path.dirname(__file__), "index.html")
    if os.path.exists(root_index):
        return FileResponse(root_index)
    static_index = os.path.join(static_dir, "index.html")
    if os.path.exists(static_index):
        return FileResponse(static_index)
    return {"message": "AskMeAnything API is active."}

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "service": "AskMeAnything",
        "timesfm_backend": forecast_engine.backend,
        "model_status": forecast_engine.model_status,
        "torch_available": forecast_engine.torch_available,
    }

@app.post("/api/analyze")
def analyze(req: ScenarioRequest):
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    # 1. AI analyzes scenario & extracts dynamic metric + multidimensional facets
    scenario_res = analyze_hypothetical_scenario(query)
    
    # 2. TimesFM forecasts time series trajectory & quantile envelope
    m = scenario_res.get("timesfm_metric", {})
    base_val = float(m.get("base_value", 100.0))
    shock_pct = float(m.get("shock_pct", 50.0))
    metric_name = m.get("name", "Composite Impact Index")
    unit = m.get("unit", "pts")
    horizon_unit = m.get("horizon_unit", "Months")

    forecast_res = forecast_engine.forecast_scenario(
        base_val=base_val,
        shock_pct=shock_pct,
        metric_name=metric_name,
        unit=unit,
        horizon_unit=horizon_unit
    )

    return {
        "query": query,
        "scenario": scenario_res,
        "forecast": forecast_res
    }

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=True)
