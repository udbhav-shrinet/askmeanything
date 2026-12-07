"""AskMeAnything: Google TimesFM & Monte Carlo Scenario Forecaster with Dynamic AI Analysis.
FastAPI backend providing REST APIs, Monte Carlo simulation, and serving the black/white minimal interface.
"""
import os
import json
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional

from forecast_engine import TimesFMForecastEngine
from scenario_ai import analyze_hypothetical_scenario
from monte_carlo_engine import MonteCarloForecastEngine, MonteCarloConfig

app = FastAPI(
    title="AskMeAnything",
    description="Advanced counterfactual scenario forecasting with TimesFM, Monte Carlo, and dynamic AI.",
    version="2.0.0"
)

forecast_engine = TimesFMForecastEngine(context_len=24, horizon=24)
mc_engine = MonteCarloForecastEngine(MonteCarloConfig(n_paths=200, context_len=24, horizon_len=24))

static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

class ScenarioRequest(BaseModel):
    query: str
    n_paths: Optional[int] = 200
    horizon_len: Optional[int] = 24
    use_monte_carlo: Optional[bool] = True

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
        "version": "2.0.0",
        "timesfm_backend": forecast_engine.backend,
        "monte_carlo_enabled": True,
        "theme": "black-white-minimal"
    }

@app.post("/api/analyze")
def analyze(req: ScenarioRequest):
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    # 1. AI analyzes scenario & extracts dynamic metric + multidimensional facets
    scenario_res = analyze_hypothetical_scenario(query)
    
    # 2. Extract metrics
    m = scenario_res.get("timesfm_metric", {})
    base_val = float(m.get("base_value", 100.0))
    shock_pct = float(m.get("shock_pct", 50.0))
    metric_name = m.get("name", "Composite Impact Index")
    unit = m.get("unit", "pts")
    horizon_unit = m.get("horizon_unit", "Months")
    horizon_len = req.horizon_len or 24

    # 3. Base TimesFM Forecast
    decay_type = m.get("decay_type", "structural")
    min_val = float(m.get("min_val", 0.0))
    max_val = float(m["max_val"]) if m.get("max_val") is not None else float("inf")

    forecast_res = forecast_engine.forecast_scenario(
        base_val=base_val,
        shock_pct=shock_pct,
        metric_name=metric_name,
        unit=unit,
        horizon_unit=horizon_unit,
        decay_type=decay_type,
        min_val=min_val,
        max_val=max_val
    )

    # 4. Optional Monte Carlo simulation
    mc_res = None
    if req.use_monte_carlo:
        try:
            mc_config = MonteCarloConfig(
                n_paths=min(req.n_paths or 200, 500),
                context_len=24,
                horizon_len=horizon_len
            )
            custom_mc = MonteCarloForecastEngine(mc_config)
            mc_res = custom_mc.generate_paths(
                base_val=base_val,
                shock_pct=shock_pct,
                metric_name=metric_name,
                unit=unit,
                horizon_unit=horizon_unit
            )
        except Exception as e:
            # Fallback if Monte Carlo fails
            print(f"Monte Carlo simulation error: {e}")

    return {
        "query": query,
        "scenario": scenario_res,
        "forecast": forecast_res,
        "monte_carlo": mc_res
    }

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=True)
