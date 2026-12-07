"""Assert-based test suite for AskMeAnything.
Verifies TimesFM quantile forecasting, scenario analysis, and API endpoints.
"""
from forecast_engine import TimesFMForecastEngine
from scenario_ai import analyze_hypothetical_scenario
from fastapi.testclient import TestClient
from app import app

def test_timesfm_quantile_forecast():
    """Verify TimesFM forecast engine generates valid quantiles without crossings."""
    engine = TimesFMForecastEngine(context_len=20, horizon=15)
    res = engine.forecast_scenario(base_val=300.0, shock_pct=100.0, metric_name="Delhi AQI", unit="AQI")
    
    assert res["metric"] == "Delhi AQI"
    assert len(res["history"]) == 20
    assert len(res["forecast"]) == 15
    assert res["summary"]["shock_pct"] == 100.0
    
    for step_data in res["forecast"]:
        p10 = step_data["p10"]
        p50 = step_data["p50"]
        p90 = step_data["p90"]
        # Quantile ordering invariant: p10 <= p50 <= p90
        assert p10 <= p50, f"Quantile crossing: p10 ({p10}) > p50 ({p50})"
        assert p50 <= p90, f"Quantile crossing: p50 ({p50}) > p90 ({p90})"

def test_scenario_dynamic_perspectives():
    """Verify distinct queries produce dynamic tailored facets."""
    # Test 1: Pollution query
    res_pollution = analyze_hypothetical_scenario("what if delhi pollution increases by 100%")
    assert "dimensions" in res_pollution
    assert len(res_pollution["dimensions"]) >= 3
    for d in res_pollution["dimensions"]:
        assert "title" in d
        assert "impact_score" in d
        assert 0 <= d["impact_score"] <= 100
        assert "details" in d

    # Test 2: Tech query
    res_crypto = analyze_hypothetical_scenario("what if quantum computing breaks RSA encryption tomorrow")
    assert "dimensions" in res_crypto
    assert len(res_crypto["dimensions"]) >= 3
    # Different query yields different title and topic
    assert res_crypto["title"] != res_pollution["title"]


def test_api_endpoints():
    """Verify FastAPI health and scenario analysis endpoints."""
    client = TestClient(app)
    
    # 1. Health check
    h_res = client.get("/api/health")
    assert h_res.status_code == 200
    assert h_res.json()["status"] == "healthy"

    # 2. Scenario analysis
    a_res = client.post("/api/analyze", json={"query": "what if delhi pollution increases by 100%"})
    assert a_res.status_code == 200
    body = a_res.json()
    assert "scenario" in body
    assert "forecast" in body
    assert body["forecast"]["summary"]["shock_pct"] == 100.0

if __name__ == "__main__":
    test_timesfm_quantile_forecast()
    test_scenario_dynamic_perspectives()
    test_api_endpoints()
    print("All AskMeAnything tests passed successfully!")
