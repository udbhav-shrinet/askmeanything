"""Assert-based test suite for AskMeAnything.
Verifies TimesFM quantile forecasting, physical bounds, dynamic domain ontology,
and multi-domain API responses (crypto, stock, rain, crime, pollution).
"""
from forecast_engine import TimesFMForecastEngine
from scenario_ai import analyze_hypothetical_scenario
from fastapi.testclient import TestClient
from app import app

def test_timesfm_quantile_and_bounds():
    """Verify TimesFM forecast engine generates valid quantiles and enforces physical saturation caps."""
    engine = TimesFMForecastEngine(context_len=20, horizon=24)
    
    # 1. Pollution with +1000% shock must NOT exceed 999 max
    res_aqi = engine.forecast_scenario(
        base_val=310.0,
        shock_pct=1000.0,
        metric_name="Delhi AQI",
        unit="AQI",
        horizon_unit="Days",
        decay_type="dissipative",
        min_val=10.0,
        max_val=999.0
    )
    assert res_aqi["summary"]["peak_impact"] <= 999.0, f"AQI peak exceeded 999: {res_aqi['summary']['peak_impact']}"
    assert res_aqi["summary"]["final_equilibrium"] < 600.0, f"Dissipative decay failed to revert toward baseline: {res_aqi['summary']['final_equilibrium']}"
    
    for step in res_aqi["forecast"]:
        assert step["p10"] <= step["p50"] <= step["p90"]
        assert step["p90"] <= 999.0
        assert step["p10"] >= 10.0

def test_multi_domain_dynamic_ontology():
    """Verify diverse inputs produce authentic domain-specific statistics, units, and analogs."""
    # 1. Crypto domain
    c_res = analyze_hypothetical_scenario("What if Bitcoin drops by 50%?")
    assert "Bitcoin" in c_res["timesfm_metric"]["name"] or "BTC" in c_res["timesfm_metric"]["unit"]
    assert any("liquidation" in d["title"].lower() or "de-peg" in d["title"].lower() for d in c_res["dimensions"])
    assert any("luna" in a["name"].lower() or "ftx" in a["name"].lower() for a in c_res.get("analogs", []))

    # 2. Stocks domain
    s_res = analyze_hypothetical_scenario("What if S&P 500 crashes by 25%?")
    assert "S&P" in s_res["timesfm_metric"]["name"] or "pts" in s_res["timesfm_metric"]["unit"]
    assert any("repo" in d["title"].lower() or "credit" in d["title"].lower() or "vix" in d["title"].lower() for d in s_res["dimensions"])
    assert any("black monday" in a["name"].lower() or "circuit breaker" in a["name"].lower() for a in s_res.get("analogs", []))

    # 3. Rain / Weather domain
    r_res = analyze_hypothetical_scenario("What if Mumbai rainfall increases by 200%?")
    assert "Precipitation" in r_res["timesfm_metric"]["name"] or "mm" in r_res["timesfm_metric"]["unit"]
    assert r_res["timesfm_metric"]["decay_type"] == "dissipative"
    assert any("sluice" in d["title"].lower() or "evacuation" in d["title"].lower() or "drainage" in d["title"].lower() for d in r_res["dimensions"])
    assert any("mumbai" in a["name"].lower() or "flood" in a["name"].lower() for a in r_res.get("analogs", []))

    # 4. Crime domain
    cr_res = analyze_hypothetical_scenario("What if violent crime rate spikes by 100%?")
    assert "Crime" in cr_res["timesfm_metric"]["name"] or "100k" in cr_res["timesfm_metric"]["unit"]
    assert any("curfew" in d["title"].lower() or "patrol" in d["title"].lower() for d in cr_res["dimensions"])
    assert any("riots" in a["name"].lower() or "los angeles" in a["name"].lower() or "compstat" in a["name"].lower() for a in cr_res.get("analogs", []))

def test_api_endpoints():
    """Verify FastAPI endpoint responses across multiple domains."""
    client = TestClient(app)
    
    # 1. Health check
    h_res = client.get("/api/health")
    assert h_res.status_code == 200
    assert h_res.json()["status"] == "healthy"

    # 2. Crypto scenario
    res = client.post("/api/analyze", json={"query": "What if Bitcoin drops by 50%?"})
    assert res.status_code == 200
    body = res.json()
    assert "scenario" in body
    assert "forecast" in body
    assert body["forecast"]["unit"] == "$/BTC"

if __name__ == "__main__":
    test_timesfm_quantile_and_bounds()
    test_multi_domain_dynamic_ontology()
    test_api_endpoints()
    print("All multi-domain AskMeAnything tests passed successfully!")
