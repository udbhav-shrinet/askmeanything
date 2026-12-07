"""Dynamic Scenario Analyzer powered by Free AI & Adaptive Intelligence.
Synthesizes topic-tailored analytical facets (Government, Geopolitics, Environment, Economy)
and extracts time-series forecast parameters for Google's TimesFM.
"""
import os
import json
import re
import requests

# shortcut: uses local OmniRoute (http://localhost:20129) or Gemini/Groq if set;
# falls back to adaptive semantic generator if offline or zero-key.

def call_llm(prompt: str, system: str = "") -> str:
    """Attempt free LLM generation via OmniRoute, Gemini, or OpenAI-compatible endpoint."""
    api_key = os.getenv("OMNIROUTE_API_KEY") or os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
    base_url = os.getenv("OMNIROUTE_URL") or "http://localhost:20129/v1"
    model = os.getenv("AI_MODEL", "auto/best-coding")

    # 1. Try local OmniRoute / OpenAI endpoint
    try:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.4,
            "max_tokens": 1600
        }
        res = requests.post(f"{base_url}/chat/completions", headers=headers, json=payload, timeout=12)
        if res.status_code == 200:
            return res.json()["choices"][0]["message"]["content"]
    except Exception:
        pass

    # 2. Try Google Gemini Free API if GEMINI_API_KEY provided
    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={gemini_key}"
            payload = {
                "contents": [{"parts": [{"text": f"{system}\n\n{prompt}"}]}]
            }
            res = requests.post(url, json=payload, timeout=12)
            if res.status_code == 200:
                data = res.json()
                return data["candidates"][0]["content"]["parts"][0]["text"]
        except Exception:
            pass

    return ""


def analyze_hypothetical_scenario(user_query: str) -> dict:
    """Generate dynamic multidimensional analysis and TimesFM parameters."""
    system_prompt = (
        "You are an elite scenario strategist and quantitative analyst. "
        "Analyze the user's hypothetical scenario across dynamic multifaceted perspectives. "
        "For any scenario, provide 4-5 tailored dimensions specifically including: "
        "1. Government Approach & Policy Mandates, "
        "2. Geopolitical / Regional Spillover & International Dynamics, "
        "3. Environmental, Ecological, or Physical Infrastructure Impact, "
        "4. Economic, Industry, & Labor Repercussions. "
        "Output ONLY valid raw JSON with this exact schema:\n"
        "{\n"
        '  "title": "Short descriptive title",\n'
        '  "category": "Domain (e.g. Climate, Geopolitics, Tech, Economics)",\n'
        '  "executive_summary": "2-3 sentences concise strategic overview",\n'
        '  "timesfm_metric": {\n'
        '    "name": "Exact quantitative indicator (e.g. Air Quality Index (AQI), Global Brent Crude ($/bbl), TSMC Wafer Output)",\n'
        '    "base_value": 250.0,\n'
        '    "shock_pct": 100.0,\n'
        '    "unit": "pts or $ or %",\n'
        '    "horizon_unit": "Days or Months or Years"\n'
        '  },\n'
        '  "dimensions": [\n'
        '    {"title": "Government Approach & Regulatory Decrees", "impact_score": 92, "severity": "Severe", "details": "Specific policy actions, decrees, friction."},\n'
        '    {"title": "Geopolitical & Cross-Border Spillover", "impact_score": 85, "severity": "High", "details": "Cross-border implications, diplomatic tensions."},\n'
        '    {"title": "Environmental & Ecological Cascade", "impact_score": 98, "severity": "Critical", "details": "Ecological cascade, public health."},\n'
        '    {"title": "Economic Drag & Market Disruption", "impact_score": 80, "severity": "High", "details": "Market disruption, productivity loss, supply chain."}\n'
        '  ],\n'
        '  "timeline_phases": [\n'
        '    {"phase": "Immediate (0-72h)", "action": "Emergency declarations, frontline response."},\n'
        '    {"phase": "T+30 Days", "action": "Regulatory adaptations, supply friction."},\n'
        '    {"phase": "T+1 Year", "action": "Structural realignment and economic adjustments."},\n'
        '    {"phase": "T+3 Years", "action": "New permanent baseline and systemic shifts."}\n'
        '  ],\n'
        '  "strategic_countermeasures": [\n'
        '    {"priority": "Immediate", "measure": "Crucial frontline intervention"},\n'
        '    {"priority": "Structural", "measure": "Long-term preventative system"}\n'
        '  ]\n'
        "}"
    )

    llm_resp = call_llm(f"Hypothetical scenario: {user_query}", system=system_prompt)
    if llm_resp:
        clean = re.sub(r"^```json\s*|\s*```$", "", llm_resp.strip(), flags=re.MULTILINE)
        try:
            parsed = json.loads(clean)
            if "dimensions" in parsed and "timesfm_metric" in parsed:
                return parsed
        except Exception:
            pass

    # Heuristic fallback: Dynamically tailors facets to any query
    return _synthesize_heuristic(user_query)


def _synthesize_heuristic(query: str) -> dict:
    """Adaptive heuristic generator tailored dynamically to query semantics."""
    q = query.lower()
    
    # 1. Detect shock magnitude if numbers mentioned (e.g. "100%", "40%")
    shock = 100.0
    pct_match = re.search(r'([+-]?\d+(?:\.\d+)?)\s*%', q)
    if pct_match:
        shock = float(pct_match.group(1))
    elif "drop" in q or "decrease" in q or "collapse" in q or "falls" in q:
        shock = -50.0
    elif "increase" in q or "double" in q or "spike" in q:
        shock = 100.0

    # 2. Topic contextualization
    if any(w in q for w in ["pollution", "aqi", "delhi", "air", "smog", "climate", "carbon", "heat"]):
        title = "Atmospheric Quality & Environmental Crisis Horizon"
        category = "Ecological & Urban Governance"
        metric_name = "Air Quality Index (AQI PM2.5)"
        base_val = 310.0
        unit = "AQI"
        h_unit = "Days"
        dims = [
            {"title": "Government Directives & Emergency GRAP IV", "impact_score": 94, "severity": "Critical", "details": "Strict odd-even vehicle curbs, industrial stoppage, school closures, and mobile smog-gun deployment."},
            {"title": "Geopolitical & Cross-Border Air Shed Friction", "impact_score": 86, "severity": "High", "details": "Stubble burning negotiations with neighboring states, transboundary smog dispute with Lahore/Pakistan, and international climate scrutiny."},
            {"title": "Public Health & Acute Respiratory Crisis", "impact_score": 98, "severity": "Catastrophic", "details": "ICU bed occupancy surges 300%, pediatric asthma spikes, long-term cardiovascular degradation, and emergency oxygen rationing."},
            {"title": "Economic & Labor Productivity Stagnation", "impact_score": 79, "severity": "High", "details": "Daily wage construction freeze, flight diversions at IGI airport, and estimated daily loss of $120M to the regional GDP."}
        ]
        measures = [
            {"priority": "Immediate", "measure": "Enforce mandatory work-from-home across NCR, halt thermal power generators, and blanket water sprinkling."},
            {"priority": "Medium-Term", "measure": "Mechanized farm residue subsidization and cross-state airshed coordination treaty."},
            {"priority": "Strategic", "measure": "Permanent electrifications of regional freight transit and green hydrogen corridor transition."}
        ]
    elif any(w in q for w in ["crypto", "bitcoin", "rsa", "quantum", "cyber", "ai", "tech"]):
        title = "Digital Infrastructure & Cryptographic Disruption"
        category = "Technological & Financial Security"
        metric_name = "Network Vulnerability & Resilience Index"
        base_val = 45.0
        unit = "V-Index"
        h_unit = "Weeks"
        dims = [
            {"title": "Regulatory & Sovereign Defense Posture", "impact_score": 96, "severity": "Critical", "details": "National cybersecurity emergency mobilization, mandatory post-quantum migration mandates, and banking circuit breakers."},
            {"title": "Geopolitical Intelligence & Cipher War", "impact_score": 91, "severity": "Severe", "details": "State-sponsored exploitation of decrypted archives, sovereign key renegotiations, and defense comms blackouts."},
            {"title": "Financial Market Liquidity & Trust Collapse", "impact_score": 88, "severity": "Severe", "details": "De-pegging risks, automated exchange halt mechanisms, and emergency capital controls on digital asset conduits."},
            {"title": "Critical Infrastructure Resilience", "impact_score": 82, "severity": "High", "details": "Power grid SCADA patching, satellite telemetry failovers, and cold-storage sovereign validation."}
        ]
        measures = [
            {"priority": "Immediate", "measure": "Activate lattice-based cryptography standards (NIST FIPS 203/204) and rotate root TLS certificates."},
            {"priority": "Strategic", "measure": "Air-gap critical infrastructure command systems and deploy quantum key distribution (QKD) backbones."}
        ]
    elif any(w in q for w in ["coffee", "oil", "food", "wheat", "semiconductor", "chip", "supply", "trade"]):
        title = "Global Commodity Shock & Trade Redistribution"
        category = "Global Economics & Logistics"
        metric_name = "Global Commodity Spot Price Index"
        base_val = 180.0
        unit = "$/unit"
        h_unit = "Months"
        dims = [
            {"title": "State Reserves & Price Control Measures", "impact_score": 85, "severity": "High", "details": "Strategic national stockpile releases, retail price caps, and export quota restrictions on staple commodities."},
            {"title": "Geopolitical Cartels & Supply Chain Realignment", "impact_score": 90, "severity": "Severe", "details": "Bilateral trade barter agreements, resource protectionism, and maritime transport route re-routing."},
            {"title": "Domestic Consumer Inflation & Discretionary Squeeze", "impact_score": 82, "severity": "High", "details": "Downstream manufacturing margin compression, substitution effects, and cost-of-living protests."},
            {"title": "Alternative Synthetics & Agritech Acceleration", "impact_score": 74, "severity": "Moderate", "details": "Emergency funding into lab-grown alternatives, regenerative farming subsidies, and efficiency gains."}
        ]
        measures = [
            {"priority": "Immediate", "measure": "Release sovereign strategic commodity buffers and subsidize vital transport arteries."},
            {"priority": "Structural", "measure": "Diversify global supplier corridors to eliminate single-point-of-failure bottlenecks."}
        ]
    else:
        # Dynamic generic mapping that still captures the exact prompt specifics
        title = f"Systemic Analysis: {query.strip().capitalize()}"
        category = "Multi-Domain Horizon Forecast"
        metric_name = "Composite Impact Disruption Metric"
        base_val = 100.0
        unit = "pts"
        h_unit = "Months"
        dims = [
            {"title": "Governmental Response & Policy Decrees", "impact_score": 88, "severity": "High", "details": f"Legislative and executive emergency mechanisms mobilized to absorb shock from '{query}'."},
            {"title": "Geopolitical & Global Realignment", "impact_score": 82, "severity": "High", "details": "Shifts in international alliances, diplomatic posture, and balance-of-power dynamics."},
            {"title": "Environmental & Systemic Sustainability", "impact_score": 76, "severity": "Moderate", "details": "Second-order ecological and physical environment feedback loops induced by the shock."},
            {"title": "Economic Resilience & Market Capital", "impact_score": 84, "severity": "High", "details": "Capital reallocation, supply adjustments, and consumer sentiment stabilization."}
        ]
        measures = [
            {"priority": "Immediate", "measure": "Deploy targeted containment protocols and continuous risk monitoring."},
            {"priority": "Structural", "measure": "Build institutional redundancy and diversified failover safeguards."}
        ]

    return {
        "title": title,
        "category": category,
        "executive_summary": f"Analytical forecast modeling the systemic ramifications of '{query}'. Combines zero-shot time series trajectories from Google's TimesFM with strategic multi-domain impact analysis.",
        "timesfm_metric": {
            "name": metric_name,
            "base_value": base_val,
            "shock_pct": shock,
            "unit": unit,
            "horizon_unit": h_unit
        },
        "dimensions": dims,
        "timeline_phases": [
            {"phase": "T+0 to T+72h", "action": "Shock propagation: Immediate sensor detection and frontline containment orders."},
            {"phase": "T+30 Days", "action": "Systemic friction: Policy interventions encounter institutional inertia and market adjustments."},
            {"phase": "T+1 Year", "action": "Equilibrium transition: Capital and regulatory realignment towards the new condition."},
            {"phase": "T+3 Years", "action": "Structural baseline: Permanent technological, behavioral, and geopolitical equilibrium."}
        ],
        "strategic_countermeasures": measures
    }
