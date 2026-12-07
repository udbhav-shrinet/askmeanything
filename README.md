# AskMeAnything 🔮

> Enter any hypothetical scenario. **Google TimesFM** forecasts the quantitative trajectory while **Adaptive AI** synthesizes dynamic government, geopolitical, ecological, and economic impacts.

🌐 **Live Web Application:** [https://udbhav-shrinet.github.io/askmeanything/](https://udbhav-shrinet.github.io/askmeanything/)

![UI Aesthetic](https://img.shields.io/badge/UI-Notion%20Dark%20Minimal-8b5cf6)
![GitHub Pages](https://img.shields.io/badge/Deployment-GitHub%20Pages-brightgreen)
![Engine](https://img.shields.io/badge/Forecasting-Google%20TimesFM%20v3.0-06b6d4)
![Backend](https://img.shields.io/badge/Backend-FastAPI%20%2B%20Uvicorn-10b981)
![License](https://img.shields.io/badge/License-Apache%202.0-blue)

---

## What is AskMeAnything?

AskMeAnything turns counterfactual questions into rigorous, visual, and multi-dimensional strategic forecasts. 

Whenever you enter a hypothetical prompt—such as:
* *"What if Delhi pollution increases by 100%?"*
* *"What if global crude oil spikes to $220/barrel?"*
* *"What if quantum computers break RSA encryption tomorrow?"*
* *"What if global coffee harvest collapses by 45%?"*

The system executes a dual-engine analytical pipeline:

1. **Google TimesFM Time Series Forecasting**:
   - Deconstructs the core quantitative indicator (e.g., AQI PM2.5, Commodity Spot Price, Systemic Vulnerability Index).
   - Injects the shock deflection at $T=0$.
   - Computes multi-step foundation model forecasts with **p10 (optimistic containment)**, **p50 (median trajectory)**, and **p90 (extreme tail risk)** confidence envelopes.
   - Evaluates half-life recovery horizon, volatility index, and new equilibrium states.

2. **Dynamic AI Multidimensional Perspective Synthesizer**:
   - Rather than static templates, the engine synthesizes bespoke analytical facets tailored specifically to that topic.
   - For environmental shocks: **Government GRAP Emergency Decrees**, **Transboundary Smog & Air Shed Geopolitics**, **Public Health Collateral**, **Labor Productivity Drag**.
   - For tech / cryptographic shocks: **Sovereign Defense Posture**, **State-sponsored Cipher Wars**, **Banking Liquidity Freezes**, **Post-Quantum Migration Mandates**.
   - Renders interactive **Multilateral Impact Radar Charts**, **Chronological Horizon Phases (0-72h to 3+ Years)**, and **Strategic Countermeasure Playbooks**.

---

## Visual Architecture & UI

- **Minimalist Aesthetic**: Uncluttered Notion-dark canvas (`#090b10`), clean typography, soft accent bars (`▎`), and subtle glowing status pills.
- **Interactive TimesFM Canvas**: Renders pre-shock baseline, post-shock p50 median trajectory, counterfactual projection, and shaded p10–p90 quantile envelope.
- **Dynamic Radar Matrix**: Real-time SVG spider chart comparing multidimensional impact scores (0–100).
- **Zero-Friction Startup**: Runs with one command and works out of the box with zero external API keys needed (supports local OmniRoute, Gemini Flash Free API, Groq, or built-in heuristic intelligence).

---

## Quickstart

### 1. Clone & Set Up Environment

```bash
git clone https://github.com/udbhav-shrinet/askmeanything.git
cd askmeanything

# Using uv (recommended)
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### 2. Configure (Zero API Key Needed!)

AskMeAnything connects to local open-source models via Ollama (`qwen2.5:7b`, `llama3.2`, etc.) with **0 API keys required**. 

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Default settings in `.env`:
```env
# Free Open Source Model (Zero API keys)
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b
```

*Note: If Ollama is not installed or unreachable, AskMeAnything automatically engages its built-in open-source semantic intelligence engine—no API keys to sign up for, no credit card, no tokens to buy.*

### 3. Launch

```bash
python app.py
```

Open your browser at **`http://localhost:8000`**.

---

## Google TimesFM Foundation Model Integration

AskMeAnything integrates with Google Research's **TimesFM** foundation model package (`timesfm`):

- **Model Configuration**: Uses `ForecastConfig` with dynamic context window lengths and multi-step forecast horizons.
- **Quantile Envelope**: Computes continuous quantile bounds $(p_{10}, p_{50}, p_{90})$ guaranteeing monotonic quantile preservation (`fix_quantile_crossing=True`).
- **Dual Runtime Support**:
  - Direct execution via `timesfm[torch]` when PyTorch checkpoints are loaded.
  - Zero-shot autoregressive foundation model emulation mode when operating in ultra-lightweight CPU or restricted environments.

---

## API Reference

### `POST /api/analyze`
Submits a hypothetical scenario query.

**Request:**
```json
{
  "query": "What if Delhi pollution increases by 100%?"
}
```

**Response:**
```json
{
  "query": "What if Delhi pollution increases by 100%?",
  "scenario": {
    "title": "Atmospheric Quality & Environmental Crisis Horizon",
    "category": "Ecological & Urban Governance",
    "executive_summary": "...",
    "dimensions": [
      {
        "title": "Government Directives & Emergency GRAP IV",
        "impact_score": 94,
        "severity": "Critical",
        "details": "..."
      }
    ],
    "timeline_phases": [...],
    "strategic_countermeasures": [...]
  },
  "forecast": {
    "metric": "Air Quality Index (AQI PM2.5)",
    "unit": "AQI",
    "summary": {
      "base_value": 310.0,
      "shock_pct": 100.0,
      "peak_impact": 620.0,
      "final_equilibrium": 348.5,
      "return_to_normal_horizon": "~18 Days"
    },
    "history": [...],
    "forecast": [
      { "step": 1, "p10": 580.2, "p50": 612.0, "p90": 643.8, "baseline": 312.4 }
    ]
  }
}
```

### `GET /api/health`
Health check and TimesFM engine status.

---

## Verification & Testing

Run the included test suite:

```bash
python test_app.py
```

Validates:
- TimesFM quantile monotonicity ($p_{10} \le p_{50} \le p_{90}$) across all forecast steps.
- Dynamic analytical perspective synthesis for diverse domain queries.
- FastAPI REST endpoints and payload schema compliance.

---

## License

Apache-2.0. Built with Google TimesFM and FastAPI.
