# Groundr (RNP) — AI Trust Infrastructure & Arbitration

Groundr (Reality Negotiation Protocol) is a decentralized arbitration framework designed to verify AI-generated claims in real-time. It redefines truth as evolutionary agreement grounded in external evidence, moving beyond simple model consensus to combat "consensus hallucinations."

## 🚀 Core Features

- **Verify v1 API**: A production-grade endpoint (`/v1/verify`) that provides structured trust verdicts, recommended actions (`SHOW`, `BLOCK`, `HUMAN_REVIEW`), and detailed failure mode analysis.
- **Multi-Provider Research**: Intelligent evidence collection that prioritizes **Brave Search (LLM Context)** with a seamless fallback to **SerpAPI (Google Search)** to ensure 99.9% research uptime.
- **Analytics Dashboard**: Real-time observability of AI reliability, including Interception Rate, False-Safe Rate, and a Live Event Stream via WebSockets.
- **Data Moat**: A proprietary dataset of model disagreements and failures, allowing for continuous refinement of domain-specific trust policies.
- **SROM Atomization**: Proprietary logic that breaks complex model outputs into verifiable "Subject-Relation-Object" atoms for granular fact-checking.

## 🛠️ Tech Stack

- **Backend**: FastAPI (Python 3.12+)
- **Database**: SQLAlchemy (SQLite for production-edge, PostgreSQL compatible)
- **Research**: Brave Search API, SerpAPI (Google)
- **Infrastructure**: Nginx (Reverse Proxy with WebSocket support), Systemd
- **Frontend**: Vanilla JavaScript + Tailwind CSS (Responsive Dashboard)

## 📦 Quick Start

### 1. Prerequisites
- Python 3.12+
- Docker & Docker Compose (optional)

### 2. Environment Setup
Copy the example environment file and fill in your API keys:
```bash
cp .env.example .env
```
Key requirements:
- `BRAVE_SEARCH_API_KEY`
- `SERPAPI_KEY` (for fallback)
- `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` (for arbitration)

### 3. Local Deployment
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn api.main:app --reload
```

## 🔌 API Reference (Verify v1)

### Verify Model Output
`POST /v1/verify`
```json
{
  "query": "Who won the 2024 Super Bowl?",
  "domain": "general",
  "mode": "balanced",
  "outputs": [
    {
      "model": "gpt-4o",
      "claim": "The Kansas City Chiefs won Super Bowl LVIII.",
      "confidence": 0.95
    }
  ]
}
```

### Record User Action (KPI Feedback)
`POST /v1/verify/{run_id}/override`
Used to track if the host application followed or ignored the Groundr recommendation. This powers the "Override Rate" KPI.

## 📊 Observability
- **Analytics**: `https://groundrai.com/analytics`
- **Demo Dashboard**: `https://groundrai.com/verify-demo`
- **Health**: `https://groundrai.com/v1/health`

## ⚖️ License
Proprietary. © 2026 Groundr AI.
