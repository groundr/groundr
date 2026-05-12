"""
RNP API — AI Reliability & Arbitration Platform.

Core Product Endpoints:
  POST /validate/              Validate AI outputs → risk assessment
  POST /validate/query         Send a question → arbitrated answer
  GET  /validate/health        Provider status

Analytics Endpoints:
  GET  /analytics/disagreements  Model disagreement history
  GET  /analytics/summary        Aggregate analytics

Engine Endpoints:
  POST /agents                 Register an agent
  POST /assertions             Submit an assertion
  POST /negotiate              Trigger negotiation
  GET  /conflicts              List detected conflicts
"""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect, Request, Depends
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

# Ensure imports work when running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.schemas import (
    Assertion,
    Evidence,
    EvidenceVerificationTier,
    NegotiationResult,
    NegotiationStrategy,
    SharedReality,
)
from src.rnp_core import Agent, NegotiationEngine

from api.database import (
    create_tables,
    get_db,
    load_all_agents,
    save_agent,
    save_assertion,
    save_conflict,
    save_result,
    update_agent_reputation,
    update_model_registry,
    SessionLocal,
)
from api.auth import router as auth_router, get_current_user


# ---------------------------------------------------------------------------
# App Lifecycle — Load persisted state on startup
# ---------------------------------------------------------------------------

engine = NegotiationEngine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database and load persisted agents on startup."""
    create_tables()

    # Restore agents from database
    db = SessionLocal()
    try:
        # Seed Model Registry if empty
        from api.database import ModelRegistryRecord
        if db.query(ModelRegistryRecord).count() == 0:
            update_model_registry(db, "openai", "gpt-4o-mini")
            update_model_registry(db, "anthropic", "claude-3-5-haiku-latest")
            update_model_registry(db, "google", "gemini-2.0-flash")
            update_model_registry(db, "xai", "grok-2-1212")
            update_model_registry(db, "groq", "llama-3.3-70b-versatile")
            update_model_registry(db, "deepseek", "deepseek-chat")

        saved_agents = load_all_agents(db)
        for data in saved_agents:
            agent = Agent(
                agent_id=data["agent_id"],
                name=data["name"],
                expertise=data["expertise"],
                reputation=data["reputation"],
            )
            agent._wins = data.get("wins", 0)
            agent._losses = data.get("losses", 0)
            engine.register_agent(agent)
    finally:
        db.close()

    yield  # App runs here

    # Persist final reputation state on shutdown
    db = SessionLocal()
    try:
        for agent in engine.agents.values():
            update_agent_reputation(db, agent.agent_id, agent.reputation, agent._wins, agent._losses)
    finally:
        db.close()


app = FastAPI(
    title="RNP — AI Reliability & Arbitration API",
    description=(
        "An AI output validation service that answers: "
        "'Can I safely show this AI output to my users?' "
        "Features multi-model arbitration, risk assessment, confidence scoring, "
        "disagreement mapping, and agent reputation tracking."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Setup Web Frontend
templates = Jinja2Templates(directory="web/templates")
app.mount("/static", StaticFiles(directory="web/static"), name="static")


@app.get("/", response_class=HTMLResponse, tags=["Web"])
async def read_root(request: Request, user=Depends(get_current_user)):
    """Groundr Landing Page."""
    return templates.TemplateResponse(request, "index.html", {"user": user})


@app.get("/robots.txt", include_in_schema=False)
async def robots_txt():
    """Serve robots.txt from root."""
    from fastapi.responses import FileResponse
    return FileResponse("web/static/robots.txt")


@app.get("/sitemap.xml", include_in_schema=False)
async def sitemap_xml():
    """Serve sitemap.xml from root."""
    from fastapi.responses import FileResponse
    return FileResponse("web/static/sitemap.xml")


@app.get("/google2b84d61a2c9a74a3.html", include_in_schema=False)
async def google_verification():
    """Serve Google verification file from root."""
    from fastapi.responses import FileResponse
    return FileResponse("web/static/google2b84d61a2c9a74a3.html")


@app.get("/signup", response_class=HTMLResponse, tags=["Web"])
async def signup_page(request: Request):
    """User Signup Page."""
    return templates.TemplateResponse(request, "signup.html")


@app.get("/login", response_class=HTMLResponse, tags=["Web"])
async def login_page(request: Request):
    """User Login Page."""
    return templates.TemplateResponse(request, "login.html")


@app.get("/verify-email", response_class=HTMLResponse, tags=["Web"])
async def verify_email_page(request: Request):
    """Email OTP Verification Page."""
    return templates.TemplateResponse(request, "verify_email.html")


@app.get("/dashboard", response_class=HTMLResponse, tags=["Web"])
async def dashboard_page(request: Request, user=Depends(get_current_user), db=Depends(get_db)):
    """User Personal Dashboard."""
    if not user:
        return RedirectResponse(url="/login")
    
    # Fetch user's API keys
    from api.database import ApiKeyRecord, ValidationLog
    api_keys = db.query(ApiKeyRecord).filter(ApiKeyRecord.user_id == user.id).all()
    
    # Fetch recent validations
    recent_validations = db.query(ValidationLog).filter(
        ValidationLog.user_id == user.id
    ).order_by(ValidationLog.timestamp.desc()).limit(10).all()
    
    return templates.TemplateResponse(
        request,
        "dashboard.html",
        {
            "user": user,
            "api_keys": api_keys,
            "recent_validations": recent_validations,
        },
    )


@app.get("/analytics", response_class=HTMLResponse, tags=["Web"])
async def read_analytics(request: Request, user=Depends(get_current_user)):
    """Disagreement Map Dashboard."""
    return templates.TemplateResponse(request, "analytics.html", {"user": user})


@app.get("/documentation", response_class=HTMLResponse, tags=["Web"])
async def read_docs(request: Request, user=Depends(get_current_user)):
    """Human-readable Documentation."""
    return templates.TemplateResponse(request, "docs.html", {"user": user})


@app.get("/verify-demo", response_class=HTMLResponse, tags=["Web"])
async def verify_demo_page(request: Request, user=Depends(get_current_user)):
    """Interactive Verify v1 demo (vanilla JS)."""
    return templates.TemplateResponse(request, "verify_demo.html", {"user": user})


@app.get("/generate-demo", response_class=HTMLResponse, tags=["Web"])
async def generate_demo_page(request: Request, user=Depends(get_current_user)):
    """Interactive Generate demo (vanilla JS)."""
    return templates.TemplateResponse(request, "generate_demo.html", {"user": user})


# Mount product routers
from api.validate import router as validate_router
from api.analytics import router as analytics_router
from api.v1_verify import router as v1_verify_router
from api.generate import router as generate_router

# Survival Plan routers
from api.reliability import router as reliability_router
from api.intelligence import router as intelligence_router
from api.agent_verify import router as agent_verify_router
from api.compliance import router as compliance_router
from api.webhooks import router as webhooks_router

app.include_router(auth_router)
app.include_router(validate_router)
app.include_router(analytics_router)
app.include_router(v1_verify_router)
app.include_router(generate_router)

# Survival Plan routers
app.include_router(reliability_router)
app.include_router(intelligence_router)
app.include_router(agent_verify_router)
app.include_router(compliance_router)
app.include_router(webhooks_router)


# ---------------------------------------------------------------------------
# Survival Plan Web Pages
# ---------------------------------------------------------------------------

@app.get("/reliability", response_class=HTMLResponse, tags=["Web"])
async def reliability_page(request: Request, user=Depends(get_current_user)):
    """Public Model Reliability Dashboard."""
    return templates.TemplateResponse(request, "reliability.html", {"user": user})


@app.get("/enterprise", response_class=HTMLResponse, tags=["Web"])
async def enterprise_page(request: Request, user=Depends(get_current_user)):
    """Enterprise Trust Infrastructure landing page."""
    return templates.TemplateResponse(request, "enterprise.html", {"user": user})


# ---------------------------------------------------------------------------
# WebSocket Connection Manager
# ---------------------------------------------------------------------------

class ConnectionManager:
    """Manages active WebSocket connections for real-time updates."""

    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        """Send a JSON message to all connected clients."""
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                pass  # Client may have disconnected


ws_manager = ConnectionManager()


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------

class AgentCreate(BaseModel):
    agent_id: str
    name: str
    expertise: dict[str, float] = Field(default_factory=dict)


class AssertionCreate(BaseModel):
    agent_id: str
    domain: str
    claim: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: list[Evidence] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    valid_until: Optional[str] = Field(
        default=None,
        description="ISO 8601 datetime string for claim expiry (e.g. '2026-02-23T12:00:00Z')"
    )


class NegotiateRequest(BaseModel):
    strategy: Optional[NegotiationStrategy] = None


class NegotiateResponse(BaseModel):
    results: list[NegotiationResult]
    total_conflicts: int
    total_assertions: int


class HealthResponse(BaseModel):
    status: str
    version: str
    agents: int
    assertions: int
    conflicts: int
    features: list[str]


class AgentReputationResponse(BaseModel):
    agent_id: str
    name: str
    reputation: float
    wins: int
    losses: int
    win_rate: float
    expertise: dict[str, float]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/status", response_model=HealthResponse, tags=["System"])
async def system_status():
    """Health check and system overview."""
    return HealthResponse(
        status="operational",
        version="1.0.0",
        agents=len(engine.agents),
        assertions=len(engine.all_assertions),
        conflicts=len(engine.conflicts),
        features=[
            "semantic_conflict_detection",
            "temporal_decay",
            "evidence_verification_tiers",
            "majority_vote",
            "agent_reputation",
            "group_negotiation",
            "websocket_streaming",
            "database_persistence",
        ],
    )


@app.post("/agents", tags=["Agents"])
async def register_agent(payload: AgentCreate):
    """Register a new agent with the negotiation engine."""
    if payload.agent_id in engine.agents:
        raise HTTPException(status_code=409, detail=f"Agent '{payload.agent_id}' already registered.")
    agent = Agent(
        agent_id=payload.agent_id,
        name=payload.name,
        expertise=payload.expertise,
    )
    engine.register_agent(agent)

    # Persist to database
    db = SessionLocal()
    try:
        save_agent(db, payload.agent_id, payload.name, payload.expertise)
    finally:
        db.close()

    await ws_manager.broadcast({
        "event": "agent_registered",
        "agent_id": payload.agent_id,
        "name": payload.name,
    })
    return {"message": f"Agent '{payload.name}' registered.", "agent_id": payload.agent_id}


@app.get("/agents", tags=["Agents"])
async def list_agents():
    """List all registered agents with reputation info."""
    return [
        {
            "agent_id": a.agent_id,
            "name": a.name,
            "expertise": a.expertise,
            "reputation": round(a.reputation, 4),
            "wins": a._wins,
            "losses": a._losses,
            "active_assertions": len(a.assertions),
        }
        for a in engine.agents.values()
    ]


@app.get("/agents/{agent_id}/reputation", response_model=AgentReputationResponse, tags=["Agents"])
async def get_agent_reputation(agent_id: str):
    """Get detailed reputation information for an agent."""
    agent = engine.agents.get(agent_id)
    if agent is None:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found.")
    return AgentReputationResponse(
        agent_id=agent.agent_id,
        name=agent.name,
        reputation=round(agent.reputation, 4),
        wins=agent._wins,
        losses=agent._losses,
        win_rate=round(agent.win_rate, 4),
        expertise=agent.expertise,
    )


@app.delete("/agents/{agent_id}", tags=["Agents"])
async def delete_agent(agent_id: str):
    """Remove an agent from the engine."""
    if agent_id not in engine.agents:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found.")
    del engine.agents[agent_id]
    return {"message": f"Agent '{agent_id}' removed."}


@app.post("/assertions", response_model=Assertion, tags=["Assertions"])
async def submit_assertion(payload: AssertionCreate):
    """Submit an assertion from a registered agent."""
    agent = engine.agents.get(payload.agent_id)
    if agent is None:
        raise HTTPException(status_code=404, detail=f"Agent '{payload.agent_id}' not found. Register first.")

    # Parse valid_until if provided
    valid_until = None
    if payload.valid_until:
        from datetime import datetime, timezone
        try:
            valid_until = datetime.fromisoformat(payload.valid_until.replace("Z", "+00:00"))
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid valid_until format. Use ISO 8601.")

    assertion = agent.make_assertion(
        domain=payload.domain,
        claim=payload.claim,
        confidence=payload.confidence,
        evidence=payload.evidence,
        tags=payload.tags,
        valid_until=valid_until,
    )
    engine.submit_assertion(assertion)

    # Persist to database
    db = SessionLocal()
    try:
        save_assertion(db, assertion)
    finally:
        db.close()

    await ws_manager.broadcast({
        "event": "assertion_submitted",
        "assertion_id": assertion.id,
        "agent_id": payload.agent_id,
        "domain": payload.domain,
        "claim": payload.claim,
    })
    return assertion


@app.get("/assertions", tags=["Assertions"])
async def list_assertions(
    domain: Optional[str] = Query(None, description="Filter by domain"),
    agent_id: Optional[str] = Query(None, description="Filter by agent"),
):
    """List all submitted assertions, optionally filtered."""
    results = engine.all_assertions
    if domain:
        results = [a for a in results if a.domain == domain]
    if agent_id:
        results = [a for a in results if a.agent_id == agent_id]
    return results


@app.post("/negotiate", response_model=NegotiateResponse, tags=["Negotiation"])
async def negotiate(payload: NegotiateRequest = NegotiateRequest()):
    """
    Trigger the full negotiation pipeline: detect conflicts & resolve.

    Supports all strategies including MAJORITY_VOTE for group negotiation.
    Results are persisted to the database and broadcast via WebSocket.
    """
    if not engine.all_assertions:
        raise HTTPException(status_code=400, detail="No assertions to negotiate.")

    results = engine.negotiate(strategy=payload.strategy)

    # Persist results to database
    db = SessionLocal()
    try:
        for conflict in engine.conflicts:
            save_conflict(db, conflict)
        for result in results:
            save_result(db, result)
        # Update all agent reputations
        for agent in engine.agents.values():
            update_agent_reputation(db, agent.agent_id, agent.reputation, agent._wins, agent._losses)
        # Update assertion statuses
        for assertion in engine.all_assertions:
            save_assertion(db, assertion)
    finally:
        db.close()

    # Broadcast results via WebSocket
    await ws_manager.broadcast({
        "event": "negotiation_complete",
        "total_conflicts": len(engine.conflicts),
        "total_assertions": len(engine.all_assertions),
        "results": [
            {
                "winning_assertion_id": r.winning_assertion_id,
                "merged_claim": r.merged_claim,
                "strategy": r.strategy_used.value,
                "confidence": r.resulting_confidence,
            }
            for r in results
        ],
    })

    return NegotiateResponse(
        results=results,
        total_conflicts=len(engine.conflicts),
        total_assertions=len(engine.all_assertions),
    )


@app.get("/conflicts", tags=["Negotiation"])
async def list_conflicts():
    """List all detected conflicts with semantic similarity scores."""
    return engine.conflicts


@app.get("/shared-reality", response_model=list[SharedReality], tags=["Shared Reality"])
async def get_shared_reality():
    """Retrieve the current shared reality state across all domains."""
    return engine.build_shared_reality()


@app.get("/shared-reality/{domain}", response_model=list[SharedReality], tags=["Shared Reality"])
async def get_shared_reality_by_domain(domain: str):
    """Retrieve the shared reality for a specific domain."""
    realities = engine.build_shared_reality(domain=domain)
    if not realities:
        raise HTTPException(status_code=404, detail=f"No shared reality for domain '{domain}'.")
    return realities


# ---------------------------------------------------------------------------
# WebSocket Endpoint
# ---------------------------------------------------------------------------

@app.websocket("/ws/negotiate")
async def websocket_negotiate(websocket: WebSocket):
    """
    WebSocket endpoint for real-time negotiation streaming.

    Clients receive broadcasts for:
      - agent_registered
      - assertion_submitted
      - negotiation_complete

    Clients can send commands:
      {"action": "negotiate", "strategy": "bayesian_update"}
      {"action": "status"}
    """
    await ws_manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            try:
                message = json.loads(data)
                action = message.get("action", "")

                if action == "status":
                    await websocket.send_json({
                        "event": "status",
                        "agents": len(engine.agents),
                        "assertions": len(engine.all_assertions),
                        "conflicts": len(engine.conflicts),
                    })

                elif action == "negotiate":
                    strategy_str = message.get("strategy")
                    strategy = NegotiationStrategy(strategy_str) if strategy_str else None

                    if not engine.all_assertions:
                        await websocket.send_json({
                            "event": "error",
                            "detail": "No assertions to negotiate.",
                        })
                        continue

                    results = engine.negotiate(strategy=strategy)

                    # Persist
                    db = SessionLocal()
                    try:
                        for conflict in engine.conflicts:
                            save_conflict(db, conflict)
                        for result in results:
                            save_result(db, result)
                        for agent in engine.agents.values():
                            update_agent_reputation(
                                db, agent.agent_id, agent.reputation,
                                agent._wins, agent._losses,
                            )
                    finally:
                        db.close()

                    await ws_manager.broadcast({
                        "event": "negotiation_complete",
                        "total_conflicts": len(engine.conflicts),
                        "results_count": len(results),
                    })

                else:
                    await websocket.send_json({
                        "event": "error",
                        "detail": f"Unknown action: '{action}'",
                    })

            except json.JSONDecodeError:
                await websocket.send_json({"event": "error", "detail": "Invalid JSON."})

    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
