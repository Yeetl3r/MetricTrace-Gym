"""
MetricTrace-Gym: FastAPI Application Factory
============================================
Implements the OpenEnv HTTP API with endpoints for:
  POST   /reset    - Start a new episode (optional seed for procedural reports)
  POST   /step     - Execute an action
  GET    /state    - Retrieve session state (ground_truth redacted while active unless METRICTRACE_EXPOSE_GROUND_TRUTH=1)
  DELETE /session  - Release a session from memory
  GET    /tasks    - List available tasks
  GET    /health   - Health check
"""

from __future__ import annotations

import logging
import os
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, Optional, Tuple

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, Field, ValidationError

try:
    from ..models import Action, Observation, State
    from .environment import ESGAuditEnvironment
except (ImportError, ValueError):
    from models import Action, Observation, State
    from server.environment import ESGAuditEnvironment

logger = logging.getLogger("esg_audit_gym")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)

DEFAULT_MAX_SESSIONS = int(os.getenv("MAX_SESSIONS", "256"))
DEFAULT_SESSION_TTL_SECONDS = float(os.getenv("SESSION_TTL_SECONDS", "1800"))

# ── Minimal HTML API Index ──────────────────────────────────────────────

LANDING_PAGE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MetricTrace-Gym API</title>
    <style>
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background: #0f172a;
            color: #e2e8f0;
            max-width: 760px;
            margin: 3rem auto;
            padding: 0 1.25rem;
            line-height: 1.6;
        }
        h1 { color: #f8fafc; margin-bottom: 0.5rem; }
        p { color: #94a3b8; }
        table {
            width: 100%;
            border-collapse: collapse;
            margin: 1.5rem 0;
            font-size: 0.95rem;
        }
        th, td {
            text-align: left;
            padding: 0.6rem 0.75rem;
            border-bottom: 1px solid #1e293b;
        }
        th { color: #cbd5e1; }
        code {
            background: #1e293b;
            padding: 0.15rem 0.4rem;
            border-radius: 4px;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.88rem;
        }
        a { color: #38bdf8; text-decoration: none; }
        a:hover { text-decoration: underline; }
    </style>
</head>
<body>
    <h1>MetricTrace-Gym</h1>
    <p>
        OpenEnv-compatible RL environment for synthetic corporate ESG auditing.
        Episodes run against either the deterministic 12-page default fixture or
        seeded procedurally generated sustainability reports with randomized metrics,
        units, page order, distractors, and greenwashing polarity.
    </p>
    <table>
        <thead>
            <tr><th>Endpoint</th><th>Method</th><th>Description</th></tr>
        </thead>
        <tbody>
            <tr><td><a href="/docs">/docs</a></td><td>GET</td><td>Interactive OpenAPI documentation</td></tr>
            <tr><td><a href="/health">/health</a></td><td>GET</td><td>Service liveness and active session count</td></tr>
            <tr><td><a href="/tasks">/tasks</a></td><td>GET</td><td>Available ESG audit tasks</td></tr>
            <tr><td><a href="/schema">/schema</a></td><td>GET</td><td>Pydantic JSON schemas for Action, Observation, and State</td></tr>
            <tr><td><a href="/metadata">/metadata</a></td><td>GET</td><td>Environment metadata</td></tr>
            <tr><td><code>/reset</code></td><td>POST</td><td>Start an episode (<code>task_id</code>, optional <code>seed</code>)</td></tr>
            <tr><td><code>/step</code></td><td>POST</td><td>Execute an <code>Action</code> and receive reward and observation</td></tr>
            <tr><td><code>/state</code></td><td>GET</td><td>Inspect current session state (<code>ground_truth</code> redacted until episode completes unless <code>METRICTRACE_EXPOSE_GROUND_TRUTH=1</code>)</td></tr>
            <tr><td><code>/session</code></td><td>DELETE</td><td>Evict the current <code>X-Session-Id</code> session</td></tr>
        </tbody>
    </table>
    <p>Pass a unique <code>X-Session-Id</code> header per client to isolate concurrent episodes.</p>
</body>
</html>
"""

# ── Request / Response Schemas ──────────────────────────────────────────


class ResetRequest(BaseModel):
    task_id: Optional[str] = Field(None, description="Task identifier to start.")
    seed: Optional[int] = Field(
        None,
        description="Optional integer RNG seed for procedural report generation.",
    )


class StepResponse(BaseModel):
    observation: Observation
    reward: float
    done: bool
    info: Dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    detail: str


class _SessionStore:
    """Bounded LRU + TTL store for isolated ESGAuditEnvironment sessions."""

    def __init__(
        self,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        ttl_seconds: float = DEFAULT_SESSION_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_sessions = max(1, max_sessions)
        self.ttl_seconds = max(0.0, ttl_seconds)
        self._clock = clock
        self._sessions: OrderedDict[str, Tuple[ESGAuditEnvironment, float]] = OrderedDict()

    def _evict_expired(self, now: float) -> None:
        if self.ttl_seconds <= 0:
            return
        expired = [
            sid
            for sid, (_, last_seen) in self._sessions.items()
            if (now - last_seen) > self.ttl_seconds
        ]
        for sid in expired:
            self._sessions.pop(sid, None)

    def get_or_create(self, session_id: str) -> ESGAuditEnvironment:
        now = self._clock()
        self._evict_expired(now)
        if session_id in self._sessions:
            env, _ = self._sessions[session_id]
            self._sessions.move_to_end(session_id)
            self._sessions[session_id] = (env, now)
            return env

        while len(self._sessions) >= self.max_sessions:
            self._sessions.popitem(last=False)

        env = ESGAuditEnvironment()
        self._sessions[session_id] = (env, now)
        return env

    def delete(self, session_id: str) -> bool:
        return self._sessions.pop(session_id, None) is not None

    def active_count(self) -> int:
        self._evict_expired(self._clock())
        return len(self._sessions)


# ── Application Factory ────────────────────────────────────────────────


def _should_expose_ground_truth(explicit: Optional[bool] = None) -> bool:
    """Return True if ground_truth should be exposed mid-episode over HTTP."""
    if explicit is not None:
        return explicit
    raw = os.getenv("METRICTRACE_EXPOSE_GROUND_TRUTH", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def create_app(
    max_sessions: int = DEFAULT_MAX_SESSIONS,
    session_ttl_seconds: float = DEFAULT_SESSION_TTL_SECONDS,
    clock: Callable[[], float] = time.monotonic,
    expose_ground_truth: Optional[bool] = None,
) -> FastAPI:
    """FastAPI application factory for MetricTrace-Gym."""

    app = FastAPI(
        title="MetricTrace-Gym",
        description=(
            "OpenEnv-compliant RL environment for ESG sustainability auditing. "
            "An AI agent navigates corporate ESG reports, extracts metrics, "
            "and validates them against CSRD/ISSB regulatory frameworks."
        ),
        version="1.1.0",
        swagger_ui_parameters={"defaultModelsExpandDepth": -1},
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    session_store = _SessionStore(
        max_sessions=max_sessions,
        ttl_seconds=session_ttl_seconds,
        clock=clock,
    )
    app.state.session_store = session_store

    def get_env(request: Request) -> ESGAuditEnvironment:
        session_id = request.headers.get("X-Session-Id", "default")
        return session_store.get_or_create(session_id)

    # ── Health ──
    @app.get("/health", tags=["system"])
    async def health() -> Dict[str, Any]:
        return {
            "status": "healthy",
            "environment": "esg_audit_gym",
            "active_sessions": session_store.active_count(),
            "max_sessions": session_store.max_sessions,
        }

    # ── Root / Web ──
    @app.get("/", include_in_schema=False)
    async def root() -> HTMLResponse:
        return HTMLResponse(content=LANDING_PAGE_HTML, status_code=200)

    @app.get("/web", include_in_schema=False)
    async def web_ui() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    # ── Metadata ──
    @app.get("/metadata", tags=["system"])
    async def metadata() -> Dict[str, str]:
        return {
            "name": "MetricTrace-Gym",
            "description": "OpenEnv-compliant RL environment for ESG sustainability auditing.",
        }

    # ── Schema ──
    @app.get("/schema", tags=["system"])
    async def get_schema() -> Dict[str, Any]:
        return {
            "action": Action.model_json_schema(),
            "observation": Observation.model_json_schema(),
            "state": State.model_json_schema(),
        }

    # ── List Tasks ──
    @app.get("/tasks", tags=["environment"])
    async def list_tasks() -> list:
        return ESGAuditEnvironment.list_tasks()

    # ── Reset ──
    @app.post("/reset", response_model=Observation, tags=["environment"])
    async def reset(
        payload: Optional[ResetRequest] = None,
        env: ESGAuditEnvironment = Depends(get_env),
    ) -> Observation:
        try:
            target_task = payload.task_id if payload and payload.task_id else "easy_water_consumption"
            target_seed = payload.seed if payload else None
            obs = env.reset(task_id=target_task, seed=target_seed)
            logger.info(
                "Episode reset | task=%s seed=%s difficulty=%s",
                target_task,
                target_seed,
                obs.task_difficulty,
            )
            return obs
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            logger.exception("Reset error: %s", exc)
            raise HTTPException(status_code=500, detail="Internal Server Error: Execution Failed")

    # ── Step ──
    @app.post("/step", response_model=StepResponse, tags=["environment"])
    async def step(
        action: Action,
        env: ESGAuditEnvironment = Depends(get_env),
    ) -> StepResponse:
        try:
            obs, reward, done, info = env.step(action)
            logger.info(
                "step=%d action=%s reward=%.3f done=%s score=%.3f",
                info.get("step", 0),
                action.action_type.value,
                reward,
                done,
                info.get("score", 0.0),
            )
            return StepResponse(
                observation=obs,
                reward=reward,
                done=done,
                info=info,
            )
        except ValidationError as exc:
            logger.warning("Malformed action: %s", exc)
            raise HTTPException(
                status_code=422,
                detail=f"Malformed action arguments: {exc.error_count()} validation error(s). {str(exc)}",
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            logger.exception("Step error: %s", exc)
            raise HTTPException(status_code=500, detail="Internal Server Error: Execution Failed")

    # ── State ──
    @app.get("/state", response_model=State, tags=["environment"])
    async def get_state(env: ESGAuditEnvironment = Depends(get_env)) -> State:
        try:
            state = env.state()
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        if not state.done and not _should_expose_ground_truth(expose_ground_truth):
            state.task_config.ground_truth = None
        return state

    # ── Session Cleanup ──
    @app.delete("/session", tags=["environment"])
    async def delete_session(request: Request) -> Dict[str, Any]:
        session_id = request.headers.get("X-Session-Id", "default")
        deleted = session_store.delete(session_id)
        return {"deleted": deleted, "session_id": session_id}

    return app


# ── Entrypoint for `uvicorn server.app:app` ─────────────────────────────
app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
