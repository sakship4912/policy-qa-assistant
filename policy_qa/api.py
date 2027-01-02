"""FastAPI service.

Run:  uvicorn policy_qa.api:app --reload
"""

from __future__ import annotations

import logging
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

from .assistant import AllProvidersFailed, Assistant, build_assistant
from .config import Settings
from .schemas import AskRequest, AskResponse, ErrorResponse
from .security import RateLimit

log = logging.getLogger(__name__)
_RID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

SAFE_ERROR = (
    "Sorry, the assistant could not answer right now. Please try again in a minute."
)


BUSY = "Too many questions right now. Please try again in a minute."
MAX_BODY_BYTES = 10_000


def create_app(assistant: Assistant | None = None, rate_limit: RateLimit | None = None) -> FastAPI:
    limiter = rate_limit or RateLimit(Settings().max_questions_per_minute)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.assistant = assistant or build_assistant()
        yield

    app = FastAPI(title="Policy Q&A Assistant", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        incoming = request.headers.get("x-request-id", "")
        rid = incoming if _RID.match(incoming) else uuid.uuid4().hex[:12]
        request.state.request_id = rid
        size = request.headers.get("content-length", "")
        if request.method == "POST" and not (size.isdigit() and int(size) <= MAX_BODY_BYTES):
            response = JSONResponse(
                status_code=413, content={"request_id": rid, "error": "Request is too large."}
            )
        else:
            response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/health")
    def health(request: Request) -> dict:
        a: Assistant = request.app.state.assistant
        chunks = a.retriever.count()
        return {
            "status": "ok" if chunks > 0 else "degraded",
            "indexed_chunks": chunks,
            "providers": [f"{p.name}:{p.model}" for p in a.providers],
        }

    @app.post(
        "/ask", response_model=AskResponse,
        responses={429: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    )
    def ask(body: AskRequest, request: Request):
        # sync def: FastAPI runs it in a thread pool, so blocking LLM calls are fine
        rid = request.state.request_id
        if not limiter.allow():
            return JSONResponse(
                status_code=429, content={"request_id": rid, "error": BUSY},
                headers={"Retry-After": "60"},
            )
        try:
            return request.app.state.assistant.ask(body.question, request_id=rid)
        except AllProvidersFailed:
            return JSONResponse(
                status_code=503, content={"request_id": rid, "error": SAFE_ERROR}
            )
        except Exception:
            log.exception("request %s failed", rid)
            return JSONResponse(
                status_code=500, content={"request_id": rid, "error": SAFE_ERROR}
            )

    return app


def __getattr__(name: str):
    # `uvicorn policy_qa.api:app` builds the real app lazily, so importing this
    # module in tests never needs an API key.
    if name == "app":
        return create_app()
    raise AttributeError(name)
