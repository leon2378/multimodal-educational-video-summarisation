"""App factory. Run with `uvicorn lecture_api.main:create_app --factory`."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

from lecture_api.auth import TokenVerifier
from lecture_api.routes import courses, health, lectures, me, processing, qa, results, search
from lecture_core import telemetry
from lecture_core.db import create_engine, create_sessionmaker
from lecture_core.settings import Settings
from lecture_core.storage import ObjectStorage
from lecture_llm.models import LLMConfigError, make_model
from lecture_llm.qa import AnswerLLM, QAPrompts
from lecture_llm.settings import LLMSettings
from lecture_llm.telemetry import instrument_agents
from lecture_rag.services import SearchServices

logger = logging.getLogger(__name__)


def create_answerer() -> AnswerLLM | None:
    """The Q&A model, or None without one configured: the rest of the API still works."""
    llm_settings = LLMSettings()
    try:
        model = make_model(llm_settings)
    except LLMConfigError as error:
        logger.warning("Q&A is off: %s", error)
        return None
    return AnswerLLM(model, QAPrompts.load(llm_settings.qa_prompts_dir))


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    observed = telemetry.setup("lecture-api", settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = create_engine(settings)
        if observed.enabled:
            telemetry.trace_queries(engine.sync_engine)
        app.state.sessionmaker = create_sessionmaker(engine)
        app.state.storage = ObjectStorage(settings)
        app.state.temporal = None
        app.state.temporal_lock = asyncio.Lock()
        search_services = SearchServices.from_settings(settings)
        app.state.searcher = search_services.searcher()
        app.state.answerer = create_answerer()
        if settings.preload_bm25:
            # Use the searcher's own encoder. No Qdrant, query cache or GPU calls.
            try:
                await asyncio.to_thread(search_services.sparse.embed_query, "lecture")
            except Exception:
                # A transient download failure should not disable the rest of the API.
                logger.warning("Could not preload BM25. The next sparse search will retry.")
        recovery = asyncio.create_task(processing.reconcile_runs(app.state))
        try:
            yield
        finally:
            recovery.cancel()
            await asyncio.gather(recovery, return_exceptions=True)
            search_services.close()
            await engine.dispose()
            observed.shutdown()

    app = FastAPI(title="Lecture Summariser API", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    # Sign-in is on when an issuer is configured (lecture_api.auth); off, one local user.
    app.state.verifier = TokenVerifier(settings) if settings.auth_issuer else None
    if app.state.verifier is None:
        logger.warning("Sign-in is off (no AUTH_ISSUER): every request is the local user.")
    app.state.traced = observed.enabled
    if observed.enabled:
        # No spans for health checks, or for each chunk of a streamed response.
        FastAPIInstrumentor.instrument_app(
            app, excluded_urls="healthz,readyz", exclude_spans=["receive", "send"]
        )
        HTTPXClientInstrumentor().instrument()
        instrument_agents()
    # The web app calls the API straight from the browser, including the progress stream, with
    # the session token in Authorization. Retry-After says when a quota allows more.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["Content-Type", "Authorization"],
        expose_headers=["Retry-After"],
    )
    app.include_router(health.router)
    app.include_router(courses.router, prefix="/v1")
    app.include_router(lectures.router, prefix="/v1")
    app.include_router(processing.router, prefix="/v1")
    app.include_router(results.router, prefix="/v1")
    app.include_router(search.router, prefix="/v1")
    app.include_router(qa.router, prefix="/v1")
    app.include_router(me.router, prefix="/v1")
    return app
