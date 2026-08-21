"""ASGI entrypoint.

Builds the FastAPI application and mounts the API router. Run with
``uvicorn app.main:app``.

On startup the Vaastu knowledge base is loaded and validated. That load is
deliberately fatal: if a rule file is malformed the process refuses to serve
rather than scoring plans against a KB it could not fully read. Gaps that have
been *acknowledged* -- placeholder entries awaiting expert input -- are not
fatal; they are listed in the log so it is obvious what is still missing.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.config import get_settings
from app.kb.vaastu_loader import get_vaastu_kb, log_coverage_report

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Validate the knowledge base before the first request is served."""
    kb = get_vaastu_kb()
    logger.info("Loaded Vaastu knowledge base from %s", kb.root)
    log_coverage_report(kb)
    yield


def create_app() -> FastAPI:
    """Application factory."""
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    application = FastAPI(
        title="Floor-plan Generation API",
        version="0.1.0",
        description=(
            "LLM parses requirements only; all geometry and scoring is "
            "deterministic Python."
        ),
        lifespan=lifespan,
    )
    application.state.settings = settings
    application.include_router(router)
    return application


app = create_app()
