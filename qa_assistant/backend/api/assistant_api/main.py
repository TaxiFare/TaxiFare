from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.api.assistant_api.core.logging import configure_logging
from backend.api.assistant_api.observability.http import instrument
from backend.api.assistant_api.observability.metrics import metrics
from backend.api.assistant_api.routes import (
    analyze,
    chat,
    documents,
    explain_test,
    full_pipeline,
    generate_test,
    history,
    monitoring,
    reviews,
    tickets,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    yield


app = FastAPI(
    title="Assistant API",
    description="API for interacting with the assistant",
    version="1.0.0",
    lifespan=lifespan,
)

instrument(app, metrics)

app.include_router(analyze.router, tags=["Legacy POC Features"])
app.include_router(generate_test.router, tags=["Legacy POC Features"])
app.include_router(explain_test.router, tags=["Legacy POC Features"])
app.include_router(full_pipeline.router, tags=["Legacy POC Features"])
app.include_router(chat.router, tags=["chat"])
app.include_router(history.router, tags=["history"])
app.include_router(tickets.router, tags=["tickets"])
app.include_router(reviews.router, tags=["reviews"])
app.include_router(documents.router, tags=["documents"])
app.include_router(monitoring.router, tags=["monitoring"])