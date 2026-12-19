"""FastAPI entry point for the local SteelSight inspection dashboard."""

import logging
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import cast

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from steelsight.web.images import MAX_UPLOAD_BYTES, UploadError
from steelsight.web.predictor import InspectionService, ModelUnavailable, load_service
from steelsight.web.schemas import HealthResponse, ModelInfo, PredictionResponse

logger = logging.getLogger(__name__)


async def read_upload(request: Request) -> bytes:
    """Enforce the body limit while streaming, including chunked uploads."""
    content_type = request.headers.get("content-type", "application/octet-stream").split(";", 1)[0].strip().lower()
    if content_type not in {"image/jpeg", "image/png", "application/octet-stream"}:
        raise UploadError("Send a JPEG or PNG image as the request body.", 415)
    length = request.headers.get("content-length")
    if length is not None:
        try:
            size = int(length)
        except ValueError as error:
            raise UploadError("Invalid upload length.") from error
        if size < 0:
            raise UploadError("Invalid upload length.")
        if size > MAX_UPLOAD_BYTES:
            raise UploadError("Image exceeds the 10 MiB upload limit.", 413)
    data = bytearray()
    try:
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_UPLOAD_BYTES:
                raise UploadError("Image exceeds the 10 MiB upload limit.", 413)
            data.extend(chunk)
    except ClientDisconnect as error:
        raise UploadError("Upload was interrupted.") from error
    return bytes(data)


def create_app(service_factory: Callable[[], InspectionService] | None = None) -> FastAPI:
    """Build an app whose lifespan loads the model once per server process."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.service = None
        application.state.model_error = None
        try:
            if service_factory is None:
                root = Path(os.environ.get("STEELSIGHT_ROOT", str(Path.cwd())))
                mode = os.environ.get("STEELSIGHT_DEVICE", "auto")
                application.state.service = await run_in_threadpool(load_service, root, mode)
            else:
                application.state.service = await run_in_threadpool(service_factory)
        except ModelUnavailable as error:
            application.state.model_error = str(error)
            logger.exception("The requested inspection device is unavailable")
        except FileNotFoundError:
            application.state.model_error = "Frozen model files are missing. Check the local installation."
            logger.exception("Frozen model artifact unavailable")
        except Exception:
            application.state.model_error = "Model initialization failed. Check the local backend log."
            logger.exception("Frozen model initialization failed")
        yield
        application.state.service = None

    app = FastAPI(title="SteelSight inspection API", version="1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["GET", "POST"], allow_headers=["Content-Type"],
    )

    def require_model(request: Request) -> InspectionService:
        service = cast(InspectionService | None, request.app.state.service)
        if service is None:
            raise HTTPException(status_code=503, detail=request.app.state.model_error or "Model is unavailable.")
        return service

    @app.get("/api/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        service = request.app.state.service
        if service is None:
            return HealthResponse(status="unavailable", message=request.app.state.model_error)
        return HealthResponse(status="ready", device=service.device)

    @app.get("/api/model", response_model=ModelInfo)
    async def model(request: Request) -> ModelInfo:
        return require_model(request).info

    @app.post("/api/predict", response_model=PredictionResponse)
    async def predict(request: Request) -> PredictionResponse:
        service = require_model(request)
        try:
            data = await read_upload(request)
            return await run_in_threadpool(service.predict, data)
        except UploadError as error:
            raise HTTPException(status_code=error.status_code, detail=str(error)) from error
        except Exception as error:
            logger.exception("Inspection request failed")
            raise HTTPException(500, "Inspection failed. Try another image or check the local backend.") from error

    return app


app = create_app()
