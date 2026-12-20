"""FastAPI entry point for the local SteelSight inspection dashboard."""

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from time import perf_counter
from typing import cast

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import ClientDisconnect

from steelsight.web.admission import InspectionBoundaryMiddleware, PredictionAdmission
from steelsight.web.config import WebSettings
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


def create_app(
    service_factory: Callable[[], InspectionService] | None = None, *, settings: WebSettings | None = None,
) -> FastAPI:
    """Build an app whose lifespan loads the model once per server process."""
    config = settings if settings is not None else WebSettings.from_environment()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.service = None
        application.state.model_error = None
        application.state.admission = PredictionAdmission(config.predictions_per_minute)
        started = perf_counter()
        logger.info("Initializing frozen inspection model (device=%s)", config.device)
        try:
            if service_factory is None:
                application.state.service = await run_in_threadpool(load_service, config.root, config.device)
            else:
                application.state.service = await run_in_threadpool(service_factory)
            logger.info("Frozen inspection model ready after %.2f seconds (%s)", perf_counter() - started,
                        application.state.service.device)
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

    app = FastAPI(
        title="SteelSight inspection API", version="1.0", lifespan=lifespan,
        docs_url=None if config.production else "/docs",
        redoc_url=None if config.production else "/redoc",
        openapi_url=None if config.production else "/openapi.json",
    )
    if config.allowed_hosts:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(config.allowed_hosts))
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(config.allowed_origins),
        allow_methods=["GET", "POST"], allow_headers=["Content-Type"],
    )

    app.add_middleware(InspectionBoundaryMiddleware)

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

    @app.get("/api/live")
    async def live() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/api/ready", response_model=HealthResponse)
    async def ready(request: Request, response: Response) -> HealthResponse:
        status = await health(request)
        if status.status != "ready":
            response.status_code = 503
        return status

    @app.get("/api/model", response_model=ModelInfo)
    async def model(request: Request) -> ModelInfo:
        return require_model(request).info

    @app.post("/api/predict", response_model=PredictionResponse)
    async def predict(request: Request) -> PredictionResponse:
        service = require_model(request)
        admission = cast(PredictionAdmission, request.app.state.admission)
        admission.acquire()
        request.state.inspection_admission = admission

        try:
            try:
                async with asyncio.timeout(config.upload_timeout_seconds):
                    data = await read_upload(request)
            except TimeoutError as error:
                raise HTTPException(408, "Image upload timed out.") from error
            work = asyncio.create_task(run_in_threadpool(service.predict, data))
            request.state.inspection_worker = work
            try:
                async with asyncio.timeout(config.prediction_timeout_seconds):
                    return await asyncio.shield(work)
            except TimeoutError as error:
                raise HTTPException(504, "Inspection timed out. Try again later.") from error
        except UploadError as error:
            raise HTTPException(status_code=error.status_code, detail=str(error)) from error
        except HTTPException:
            raise
        except Exception as error:
            logger.exception("Inspection request failed")
            raise HTTPException(500, "Inspection failed. Try another image or check the local backend.") from error

    return app


app = create_app()
