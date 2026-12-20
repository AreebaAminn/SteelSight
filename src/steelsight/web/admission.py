"""Bound inspection work before accepting uploads, with no inference queue."""

import asyncio
import logging
from collections import deque
from math import ceil
from time import monotonic

from fastapi import HTTPException
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)


class PredictionAdmission:
    """Single active inspection and a bounded, process-wide sliding rate window.

    Methods run synchronously on the single server event loop. No client-supplied
    identity or forwarded address is trusted by this limiter.
    """

    def __init__(self, predictions_per_minute: int) -> None:
        self._rate = predictions_per_minute
        self._started: deque[float] = deque()
        self._active = False

    def acquire(self) -> None:
        now = monotonic()
        while self._started and now - self._started[0] >= 60:
            self._started.popleft()
        if self._active:
            raise HTTPException(429, "The detector is busy. Try again shortly.", headers={"Retry-After": "2"})
        if len(self._started) >= self._rate:
            retry = max(1, ceil(60 - (now - self._started[0])))
            raise HTTPException(429, "Inspection rate limit reached. Try again later.", headers={"Retry-After": str(retry)})
        self._active = True
        self._started.append(now)

    def release(self) -> None:
        self._active = False

    def finish_request(self, worker: asyncio.Task[object] | None) -> None:
        """Keep admission occupied even after a timeout until the worker exits."""
        if worker is not None and not worker.done():
            worker.add_done_callback(self._finish_worker)
        else:
            self.release()

    def _finish_worker(self, worker: asyncio.Task[object]) -> None:
        try:
            if not worker.cancelled() and worker.exception() is not None:
                logger.error("Inspection worker failed after the request ended")
        finally:
            self.release()


class InspectionBoundaryMiddleware:
    """Hold the admission slot through the complete ASGI response transmission."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["Cache-Control"] = "no-store"
                headers["X-Content-Type-Options"] = "nosniff"
            await send(message)

        try:
            await self.app(scope, receive, send_with_headers)
        finally:
            state = scope.get("state", {})
            admission = state.get("inspection_admission")
            if isinstance(admission, PredictionAdmission):
                admission.finish_request(state.get("inspection_worker"))
