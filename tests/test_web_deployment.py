"""Synthetic-only tests for hosted configuration and bounded request handling."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from unittest import IsolatedAsyncioTestCase, SkipTest, TestCase
from unittest.mock import Mock, patch

try:
    from fastapi import HTTPException
    from fastapi.testclient import TestClient
    from starlette.types import Message, Receive, Scope, Send
    from test_web import ROOT, FixedDetector, image_bytes

    from steelsight.detection.frozen_release import load_frozen_specification
    from steelsight.web.admission import (
        InspectionBoundaryMiddleware,
        PredictionAdmission,
    )
    from steelsight.web.app import create_app
    from steelsight.web.config import LOCAL_ORIGINS, WebSettings
    from steelsight.web.predictor import InspectionService, model_information
except ModuleNotFoundError as error:
    if error.name not in {"fastapi", "starlette", "httpx", "torch", "torchvision", "numpy", "pydantic"}:
        raise
    raise SkipTest("Deployment tests require the detection and web-test extras") from error


class ConfigurationTests(TestCase):
    def test_local_defaults_and_production_allowlist(self) -> None:
        local = WebSettings.from_environment({})
        self.assertEqual(local.allowed_origins, LOCAL_ORIGINS)
        self.assertFalse(local.production)
        production = WebSettings.from_environment({"STEELSIGHT_ENV": "production"})
        self.assertEqual(production.allowed_origins, ())
        self.assertEqual(production.allowed_hosts, ("localhost", "127.0.0.1"))
        self.assertEqual(production.predictions_per_minute, 12)

    def test_invalid_security_settings_fail_closed(self) -> None:
        for name, value in (
            ("STEELSIGHT_ENV", "invalid"), ("STEELSIGHT_DEVICE", "invalid"),
            ("STEELSIGHT_ALLOWED_ORIGINS", "*"), ("STEELSIGHT_ALLOWED_ORIGINS", "http://example.com"),
            ("STEELSIGHT_ALLOWED_ORIGINS", "https://example.com/path"),
            ("STEELSIGHT_ALLOWED_ORIGINS", "https://user:pass@example.com"),
            ("STEELSIGHT_ALLOWED_HOSTS", "*"), ("STEELSIGHT_ALLOWED_HOSTS", ""),
            ("STEELSIGHT_PREDICTIONS_PER_MINUTE", "0"), ("STEELSIGHT_PREDICTIONS_PER_MINUTE", "1.5"),
            ("STEELSIGHT_UPLOAD_TIMEOUT_SECONDS", "nan"), ("STEELSIGHT_PREDICTION_TIMEOUT_SECONDS", "-1"),
        ):
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                WebSettings.from_environment({"STEELSIGHT_ENV": "production", name: value})


class DeploymentTests(TestCase):
    def setUp(self) -> None:
        spec, _ = load_frozen_specification(ROOT / "docs/release-candidate.json")
        self.detector = FixedDetector().eval()
        self.service = InspectionService(self.detector, "cpu", model_information(spec))
        self.settings = WebSettings.from_environment({})

    def test_production_health_readiness_cors_and_response_headers(self) -> None:
        config = WebSettings.from_environment({
            "STEELSIGHT_ENV": "production", "STEELSIGHT_ALLOWED_HOSTS": "api.example.com",
            "STEELSIGHT_ALLOWED_ORIGINS": "https://ui.example.com",
        })
        with TestClient(create_app(lambda: self.service, settings=config), base_url="https://api.example.com") as client:
            self.assertEqual(client.get("/api/live").json(), {"status": "alive"})
            ready = client.get("/api/ready")
            self.assertEqual(ready.status_code, 200)
            self.assertEqual(ready.headers["cache-control"], "no-store")
            self.assertEqual(ready.headers["x-content-type-options"], "nosniff")
            self.assertEqual(client.get("/docs").status_code, 404)
            self.assertEqual(client.get("/openapi.json").status_code, 404)
            self.assertEqual(client.get("/api/health", headers={"Host": "bad.example.com"}).status_code, 400)
            for origin, allowed in (("https://ui.example.com", True), ("https://evil.example.com", False)):
                response = client.options("/api/predict", headers={
                    "Origin": origin, "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "Content-Type",
                })
                self.assertEqual(response.headers.get("access-control-allow-origin") == origin, allowed)

    def test_failed_model_is_live_but_not_ready(self) -> None:
        factory = Mock(side_effect=FileNotFoundError("private/path/best.pt"))
        with self.assertLogs("steelsight.web.app", "ERROR"), TestClient(create_app(factory, settings=self.settings)) as client:
            self.assertEqual(client.get("/api/live").status_code, 200)
            readiness = client.get("/api/ready")
            self.assertEqual(readiness.status_code, 503)
            self.assertNotIn("private/path", readiness.text)
            self.assertEqual(client.post("/api/predict", content=image_bytes()).status_code, 503)

    def test_rate_limit_rejects_work_before_reading_upload(self) -> None:
        config = replace(self.settings, predictions_per_minute=1)
        with TestClient(create_app(lambda: self.service, settings=config)) as client:
            self.assertEqual(client.post("/api/predict", content=image_bytes()).status_code, 200)
            with patch("steelsight.web.app.read_upload") as read:
                response = client.post("/api/predict", content=image_bytes())
                self.assertEqual(response.status_code, 429)
                self.assertGreater(int(response.headers["retry-after"]), 0)
                read.assert_not_called()
            self.assertEqual(self.detector.calls, 1)
        limiter = PredictionAdmission(1)
        with patch("steelsight.web.admission.monotonic", side_effect=[0., 61.]):
            limiter.acquire()
            limiter.release()
            limiter.acquire()  # The first request has aged out of the rate window.
            limiter.release()

    def test_upload_timeout_releases_slot(self) -> None:
        config = replace(self.settings, upload_timeout_seconds=0.02)

        async def stalled_upload(*_args: object) -> bytes:
            await asyncio.sleep(5)
            return b""

        with TestClient(create_app(lambda: self.service, settings=config)) as client:
            with patch("steelsight.web.app.read_upload", side_effect=stalled_upload):
                self.assertEqual(client.post("/api/predict", content=image_bytes()).status_code, 408)
            self.assertEqual(self.detector.calls, 0)
            self.assertEqual(client.post("/api/predict", content=image_bytes()).status_code, 200)

    def test_busy_and_timeout_keep_slot_until_worker_finishes(self) -> None:
        config = replace(self.settings, prediction_timeout_seconds=0.15)
        started, unblock, released = Event(), Event(), Event()
        original = self.service.predict
        application = create_app(lambda: self.service, settings=config)

        def slow_prediction(data: bytes) -> object:
            started.set()
            if not unblock.wait(5):
                raise RuntimeError("Fixture worker timed out")
            return original(data)

        with (
            TestClient(application) as client,
            ThreadPoolExecutor(max_workers=1) as pool,
            patch.object(self.service, "predict", side_effect=slow_prediction),
        ):
            admission = application.state.admission
            original_release = admission.release

            def release() -> None:
                original_release()
                released.set()

            with patch.object(admission, "release", side_effect=release):
                future = pool.submit(client.post, "/api/predict", content=image_bytes())
                try:
                    self.assertTrue(started.wait(3))
                    self.assertEqual(client.post("/api/predict", content=image_bytes()).status_code, 429)
                    self.assertEqual(future.result(3).status_code, 504)
                    self.assertFalse(released.is_set())
                    self.assertEqual(client.post("/api/predict", content=image_bytes()).status_code, 429)
                finally:
                    unblock.set()
                self.assertTrue(released.wait(3))
                self.assertEqual(client.post("/api/predict", content=image_bytes()).status_code, 200)


class ResponseTransmissionTests(IsolatedAsyncioTestCase):
    async def test_admission_remains_occupied_while_response_is_sending(self) -> None:
        admission = PredictionAdmission(60)
        sending, resume = asyncio.Event(), asyncio.Event()

        async def application(scope: Scope, receive: Receive, send: Send) -> None:
            admission.acquire()
            scope.setdefault("state", {})["inspection_admission"] = admission
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"synthetic response"})

        async def receive() -> Message:
            return {"type": "http.request", "body": b""}

        async def slow_send(message: Message) -> None:
            if message["type"] == "http.response.body":
                sending.set()
                await resume.wait()

        work = asyncio.create_task(InspectionBoundaryMiddleware(application)({"type": "http"}, receive, slow_send))
        try:
            await asyncio.wait_for(sending.wait(), timeout=2)
            with self.assertRaises(HTTPException) as raised:
                admission.acquire()
            self.assertEqual(raised.exception.status_code, 429)
        finally:
            resume.set()
            await work
        admission.acquire()
        admission.release()
