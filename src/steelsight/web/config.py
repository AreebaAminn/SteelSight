"""Environment-only configuration for the local and hosted inspection service."""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from urllib.parse import urlsplit

LOCAL_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173")


def _list(value: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(item.strip() for item in value.split(",") if item.strip()))


def _positive_number(value: str, name: str, maximum: float) -> float:
    try:
        number = float(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive finite number") from error
    if not isfinite(number) or not 0 < number <= maximum:
        raise ValueError(f"{name} must be positive and at most {maximum:g}")
    return number


def _origins(value: str, production: bool) -> tuple[str, ...]:
    origins = _list(value)
    for origin in origins:
        parsed = urlsplit(origin)
        if (
            parsed.scheme not in (("https",) if production else ("http", "https"))
            or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or parsed.path or parsed.query or parsed.fragment
            or "*" in origin or any(char.isspace() for char in origin)
            or parsed.netloc.endswith(":")
        ):
            raise ValueError("STEELSIGHT_ALLOWED_ORIGINS must list exact origins (HTTPS in production)")
        # Accessing the port also rejects invalid/out-of-range port values.
        _ = parsed.port
    return origins


@dataclass(frozen=True)
class WebSettings:
    root: Path
    device: str
    production: bool
    allowed_origins: tuple[str, ...]
    allowed_hosts: tuple[str, ...]
    predictions_per_minute: int
    upload_timeout_seconds: float
    prediction_timeout_seconds: float

    @classmethod
    def from_environment(cls, environment: Mapping[str, str] | None = None) -> "WebSettings":
        env = os.environ if environment is None else environment
        mode = env.get("STEELSIGHT_ENV", "development")
        if mode not in {"development", "production"}:
            raise ValueError("STEELSIGHT_ENV must be development or production")
        production = mode == "production"
        device = env.get("STEELSIGHT_DEVICE", "auto")
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("STEELSIGHT_DEVICE must be auto, cpu or cuda")
        origins = _origins(
            env.get("STEELSIGHT_ALLOWED_ORIGINS", "" if production else ",".join(LOCAL_ORIGINS)),
            production,
        )
        hosts = _list(env.get("STEELSIGHT_ALLOWED_HOSTS", "localhost,127.0.0.1" if production else ""))
        if (production and not hosts) or any(
            not all(char.isalnum() or char in ".-" for char in host) for host in hosts
        ):
            raise ValueError("STEELSIGHT_ALLOWED_HOSTS must list explicit hostnames without ports")
        rate = _positive_number(
            env.get("STEELSIGHT_PREDICTIONS_PER_MINUTE", "12" if production else "60"),
            "STEELSIGHT_PREDICTIONS_PER_MINUTE", 600,
        )
        if not rate.is_integer():
            raise ValueError("STEELSIGHT_PREDICTIONS_PER_MINUTE must be an integer")
        return cls(
            root=Path(env.get("STEELSIGHT_ROOT", str(Path.cwd()))),
            device=device, production=production, allowed_origins=origins, allowed_hosts=hosts,
            predictions_per_minute=int(rate),
            upload_timeout_seconds=_positive_number(
                env.get("STEELSIGHT_UPLOAD_TIMEOUT_SECONDS", "20"), "STEELSIGHT_UPLOAD_TIMEOUT_SECONDS", 120,
            ),
            prediction_timeout_seconds=_positive_number(
                env.get("STEELSIGHT_PREDICTION_TIMEOUT_SECONDS", "60"), "STEELSIGHT_PREDICTION_TIMEOUT_SECONDS", 300,
            ),
        )
