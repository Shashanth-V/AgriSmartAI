"""Logging: readable console output plus a rotating file in logs/agrismart.log."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from agrismart.config import LOGS_DIR, get_settings

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_configured = False


def setup_logging() -> None:
    global _configured
    if _configured:
        return
    root = logging.getLogger("agrismart")
    root.setLevel(get_settings().log_level if get_settings().log_level in logging._nameToLevel else "INFO")
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(console)
    try:
        LOGS_DIR.mkdir(exist_ok=True)
        file_handler = RotatingFileHandler(
            LOGS_DIR / "agrismart.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(file_handler)
    except OSError:
        root.warning("Could not open logs/agrismart.log; logging to console only")
    root.propagate = False
    _configured = True


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name if name.startswith("agrismart") else f"agrismart.{name}")
