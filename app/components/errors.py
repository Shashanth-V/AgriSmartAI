"""Run a page section so that any unexpected error becomes a friendly message, never a crash."""
from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from agrismart.logging_setup import get_logger

log = get_logger("app")


def safe_section(name: str, render: Callable[[], None]) -> None:
    try:
        render()
    except Exception:
        log.exception("Unhandled error in %s", name)
        st.error("Something went wrong here. Try again, or close and restart the app. "
                 "If it keeps happening, the details are in logs/agrismart.log.")
