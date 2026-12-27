"""One place for calls to the free web services the field planner uses, with timeouts and friendly errors."""
from __future__ import annotations

import requests

from agrismart import __version__
from agrismart.logging_setup import get_logger

log = get_logger(__name__)
USER_AGENT = f"AgriSmartAI/{__version__} (farm advice app)"


class ServiceError(RuntimeError):
    """A web service couldn't be reached or answered badly. str(error) is safe to show users."""


def get_json(url: str, params=None, *, service: str, timeout: float = 20):
    """GET a JSON document. `params` may be a dict or a list of (key, value) pairs (for repeated keys)."""
    try:
        response = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT})
    except requests.Timeout as e:
        log.warning("%s timed out: %s", service, e)
        raise ServiceError(f"The {service} took too long to answer. Try again in a minute.") from e
    except requests.RequestException as e:
        log.warning("%s unreachable: %s", service, e)
        raise ServiceError(f"Couldn't reach the {service}. Check the internet connection and try again.") from e
    if response.status_code == 429:
        raise ServiceError(f"The {service} is busy right now. Wait a minute and try again.")
    if response.status_code >= 400:
        log.warning("%s returned HTTP %s: %s", service, response.status_code, response.text[:300])
        raise ServiceError(f"The {service} isn't working right now (error {response.status_code}). Try again later.")
    try:
        return response.json()
    except ValueError as e:
        raise ServiceError(f"The {service} sent an answer the app couldn't read. Try again later.") from e
