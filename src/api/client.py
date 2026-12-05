
import json
import os
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError


API_BASE_URL = os.getenv(
    "EDGEOPS_API_URL",
    "http://host.docker.internal:8000"
)


def api_get(endpoint, params=None):
    """Send GET requests to the EdgeOps AI API."""

    url = f"{API_BASE_URL}{endpoint}"

    if params:
        query = "&".join(
            f"{key}={value}" for key, value in params.items()
        )
        url = f"{url}?{query}"

    request = Request(url, method="GET")

    try:
        with urlopen(request, timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))

    except HTTPError as error:
        raise RuntimeError(
            f"API returned HTTP {error.code}"
        ) from error

    except URLError as error:
        raise RuntimeError(
            f"Could not connect to EdgeOps API: {error.reason}"
        ) from error


def api_health():
    """Check whether the API is operational."""
    return api_get("/health")


def get_machines():
    return api_get("/machines")


def get_readings(limit=100):
    return api_get("/readings", {"limit": limit})


def get_alerts(limit=100):
    return api_get("/alerts", {"limit": limit})


def get_risk_history(limit=100):
    return api_get("/risk-history", {"limit": limit})
