"""River public price lookup, with the checked-in snapshot as fallback."""

import requests

from . import config

PUBLIC_PRICING_URL = "https://console.river.ai/api/public/pricing"


def fetch_prices(timeout=10):
    """Return {model: {"input": x, "output": y}} from River's public pricing API."""
    r = requests.get(PUBLIC_PRICING_URL, timeout=timeout)
    r.raise_for_status()
    rows = r.json().get("inference", [])
    return {row["model"]: {"input": row["input"], "output": row["output"]} for row in rows}


def current_prices(timeout=10):
    """Live prices when available, otherwise the checked-in snapshot."""
    try:
        live = fetch_prices(timeout)
    except Exception:
        return dict(config.PRICES)
    merged = dict(config.PRICES)
    merged.update(live)
    return merged
