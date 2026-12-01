"""Project constants."""

from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:  # secrets live in .env (git-ignored), never in code
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:  # python-dotenv is only needed for step 1 (fetch_prices.py)
    pass

TZ = "Europe/Oslo"
BRUSSELS_TZ = "Europe/Brussels"  # time zone used by the ENTSO-E API

PRICE_COL = "price_EUR_per_kWh"
TIMESTAMP_COL = "timestamp"

# Display rate (18 Sep 2026). Models train on EUR/kWh; NOK is for display only.
EUR_TO_NOK = 10.83

# ENTSO-E API token (free from https://transparency.entsoe.eu/), read from .env.
# Used by fetch_prices.py only.
ENTSOE_TOKEN = os.environ.get("ENTSOE_TOKEN", "")

# entsoe-py client settings. Its defaults (no timeout, 3 tries 60 s apart) let one stalled
# request hang for good and stack up with the scripts' own retries. A request that has not
# answered after ENTSOE_TIMEOUT seconds fails and the scripts' own retry loop takes over.
ENTSOE_CLIENT_KWARGS = {"timeout": 60, "retry_count": 2, "retry_delay": 10}

# Bidding zones the pipeline can forecast. Everything zone-specific lives here: which
# ENTSO-E series fetch_entsoe_exog.py downloads, which Open-Meteo groups fetch_openmeteo.py
# downloads (see GROUPS there), and the Frost station for --weather. The zone's own price
# is never an exog neighbour price (it is the target).
ZONES: dict[str, dict] = {
    "NO_1": {
        "label": "NO1",
        "name": "Eastern Norway (Oslo)",
        "wind_zones": ["DE_LU", "DK_1", "DK_2", "SE_3"],
        "price_zones": ["NO_2", "SE_3", "DK_1", "DE_LU"],
        "load_zones": ["NO_1"],
        "nwp_groups": ["nwp_wind_DE", "nwp_wind_DK", "nwp_wind_SE3", "nwp_solar_DE", "nwp_temp_NO1"],
        "frost_station": "SN18700",  # Oslo Blindern
    },
    "NO_2": {
        "label": "NO2",
        "name": "Southern Norway (Kristiansand)",
        "wind_zones": ["DE_LU", "DK_1", "DK_2", "SE_3"],
        # Interconnected neighbours: NO1, NO5, DK1 (Skagerrak), DE (NordLink), NL (NorNed).
        "price_zones": ["NO_1", "NO_5", "DK_1", "DE_LU", "NL"],
        "load_zones": ["NO_2"],
        "nwp_groups": ["nwp_wind_DE", "nwp_wind_DK", "nwp_wind_SE3", "nwp_solar_DE", "nwp_temp_NO2"],
        "frost_station": "SN39040",  # Kristiansand Kjevik
    },
}
DEFAULT_ZONE = "NO_1"


def zone_config(zone: str) -> dict:
    """Settings for one bidding zone (KeyError with the known zones if missing)."""
    if zone not in ZONES:
        raise KeyError(f"Unknown zone {zone!r}; configured zones: {', '.join(ZONES)}")
    return ZONES[zone]


# MET Norway Frost API (https://frost.met.no/), read from .env.
# Used by fetch_weather.py.
FROST_CLIENT_ID = os.environ.get("FROST_CLIENT_ID", "")


def redact(text: object) -> str:
    """Error text with API secrets masked, safe to print or log.

    entsoe-py puts the token in the request URL (securityToken=...), and HTTP
    errors quote that URL, so any exception message can carry it.
    """
    import re

    s = re.sub(r"(securityToken=)[^&\s)]+", r"\1***", str(text))
    for secret in (ENTSOE_TOKEN, FROST_CLIENT_ID):
        if secret.strip():
            s = s.replace(secret.strip(), "***")
    return s


def repo_path(value: str | Path) -> Path:
    """Path relative to the repository root."""
    p = Path(value)
    return p if p.is_absolute() else ROOT / p
