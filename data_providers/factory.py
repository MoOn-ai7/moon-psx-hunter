"""Factory for selecting PSX data provider without silently substituting simulated data."""

from __future__ import annotations

import logging
from typing import Tuple

from config import ScannerConfig
from .base import MarketDataProvider
from .psx_dps_provider import PSXDPSProvider
from .sample_provider import SamplePSXProvider

logger = logging.getLogger("psx_hunter.factory")


def get_data_provider(
    config: ScannerConfig,
    requested_mode: str | None = None,
) -> Tuple[MarketDataProvider, str]:
    """Return (provider, status_note).

    - `sample`: explicitly returns SamplePSXProvider.
    - `live_dps`: ALWAYS returns PSXDPSProvider (NEVER substitutes sample data silently).
    - `auto`: probes live PSX API first; falls back to SamplePSXProvider ONLY with an explicit warning note.
    """
    mode = (requested_mode or config.data_mode).lower().strip()
    if mode == "sample":
        return SamplePSXProvider(include_intraday=True), "Sample Simulation Mode explicitly selected (NOT live PSX data)."

    if mode == "live_dps":
        return PSXDPSProvider(config), "Live PSX Official Feed selected (no simulated fallback)."

    dps = PSXDPSProvider(config)
    try:
        health = dps.session.get(f"{config.psxdata_api_url}/health", timeout=5)
        health.raise_for_status()
        quotes = dps.get_market_watch()
        if quotes:
            return dps, f"Live PSX Feed connected ({len(quotes)} raw symbols retrieved)."
    except Exception as exc:
        logger.warning("Auto mode: live PSX feed unreachable (%s); switching to Sample Simulation Mode.", exc)
        return (
            SamplePSXProvider(include_intraday=True),
            f"Live PSX feed unreachable ({type(exc).__name__}). Running Sample Simulation Mode (NOT live data).",
        )

    return (
        SamplePSXProvider(include_intraday=True),
        "Live PSX feed returned empty response. Running Sample Simulation Mode (NOT live data).",
    )
