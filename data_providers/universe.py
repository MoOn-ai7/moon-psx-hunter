"""Canonical PSX stock universe, sector classification, instrument verification, and liquidity filter."""

from __future__ import annotations

import logging
import math
import re
from typing import Iterable

from config import ScannerConfig
from models import InstrumentType, StockQuote

logger = logging.getLogger("psx_hunter.universe")

# Reference metadata for major & active PSX ordinary shares (fallback when provider omits name/sector).
PSX_SYMBOL_META: dict[str, tuple[str, str]] = {
    # Banks
    "MEBL": ("Meezan Bank Limited", "Banks"),
    "NBP": ("National Bank of Pakistan", "Banks"),
    "MCB": ("MCB Bank Limited", "Banks"),
    "UBL": ("United Bank Limited", "Banks"),
    "HBL": ("Habib Bank Limited", "Banks"),
    "BAHL": ("Bank AL Habib Limited", "Banks"),
    "BAFL": ("Bank Alfalah Limited", "Banks"),
    "AKBL": ("Askari Bank Limited", "Banks"),
    "BOP": ("The Bank of Punjab", "Banks"),
    "FABL": ("Faysal Bank Limited", "Banks"),
    "SNBL": ("Soneri Bank Limited", "Banks"),
    "SCBPL": ("Standard Chartered Bank (Pak) Ltd", "Banks"),
    # Oil and Gas
    "OGDC": ("Oil & Gas Development Company Ltd", "Oil and Gas"),
    "PPL": ("Pakistan Petroleum Limited", "Oil and Gas"),
    "POL": ("Pakistan Oilfields Limited", "Oil and Gas"),
    "MARI": ("Mari Energies Limited", "Oil and Gas"),
    "PSO": ("Pakistan State Oil Company Ltd", "Oil and Gas"),
    "APL": ("Attock Petroleum Limited", "Oil and Gas"),
    "ATRL": ("Attock Refinery Limited", "Oil and Gas"),
    "NRL": ("National Refinery Limited", "Oil and Gas"),
    "PRL": ("Pakistan Refinery Limited", "Oil and Gas"),
    "SNGP": ("Sui Northern Gas Pipelines Ltd", "Oil and Gas"),
    "SSGC": ("Sui Southern Gas Company Ltd", "Oil and Gas"),
    # Fertilizer
    "EFERT": ("Engro Fertilizers Limited", "Fertilizer"),
    "FFC": ("Fauji Fertilizer Company Limited", "Fertilizer"),
    "ENGRO": ("Engro Holdings Limited", "Fertilizer"),
    "ENGROH": ("Engro Holdings Limited", "Fertilizer"),
    "FFBL": ("Fauji Fertilizer Bin Qasim Ltd", "Fertilizer"),
    "FATIMA": ("Fatima Fertilizer Company Ltd", "Fertilizer"),
    # Cement
    "LUCK": ("Lucky Cement Limited", "Cement"),
    "CHCC": ("Cherat Cement Company Limited", "Cement"),
    "DGKC": ("D.G. Khan Cement Company Ltd", "Cement"),
    "MLCF": ("Maple Leaf Cement Factory Ltd", "Cement"),
    "ACPL": ("Attock Cement Pakistan Limited", "Cement"),
    "PIOC": ("Pioneer Cement Limited", "Cement"),
    "FCCL": ("Fauji Cement Company Limited", "Cement"),
    "KOHC": ("Kohat Cement Company Limited", "Cement"),
    "BWCL": ("Bestway Cement Limited", "Cement"),
    # Power and Energy
    "HUBC": ("The Hub Power Company Limited", "Power and Energy"),
    "KAPCO": ("Kot Addu Power Company Limited", "Power and Energy"),
    "KEL": ("K-Electric Limited", "Power and Energy"),
    "NCPL": ("Nishat Chunian Power Limited", "Power and Energy"),
    "NPL": ("Nishat Power Limited", "Power and Energy"),
    "PKGP": ("Pakgen Power Limited", "Power and Energy"),
    "LPL": ("Lalpir Power Limited", "Power and Energy"),
    # Technology
    "SYS": ("Systems Limited", "Technology"),
    "TRG": ("TRG Pakistan Limited", "Technology"),
    "AVN": ("Avanceon Limited", "Technology"),
    "NETSOL": ("NetSol Technologies Limited", "Technology"),
    "AIRLINK": ("Air Link Communication Limited", "Technology"),
    "HUMNL": ("Hum Network Limited", "Technology"),
    "PTCL": ("Pakistan Telecommunication Co. Ltd", "Technology"),
    "PASL": ("Pervez Ahmed Consultancy Services", "Technology"),
    "TPL": ("TPL Corp Limited", "Technology"),
    # Pharmaceuticals
    "SEARL": ("The Searle Company Limited", "Pharmaceuticals"),
    "GLAXO": ("GlaxoSmithKline Pakistan Ltd", "Pharmaceuticals"),
    "FEROZ": ("Ferozsons Laboratories Limited", "Pharmaceuticals"),
    "HINOON": ("Highnoon Laboratories Limited", "Pharmaceuticals"),
    "ABOT": ("Abbott Laboratories (Pakistan) Ltd", "Pharmaceuticals"),
    "AGP": ("AGP Limited", "Pharmaceuticals"),
    "CPHL": ("Citi Pharma Ltd.", "Pharmaceuticals"),
    # Chemicals
    "EPCL": ("Engro Polymer & Chemicals Ltd", "Chemicals"),
    "LOTCHEM": ("Lotte Chemical Pakistan Limited", "Chemicals"),
    "LCI": ("Lucky Core Industries Limited", "Chemicals"),
    "DOL": ("Descon Oxychem Limited", "Chemicals"),
    "SPL": ("Sitara Peroxide Limited", "Chemicals"),
    # Automobile
    "INDU": ("Indus Motor Company Limited", "Automobile"),
    "HCAR": ("Honda Atlas Cars (Pakistan) Ltd", "Automobile"),
    "SAZEW": ("Sazgar Engineering Works Ltd", "Automobile"),
    "MTL": ("Millat Tractors Limited", "Automobile"),
    "GAL": ("Ghandhara Automobiles Limited", "Automobile"),
    "GHNI": ("Ghandhara Industries Limited", "Automobile"),
    "DFML": ("Dewan Farooque Motors Limited", "Automobile"),
    # Textile
    "NML": ("Nishat Mills Limited", "Textile"),
    "ILP": ("Interloop Limited", "Textile"),
    "KTML": ("Kohinoor Textile Mills Limited", "Textile"),
    "GATM": ("Gul Ahmed Textile Mills Ltd", "Textile"),
    "NCL": ("Nishat (Chunian) Limited", "Textile"),
    "FML": ("Feroze1888 Mills Limited", "Textile"),
    # Food and Consumer Goods
    "NESTLE": ("Nestle Pakistan Limited", "Food and Consumer Goods"),
    "NATF": ("National Foods Limited", "Food and Consumer Goods"),
    "UNITY": ("Unity Foods Limited", "Food and Consumer Goods"),
    "COLG": ("Colgate-Palmolive (Pakistan) Ltd", "Food and Consumer Goods"),
    "UPFL": ("Unilever Pakistan Foods Limited", "Food and Consumer Goods"),
    "FFL": ("Fauji Foods Limited", "Food and Consumer Goods"),
    "TOMCL": ("The Organic Meat Company Ltd", "Food and Consumer Goods"),
    "PAEL": ("Pak Elektron Limited", "Food and Consumer Goods"),
    # Other / Steel / Glass / Engineering / Insurance
    "AICL": ("Adamjee Insurance Company Ltd", "Other"),
    "AGHA": ("Agha Steel Industries Limited", "Other"),
    "ISL": ("International Steels Limited", "Other"),
    "MUGHAL": ("Mughal Iron & Steel Industries", "Other"),
    "ASTL": ("Amreli Steels Limited", "Other"),
    "INIL": ("International Industries Ltd", "Other"),
    "TGL": ("Tariq Glass Industries Limited", "Other"),
    "GHGL": ("Ghani Glass Limited", "Other"),
    "PIBTL": ("Pakistan International Bulk Terminal", "Other"),
    "PNSC": ("Pakistan National Shipping Corp.", "Other"),
}

DPS_SECTOR_MAP: dict[str, str] = {
    "COMMERCIAL BANKS": "Banks",
    "ISLAMIC BANKS": "Banks",
    "OIL & GAS EXPLORATION COMPANIES": "Oil and Gas",
    "OIL & GAS MARKETING COMPANIES": "Oil and Gas",
    "REFINERY": "Oil and Gas",
    "FERTILIZER": "Fertilizer",
    "CEMENT": "Cement",
    "POWER GENERATION & DISTRIBUTION": "Power and Energy",
    "TECHNOLOGY & COMMUNICATION": "Technology",
    "PHARMACEUTICALS": "Pharmaceuticals",
    "CHEMICAL": "Chemicals",
    "AUTOMOBILE ASSEMBLER": "Automobile",
    "AUTOMOBILE PARTS & ACCESSORIES": "Automobile",
    "TEXTILE COMPOSITE": "Textile",
    "TEXTILE SPINNING": "Textile",
    "TEXTILE WEAVING": "Textile",
    "FOOD & PERSONAL CARE PRODUCTS": "Food and Consumer Goods",
    "SUGAR & ALLIED INDUSTRIES": "Food and Consumer Goods",
}

KNOWN_ETF_SYMBOLS = {
    "MZNPETF", "NBPGETF", "NITGETF", "UBLPETF", "ACIETF", "JSGBETF",
    "MIIETF", "HBLTETF", "JSMFETF", "AKBLGETF",
}

# Delisted/merged/renamed PSX tickers whose legacy endpoints hang on third-party APIs
LEGACY_RENAMED_SYMBOLS: dict[str, str] = {
    "ENGRO": "ENGROH",
    "FFBL": "FFC",
    "PIAA": "PIAHCLA",
}


def classify_instrument_type(
    symbol: str,
    sector_name: str = "",
    company_name: str = "",
    listed_in: str = "",
) -> InstrumentType:
    """Classify PSX symbols so rights issues, ETFs, preference shares, and debt are excluded."""
    sym = str(symbol or "").upper().strip()
    sec = str(sector_name or "").upper().strip()
    name = str(company_name or "").upper().strip()
    listed = str(listed_in or "").upper().strip()

    if not sym:
        return InstrumentType.UNKNOWN
    if sym in {"KSE100", "KSE30", "KMI30", "ALLSHR", "KMIALLSHR", "PSXDIV20"}:
        return InstrumentType.INDEX

    # ETFs
    if sym in KNOWN_ETF_SYMBOLS or sym.endswith("ETF") or "EXCHANGE TRADED FUND" in sec or " ETF" in name:
        return InstrumentType.ETF

    # Debt / TFC / Sukuk / PIB / Bonds
    if any(k in sec for k in ("DEBT", "BOND", "TFC", "SUKUK")) or re.search(r"(TFC|SUKUK|BOND|PIB)\d*$", sym):
        return InstrumentType.DEBT_TFC

    # Preference shares (PSX typically uses *P / *PS / *CP / *C suffixes or "PREF" in name)
    if (
        re.search(r"(PREF|PS)$", sym) and sym not in {"IPS", "GPS"}
        or "PREFERENCE" in name
        or (sym.endswith("CP") and "ALLSHR" not in listed)
    ):
        return InstrumentType.PREFERENCE

    # Rights issues (PSX appends 'R', 'R1', 'R2' to base symbol, typically not in ALLSHR)
    if (
        (sym.endswith("R") and len(sym) >= 4 and "ALLSHR" not in listed and sym not in PSX_SYMBOL_META)
        or re.search(r"R[1-9]$", sym)
        or "RIGHTS" in name
        or "RIGHT ISSUE" in name
        or "LOR" == sym[-3:] and "ALLSHR" not in listed
    ):
        return InstrumentType.RIGHTS_ISSUE

    # Known non-equity / futures / T-bills markers
    if re.search(r"-(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)$", sym):
        return InstrumentType.UNKNOWN

    # Ordinary shares typically carry ALLSHR or KSE/KMI index membership, or are known tickers
    if sym in PSX_SYMBOL_META or "ALLSHR" in listed or "KSE" in listed or "KMI" in listed:
        return InstrumentType.ORDINARY_SHARE

    # If listed_in is explicitly empty and provider gave sector metadata, require verification
    if sec and not listed:
        return InstrumentType.UNKNOWN

    return InstrumentType.ORDINARY_SHARE


def normalize_sector(raw_sector: str, symbol: str = "") -> str:
    """Prefer provider sector classification while avoiding investment-holding misclassifications."""
    raw = str(raw_sector or "").upper().strip()
    sym = str(symbol or "").upper().strip()
    # Known holding/conglomerate tickers (e.g., ENGROH is under 'INV. BANKS / INV. COS.' on PSX)
    if sym in PSX_SYMBOL_META and ("INV. BANK" in raw or "INV. COS" in raw or "SECURITIES" in raw):
        return PSX_SYMBOL_META[sym][1]
    canonical = {x.upper(): x for x in set(DPS_SECTOR_MAP.values()) | {"Other"}}
    if raw in DPS_SECTOR_MAP:
        return DPS_SECTOR_MAP[raw]
    if raw in canonical:
        return canonical[raw]
    if "INV. BANK" in raw or "INV. COS" in raw or "SECURITIES" in raw or "MODARABA" in raw:
        return "Other"

    checks = (
        (r"\bCOMMERCIAL BANK|\bISLAMIC BANK|\bBANK\b|\bBANKS\b", "Banks"),
        (r"\bOIL\b|\bGAS\b|\bREFINER", "Oil and Gas"),
        (r"\bFERTILIZ", "Fertilizer"),
        (r"\bCEMENT", "Cement"),
        (r"\bPOWER\b|\bENERGY\b", "Power and Energy"),
        (r"\bTECHNOLOG|\bTELECOMMUNIC", "Technology"),
        (r"\bPHARMA", "Pharmaceuticals"),
        (r"\bCHEMICAL", "Chemicals"),
        (r"\bAUTOMOBILE", "Automobile"),
        (r"\bTEXTILE", "Textile"),
        (r"\bFOOD\b|\bSUGAR\b|\bPERSONAL CARE", "Food and Consumer Goods"),
    )
    for pattern, sector in checks:
        if re.search(pattern, raw):
            return sector
    return PSX_SYMBOL_META[sym][1] if sym in PSX_SYMBOL_META else "Other"


def get_company_name(symbol: str, fallback: str = "") -> str:
    sym = str(symbol or "").upper().strip()
    if str(fallback or "").strip():
        return str(fallback).strip()
    return PSX_SYMBOL_META[sym][0] if sym in PSX_SYMBOL_META else sym


def filter_liquid_quotes(
    quotes: Iterable[StockQuote],
    config: ScannerConfig,
) -> tuple[list[StockQuote], list[dict[str, str]]]:
    """Exclude non-ordinary securities, suspended/defaulter stocks, and illiquid tickers."""
    excluded: list[dict[str, str]] = []
    unique: dict[str, tuple[StockQuote, float]] = {}

    for q in quotes:
        sym = str(getattr(q, "symbol", "") or "").upper().strip()
        if not sym:
            excluded.append({"symbol": "UNKNOWN", "reason": "Missing symbol"})
            continue
        if not re.fullmatch(r"[A-Z0-9.-]{1,16}", sym):
            excluded.append({"symbol": sym, "reason": "Unrecognised ticker format; review instrument type"})
            continue

        if sym in LEGACY_RENAMED_SYMBOLS:
            excluded.append(
                {
                    "symbol": sym,
                    "reason": f"Legacy/merged PSX ticker (replaced by {LEGACY_RENAMED_SYMBOLS[sym]})",
                }
            )
            continue

        # Instrument type verification
        inst = str(getattr(q, "instrument_type", InstrumentType.ORDINARY_SHARE.value) or "")
        if inst != InstrumentType.ORDINARY_SHARE.value:
            excluded.append({"symbol": sym, "reason": f"Non-ordinary / unverified instrument ({inst})"})
            continue

        # Non-compliant / defaulter segment badge
        badge = str(getattr(q, "badge", "") or "").upper().strip()
        if badge in {"NC", "DEF", "DEFAULTER", "SUSP"} and not config.allow_non_compliant:
            excluded.append({"symbol": sym, "reason": f"Excluded segment badge ({badge} — Non-Compliant / Defaulter)"})
            continue

        if getattr(q, "is_suspended", False):
            excluded.append({"symbol": sym, "reason": "Suspended / halted / did not trade"})
            continue

        try:
            price, vol = float(q.current_price), float(q.volume)
            if not math.isfinite(price) or not math.isfinite(vol) or price <= 0 or vol < 0:
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            excluded.append({"symbol": sym, "reason": "Invalid price or volume"})
            continue

        if price < config.min_price_pkr:
            excluded.append({"symbol": sym, "reason": f"Below minimum price PKR {config.min_price_pkr:.2f}"})
            continue

        if vol == 0:
            excluded.append({"symbol": sym, "reason": "No valid session trades; cannot verify liquidity"})
            continue

        try:
            provided_turnover = float(q.turnover_pkr)
        except (TypeError, ValueError, OverflowError):
            provided_turnover = 0.0
        derived_turnover = price * vol
        turnover = provided_turnover if math.isfinite(provided_turnover) and provided_turnover > 0 else derived_turnover
        if not math.isfinite(turnover) or turnover <= 0:
            excluded.append({"symbol": sym, "reason": "Invalid turnover"})
            continue

        if vol < max(5000, config.min_avg_daily_volume // 5) and turnover < config.min_avg_daily_turnover_pkr * 0.2:
            excluded.append({"symbol": sym, "reason": "Low liquidity; failed preliminary volume/turnover floor"})
            continue

        if sym in unique:
            _, old_turnover = unique[sym]
            if turnover > old_turnover:
                unique[sym] = (q, turnover)
            excluded.append({"symbol": sym, "reason": "Duplicate quote; retained highest-turnover entry"})
        else:
            unique[sym] = (q, turnover)

    ranked = sorted(unique.items(), key=lambda item: (-item[1][1], item[0]))
    cap = int(config.max_symbols_to_scan)
    if cap > 0:
        for sym, _ in ranked[cap:]:
            excluded.append({"symbol": sym, "reason": f"Beyond scan limit of {cap} symbols (not a liquidity failure)"})
        ranked = ranked[:cap]
    return [pair[0] for _, pair in ranked], excluded
