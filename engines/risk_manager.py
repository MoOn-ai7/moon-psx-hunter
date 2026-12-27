"""Professional PSX risk management, exposure caps, slippage, and fee estimation.

Produces indicative estimates only — verify live broker commissions, SST/FED,
CDC/NCCPL levies, and tax rules before placing orders.
"""

from __future__ import annotations

from math import floor, isfinite
from typing import Optional

from config import ScannerConfig
from models import RiskSizingResult


def estimate_psx_trade_costs(shares: int, price: float, config: ScannerConfig) -> float:
    """Model one side of a PSX trade (brokerage + FED/SST + CDC/NCCPL levy)."""
    if shares <= 0 or not isfinite(price) or price <= 0:
        return 0.0
    value = shares * price
    brokerage = max(value * config.brokerage_pct, shares * config.brokerage_min_per_share_pkr)
    return round(
        brokerage * (1.0 + config.fed_tax_on_brokerage_pct) + value * config.cdc_nccpl_levy_pct,
        2,
    )


def calculate_position_sizing(
    capital_pkr: float,
    risk_pct: float,
    entry_price: float,
    stop_loss: float,
    target_1: float,
    target_2: float,
    avg_daily_volume: float,
    distance_to_resistance_pct: float,
    config: ScannerConfig,
    *,
    slippage_pct: Optional[float] = None,
    existing_portfolio_exposure_pkr: float = 0.0,
    existing_sector_exposure_pkr: float = 0.0,
    max_position_exposure_pct: Optional[float] = None,
    max_sector_exposure_pct: Optional[float] = None,
    max_portfolio_exposure_pct: Optional[float] = None,
) -> RiskSizingResult:
    """Size LONG positions under risk, capital, sector, portfolio, slippage, and liquidity limits.

    Never forces a minimum share quantity that exceeds the user's risk budget.
    """
    flags: list[str] = []
    slip = float(config.default_slippage_pct if slippage_pct is None else slippage_pct)
    max_pos_pct = float(
        config.max_position_exposure_pct if max_position_exposure_pct is None else max_position_exposure_pct
    )
    max_sec_pct = float(
        config.max_sector_exposure_pct if max_sector_exposure_pct is None else max_sector_exposure_pct
    )
    max_port_pct = float(
        config.max_portfolio_exposure_pct if max_portfolio_exposure_pct is None else max_portfolio_exposure_pct
    )

    vals = (
        capital_pkr, risk_pct, entry_price, stop_loss, target_1, target_2,
        avg_daily_volume, distance_to_resistance_pct, slip,
        existing_portfolio_exposure_pkr, existing_sector_exposure_pkr,
        max_pos_pct, max_sec_pct, max_port_pct,
    )
    valid = all(isfinite(float(v)) for v in vals)
    valid = valid and capital_pkr > 0 and 0 < risk_pct <= 100
    valid = valid and entry_price > stop_loss > 0 and target_1 > entry_price and target_2 > entry_price
    valid = valid and 0.0 <= slip < 0.10
    valid = valid and existing_portfolio_exposure_pkr >= 0 and existing_sector_exposure_pkr >= 0
    valid = valid and 0 < max_pos_pct <= 100 and 0 < max_sec_pct <= 100 and 0 < max_port_pct <= 100

    if not valid:
        flags.append(
            "Invalid inputs: require positive capital, 0 < risk % <= 100, 0 < stop < entry < targets, "
            "valid exposure limits, and finite numbers. No position recommended."
        )

    capital = float(capital_pkr) if isfinite(float(capital_pkr)) and capital_pkr > 0 else 0.0
    pct = float(risk_pct) if isfinite(float(risk_pct)) and risk_pct > 0 else 0.0
    entry = float(entry_price) if isfinite(float(entry_price)) and entry_price > 0 else 0.0
    stop = float(stop_loss) if isfinite(float(stop_loss)) and stop_loss > 0 else 0.0
    slip_safe = max(0.0, slip) if isfinite(slip) else 0.0

    # Effective entry and stop including adverse slippage assumption
    eff_entry = entry * (1.0 + slip_safe) if valid else 0.0
    eff_stop = stop * (1.0 - slip_safe) if valid else 0.0
    risk_budget = round(capital * pct / 100.0, 2) if valid else 0.0
    risk_per_share = (eff_entry - eff_stop) if valid else 0.0

    available_cash = max(0.0, capital - float(existing_portfolio_exposure_pkr)) if valid else 0.0
    max_port_room = max(0.0, capital * (max_port_pct / 100.0) - float(existing_portfolio_exposure_pkr)) if valid else 0.0
    max_sec_room = max(0.0, capital * (max_sec_pct / 100.0) - float(existing_sector_exposure_pkr)) if valid else 0.0
    max_pos_room = max(0.0, capital * (max_pos_pct / 100.0)) if valid else 0.0
    deployable_cap = min(available_cash, max_port_room, max_sec_room, max_pos_room)

    volume_ok = isfinite(float(avg_daily_volume)) and avg_daily_volume > 0
    if not volume_ok:
        flags.append("Liquidity unavailable: no verified 20-day average volume. No position recommended.")
    elif avg_daily_volume < config.min_avg_daily_volume:
        flags.append(
            f"Liquidity warning: 20-day average volume ({avg_daily_volume:,.0f}) is below minimum ({config.min_avg_daily_volume:,})."
        )

    def affordable_and_in_risk(n: int) -> bool:
        entry_fee = estimate_psx_trade_costs(n, eff_entry, config)
        exit_fee = estimate_psx_trade_costs(n, eff_stop, config)
        return (
            n * eff_entry + entry_fee <= deployable_cap + 1e-7
            and n * risk_per_share + entry_fee + exit_fee <= risk_budget + 1e-7
        )

    shares = 0
    cap_reason = "Risk budget"
    if valid and volume_ok:
        if deployable_cap <= 0:
            flags.append(
                "Exposure cap reached: available capital, max portfolio exposure, or max sector exposure leaves PKR 0."
            )
            cap_reason = "Exposure cap exhausted"
        else:
            cap_max = max(0, floor(deployable_cap / max(eff_entry, 1e-6)))
            risk_max = max(0, floor(risk_budget / max(risk_per_share, 1e-6)))
            liq_max = max(0, floor(float(avg_daily_volume) * 0.05))
            hi = min(cap_max, risk_max, liq_max)
            lo = 0
            while lo <= hi:
                mid = (lo + hi) // 2
                if affordable_and_in_risk(mid):
                    shares = mid
                    lo = mid + 1
                else:
                    hi = mid - 1

            if shares == 0:
                flags.append(
                    "Risk budget (including slippage & fees), exposure cap, or liquidity limit does not allow >= 1 share."
                )
                cap_reason = "Constraints prevent trade"
            elif shares == liq_max and liq_max <= min(cap_max, risk_max):
                cap_reason = "5% volume liquidity cap"
                flags.append("Position capped at 5% of 20-day average daily volume for exit liquidity.")
            elif shares == cap_max and cap_max < risk_max:
                if max_sec_room <= min(available_cash, max_port_room, max_pos_room):
                    cap_reason = f"Sector exposure cap ({max_sec_pct:.0f}%)"
                elif max_port_room <= min(available_cash, max_pos_room):
                    cap_reason = f"Portfolio exposure cap ({max_port_pct:.0f}%)"
                elif max_pos_room <= available_cash:
                    cap_reason = f"Position exposure cap ({max_pos_pct:.0f}%)"
                else:
                    cap_reason = "Available capital cap"
                flags.append(f"Position constrained by {cap_reason}.")

    pos_value = round(shares * entry, 2)
    min_trade_ok = (shares > 0 and pos_value >= config.min_trade_value_pkr) if valid else False
    if valid and shares > 0 and not min_trade_ok:
        flags.append(
            f"Minimum trade-size warning: PKR {pos_value:,.0f} is below configured minimum PKR {config.min_trade_value_pkr:,.0f} "
            "(fixed costs may erode edge)."
        )

    entry_cost = estimate_psx_trade_costs(shares, eff_entry, config)
    exit_t1 = estimate_psx_trade_costs(shares, target_1 * (1.0 - slip_safe * 0.5), config) if valid else 0.0
    exit_t2 = estimate_psx_trade_costs(shares, target_2 * (1.0 - slip_safe * 0.5), config) if valid else 0.0
    exit_stop = estimate_psx_trade_costs(shares, eff_stop, config)
    est_slippage = round(shares * (entry * slip_safe + stop * slip_safe), 2) if valid else 0.0

    costs_t1 = round(entry_cost + exit_t1, 2)
    gross_t1 = shares * (target_1 * (1.0 - slip_safe * 0.5) - eff_entry) if valid else 0.0
    gross_t2 = shares * (target_2 * (1.0 - slip_safe * 0.5) - eff_entry) if valid else 0.0
    pre_tax1 = gross_t1 - entry_cost - exit_t1
    pre_tax2 = gross_t2 - entry_cost - exit_t2
    net_t1 = round(pre_tax1 - max(0.0, pre_tax1) * config.cgt_tax_pct, 2)
    net_t2 = round(pre_tax2 - max(0.0, pre_tax2) * config.cgt_tax_pct, 2)
    loss_at_stop = round(shares * risk_per_share + entry_cost + exit_stop, 2)

    liquidity_pct = round((shares / avg_daily_volume) * 100.0, 3) if volume_ok else 0.0
    rr = (target_1 - entry) / max(entry - stop, 1e-6) if valid else 0.0
    rr_ok = valid and rr >= config.min_rr_ratio
    if valid and not rr_ok:
        flags.append(f"Risk/reward warning: {rr:.2f}:1 is below {config.min_rr_ratio:.2f}:1 minimum.")
    if valid and distance_to_resistance_pct < 3.5:
        flags.append(f"Resistance proximity warning: resistance is only {distance_to_resistance_pct:.1f}% above entry.")

    proj_port_pct = round(((existing_portfolio_exposure_pkr + pos_value) / capital) * 100.0, 2) if capital else 0.0
    proj_sec_pct = round(((existing_sector_exposure_pkr + pos_value) / capital) * 100.0, 2) if capital else 0.0
    pos_pct = round((pos_value / capital) * 100.0, 2) if capital else 0.0
    exposure_ok = valid and (
        pos_pct <= max_pos_pct + 0.01
        and proj_sec_pct <= max_sec_pct + 0.01
        and proj_port_pct <= max_port_pct + 0.01
    )
    if valid and proj_sec_pct > max_sec_pct * 0.85:
        flags.append(f"Sector concentration note: projected sector exposure is {proj_sec_pct:.1f}% (cap {max_sec_pct:.0f}%).")
    if valid and proj_port_pct > max_port_pct * 0.85:
        flags.append(f"Portfolio concentration note: projected total exposure is {proj_port_pct:.1f}% (cap {max_port_pct:.0f}%).")

    flags.append(
        "Fees, slippage, and CGT are CONFIGURED ESTIMATES, not verified broker/exchange/tax rates. "
        "Projected profits are hypothetical — never guaranteed."
    )

    return RiskSizingResult(
        capital_pkr=round(capital, 2),
        risk_pct=round(pct, 2),
        max_risk_pkr=risk_budget,
        entry_price=round(entry, 2),
        stop_loss=round(stop, 2),
        risk_per_share_pkr=round(risk_per_share, 2),
        recommended_shares=shares,
        position_value_pkr=pos_value,
        position_pct_of_capital=pos_pct,
        actual_risk_pkr=loss_at_stop,
        estimated_entry_costs_pkr=entry_cost,
        estimated_exit_costs_pkr=exit_t1,
        total_roundtrip_costs_pkr=costs_t1,
        net_profit_t1_pkr=net_t1,
        net_profit_t2_pkr=net_t2,
        net_loss_sl_pkr=-loss_at_stop,
        liquidity_pct_of_20d_vol=liquidity_pct,
        liquidity_ok=volume_ok and avg_daily_volume >= config.min_avg_daily_volume and liquidity_pct <= 5.0,
        rr_ok=rr_ok,
        flags=flags,
        available_capital_pkr=round(available_cash, 2),
        slippage_pct=round(slip_safe * 100.0, 3),
        estimated_slippage_pkr=est_slippage,
        max_position_exposure_pct=max_pos_pct,
        max_sector_exposure_pct=max_sec_pct,
        max_portfolio_exposure_pct=max_port_pct,
        projected_sector_exposure_pct=proj_sec_pct,
        projected_portfolio_exposure_pct=proj_port_pct,
        exposure_ok=exposure_ok,
        min_trade_ok=min_trade_ok,
        sizing_cap_reason=cap_reason,
    )
