"""Dark-blue, gold, and white brand UI helpers for MoON PSX Hunter V2.5."""

from __future__ import annotations

import streamlit as st


def inject_custom_css() -> None:
    """Apply minimal, responsive styling for brand cards, pills, and ticker banner."""
    st.html(
        """
        <style>
        .moon-topbar {
            background: linear-gradient(135deg, #071224 0%, #102546 60%, #183663 100%);
            border: 1px solid rgba(245, 196, 81, 0.55);
            border-radius: 14px;
            padding: 16px 22px;
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 12px;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
        }
        .moon-topbar-left {
            display: flex;
            align-items: center;
            gap: 14px;
            min-width: 240px;
        }
        .moon-logo-box {
            width: 46px;
            height: 46px;
            border-radius: 12px;
            background: linear-gradient(145deg, #1E3A6E, #091529);
            border: 1px solid rgba(245, 196, 81, 0.72);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .moon-title {
            font-size: 22px;
            font-weight: 800;
            color: #FFFFFF;
            letter-spacing: 0.4px;
            line-height: 1.15;
            margin: 0;
        }
        .moon-title span { color: #F5C451; }
        .moon-sub {
            font-size: 12.5px;
            color: #CBD5E1;
            margin-top: 3px;
        }
        .moon-fresh-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 11.5px;
            font-weight: 800;
            letter-spacing: 0.3px;
        }
        .fresh-live { background: rgba(34,197,94,0.16); color: #86EFAC; border: 1px solid rgba(34,197,94,0.45); }
        .fresh-eod { background: rgba(96,165,250,0.16); color: #BFDBFE; border: 1px solid rgba(96,165,250,0.45); }
        .fresh-sim { background: rgba(245,158,11,0.18); color: #FDE68A; border: 1px solid rgba(245,158,11,0.5); }
        .fresh-bad { background: rgba(239,68,68,0.18); color: #FCA5A5; border: 1px solid rgba(239,68,68,0.5); }

        .moon-kpi-card {
            background: #12213B;
            border: 1px solid #1F3659;
            border-radius: 12px;
            padding: 12px 14px;
            margin-bottom: 8px;
        }
        .moon-kpi-lbl {
            font-size: 11px;
            font-weight: 700;
            color: #94A3B8;
            text-transform: uppercase;
            letter-spacing: 0.45px;
        }
        .moon-kpi-val {
            font-size: 20px;
            font-weight: 800;
            color: #F8FAFC;
            margin-top: 2px;
        }
        .moon-kpi-sub {
            font-size: 11.5px;
            color: #CBD5E1;
            margin-top: 2px;
        }

        .sig-badge {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 800;
            letter-spacing: 0.25px;
        }
        .sig-green { background: rgba(34,197,94,0.16); color: #86EFAC; border: 1px solid rgba(34,197,94,0.45); }
        .sig-blue { background: rgba(96,165,250,0.16); color: #BFDBFE; border: 1px solid rgba(96,165,250,0.45); }
        .sig-yellow { background: rgba(245,158,11,0.18); color: #FDE68A; border: 1px solid rgba(245,158,11,0.48); }
        .sig-red { background: rgba(239,68,68,0.18); color: #FCA5A5; border: 1px solid rgba(239,68,68,0.48); }

        .grade-pill {
            display: inline-block;
            min-width: 54px;
            text-align: center;
            padding: 3px 9px;
            border-radius: 999px;
            font-size: 11.5px;
            font-weight: 800;
        }
        .grade-app-green { background: #15803D; color: #FFFFFF; }
        .grade-ap-blue { background: #1D4ED8; color: #FFFFFF; }
        .grade-a-gold { background: #B45309; color: #FFFBEB; }
        .grade-b-slate { background: #334155; color: #E2E8F0; }
        .grade-avoid-red { background: #991B1B; color: #FFFFFF; }

        .sym-cell { display: inline-flex; align-items: center; gap: 9px; }
        .sym-avatar {
            width: 30px; height: 30px; border-radius: 50%;
            display: inline-flex; align-items: center; justify-content: center;
            font-size: 11px; font-weight: 800; color: #FFFFFF;
            border: 1px solid rgba(245,196,81,0.45);
            flex-shrink: 0;
        }
        .sym-main { font-weight: 800; font-size: 13.5px; color: #F8FAFC; }
        .sym-sub { font-size: 11.5px; color: #94A3B8; display: block; line-height: 1.2; }

        .moon-sb-crest {
            background: linear-gradient(145deg, #0D1E3A 0%, #152F58 100%);
            border: 1px solid rgba(245, 196, 81, 0.6);
            border-radius: 12px;
            padding: 12px 14px;
            margin-bottom: 10px;
        }
        .moon-sb-title { font-size: 16px; font-weight: 800; color: #FFFFFF; line-height: 1.15; }
        .moon-sb-title span { color: #F5C451; }
        .moon-sb-sub { font-size: 10.5px; color: #CBD5E1; text-transform: uppercase; letter-spacing: 0.7px; }
        .moon-sb-session {
            display: inline-block;
            margin-top: 8px;
            padding: 3px 9px;
            border-radius: 999px;
            font-size: 10.5px;
            font-weight: 700;
            background: rgba(245,196,81,0.14);
            border: 1px solid rgba(245,196,81,0.45);
            color: #FFE082;
        }

        @media (max-width: 768px) {
            .moon-topbar { padding: 12px 14px; }
            .moon-title { font-size: 18px; }
            .moon-kpi-val { font-size: 17px; }
        }
        </style>
        """
    )


def moon_hunter_logo_svg() -> str:
    return (
        '<svg width="28" height="28" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<path d="M21.5 23.5C16.2 23.5 12 19.3 12 14C12 10.6 13.8 7.6 16.5 5.9C11.2 6.4 7 10.9 7 16.4'
        'C7 22.2 11.7 26.9 17.5 26.9C21.3 26.9 24.6 24.9 26.4 21.9C24.9 22.9 23.3 23.5 21.5 23.5Z" '
        'fill="#F5C451"/>'
        '<path d="M16 14L20.5 9.5L23.5 12.5L28 7" stroke="#22C55E" stroke-width="2.5" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
        '<circle cx="28" cy="7" r="2.2" fill="#22C55E"/>'
        "</svg>"
    )


def build_sparkline_svg(closes: list[float], bullish: bool = True, width: int = 86, height: int = 26) -> str:
    if not closes or len(closes) < 2:
        return ""
    mn, mx = min(closes), max(closes)
    span = max(mx - mn, 1e-6)
    pts = []
    n = len(closes)
    for i, val in enumerate(closes):
        x = (i / (n - 1)) * (width - 4) + 2
        y = height - 3 - ((val - mn) / span) * (height - 6)
        pts.append(f"{x:.1f},{y:.1f}")
    stroke = "#22C55E" if bullish else "#EF4444"
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="20-day price trend">'
        f'<polyline fill="none" stroke="{stroke}" stroke-width="2.0" '
        f'stroke-linecap="round" stroke-linejoin="round" points="{" ".join(pts)}" />'
        f"</svg>"
    )


def avatar_color_for_symbol(symbol: str) -> str:
    palette = ["#0F766E", "#1D4ED8", "#1E3A5F", "#6D28D9", "#B45309", "#15803D", "#BE123C", "#0369A1"]
    return palette[sum(ord(c) for c in symbol) % len(palette)]
