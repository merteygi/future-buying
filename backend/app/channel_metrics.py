"""Shared channel metric aggregation for Product Page and Multi-SKU.

Informational sales metrics must reconcile everywhere in the UI.  The rule is:
aggregate the raw size/EAN-level ``variant_metrics`` values first, then apply the
single display rounding step.  Qty Buy intentionally remains separate because
its formula rounds per size before summing.
"""

from __future__ import annotations

from typing import Any


def _sum_metric(vms: list[dict[str, Any]] | None, key: str) -> float:
    return float(sum(float((row or {}).get(key) or 0.0) for row in (vms or [])))


def channel_metric_totals(
    vms: list[dict[str, Any]] | None,
    channel: str,
) -> dict[str, float | None]:
    """Return raw aggregate-first totals for one channel from ``variant_metrics``."""
    ch = str(channel or "").strip().lower()
    if ch == "online":
        qty_key = "qty_sold_online"
        bundle_key = "qty_sold_online_in_bundle"
        adj_key: str | None = "qty_sold_online_adjusted"
        missed_key: str | None = "missed_qty_est"
        turnover_key = "turnover_online"
        margin_key = "margin_online"
    elif ch == "retail":
        qty_key = "qty_sold_retail"
        bundle_key = "qty_sold_retail_in_bundle"
        adj_key = "qty_sold_retail_adjusted"
        missed_key = None
        turnover_key = "turnover_retail"
        margin_key = "margin_retail"
    elif ch == "offline":
        qty_key = "qty_sold_offline"
        bundle_key = "qty_sold_offline_in_bundle"
        # Offline has no separately adjusted / missed informational metric in the UI.
        adj_key = None
        missed_key = None
        turnover_key = "turnover_offline"
        margin_key = "margin_offline"
    else:
        raise ValueError(f"Unsupported channel: {channel!r}")

    turnover = _sum_metric(vms, turnover_key)
    margin = _sum_metric(vms, margin_key)
    margin_pct = (100.0 * margin / turnover) if abs(turnover) > 1e-12 else None
    return {
        "qty_sold": _sum_metric(vms, qty_key),
        "qty_in_bundle": _sum_metric(vms, bundle_key),
        "qty_sold_adjusted": _sum_metric(vms, adj_key) if adj_key else None,
        "qty_missed": _sum_metric(vms, missed_key) if missed_key else (0.0 if ch == "retail" else None),
        "turnover": turnover,
        "margin": margin,
        "margin_pct": margin_pct,
    }


def _display_int(value: float | None) -> int | None:
    if value is None:
        return None
    return int(round(float(value)))


def channel_metric_display_summary(
    vms: list[dict[str, Any]] | None,
    channel: str,
) -> dict[str, int | float | None]:
    """Return the canonical UI values: aggregate first, then round quantities once."""
    totals = channel_metric_totals(vms, channel)
    margin_pct = totals["margin_pct"]
    return {
        "qty_sold": _display_int(totals["qty_sold"]),
        "qty_in_bundle": _display_int(totals["qty_in_bundle"]),
        "qty_sold_adjusted": _display_int(totals["qty_sold_adjusted"]),
        "qty_missed": _display_int(totals["qty_missed"]),
        "turnover": float(totals["turnover"] or 0.0),
        "margin": float(totals["margin"] or 0.0),
        "margin_pct": round(float(margin_pct), 2) if margin_pct is not None else None,
    }
