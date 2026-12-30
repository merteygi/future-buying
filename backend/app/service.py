"""Shared data loading for API and Streamlit."""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any

from app.db import AS_OF
from app.analytics import (
    PURCHASE_FAIR_PAYBACK_DAYS,
    Grain,
    _weekly_margin_and_turnover,
    accumulate_purchase_by_overview_x,
    aggregate_flow_suggestion_from_variant_metrics,
    apply_margin_floor_to_qty,
    aggregate_sales_daily,
    aggregate_stock_daily,
    align_purchase_series_to_timeline,
    build_purchase_rec_tor_by_day,
    clamp_num_flows,
    compute_missed_sales_by_size,
    daily_totals_stock,
    enrich_sales_daily_with_qty_sold_adj,
    flow_qty_base_key,
    int_qty_buy_online_total,
    is_calendar_grain,
    margin_floor_by_day,
    merge_qty_sold_adj_into_bucketed_sales,
    purchase_inbound_period_totals,
    purchase_inbound_qty_to_receive_sum_all,
    retail_m3_reallocate_to_flow_retail_m12,
    series_since_fs_daily,
    sid_totals_from_sales_raw,
    since_fs_monthly_blocks,
    since_fs_weekly_blocks,
    sum_qty_sold_adj_by_grain,
)
from app.channel_metrics import channel_metric_totals
from app.db import fetch_all
from app.queries import (
    ATTRIBUTION,
    EANS,
    PRODUCT_CARD,
    PURCHASE_LINES_INBOUND,
    RETAIL_PURCHASE_LINES_INBOUND,
    RETAIL_SHOPS_WAREHOUSES,
    SALES_DAILY_OFFLINE,
    SALES_DAILY_ONLINE,
    SALES_DAILY_RETAIL,
    STOCK_DAILY_ONLINE,
    STOCK_DAILY_RETAIL,
)


def serialize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: serialize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [serialize(v) for v in obj]
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, date):
        return obj.isoformat()
    return obj


def parse_first_day_on_sale(val: Any) -> date | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    if isinstance(val, str):
        return date.fromisoformat(val[:10])
    return None


def resolve_product(sku: str) -> tuple[dict[str, Any], list[dict[str, Any]], list[int]]:
    attr = fetch_all(ATTRIBUTION, {"sku": sku})
    if not attr:
        raise LookupError(f"SKU not found: {sku}")
    row = attr[0]
    raw_c = row.get("conf_id")
    if raw_c is None or (isinstance(raw_c, str) and not str(raw_c).strip()):
        raise LookupError(f"SKU not in catalog (missing product id for {sku})")
    try:
        conf_id = int(raw_c)
    except (TypeError, ValueError) as e:
        raise LookupError(f"SKU not in catalog (invalid product id for {sku})") from e
    eans = fetch_all(EANS, {"conf_id": conf_id})
    simple_ids = [int(e["simp_id"]) for e in eans]
    return row, eans, simple_ids


def product_shop_card_for_sku(
    sku: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Product card (image, prices, shop URL) + attribution row — no full ``build_series``."""
    try:
        row, _, _ = resolve_product(sku)
    except LookupError:
        return None, None
    pc_rows = fetch_all(PRODUCT_CARD, {"conf_id": int(row["conf_id"])})
    return (pc_rows[0] if pc_rows else None), row


def _sales_sql(shop_group: str) -> str:
    s = shop_group.lower().strip()
    if s == "online":
        return SALES_DAILY_ONLINE
    if s == "retail":
        return SALES_DAILY_RETAIL
    if s == "offline":
        return SALES_DAILY_OFFLINE
    raise ValueError(f"Unknown shop_group: {shop_group!r} (use 'online', 'retail', or 'offline')")


def _stock_sql(shop_group: str) -> str:
    s = shop_group.lower().strip()
    if s == "offline":
        raise ValueError("offline channel has no stock snapshots")
    if s == "online":
        return STOCK_DAILY_ONLINE
    if s == "retail":
        return STOCK_DAILY_RETAIL
    raise ValueError(f"Unknown shop_group: {shop_group!r} (use 'online', 'retail', or 'offline')")


def _as_day(val: Any) -> date:
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    if isinstance(val, str):
        return date.fromisoformat(str(val)[:10])
    raise TypeError("expected a date value")


def _int_largest_remainder_alloc(total: int, weights: list[float]) -> list[int]:
    """
    Split a nonnegative integer `total` across `weights` (proportions) with largest-remainder.
    """
    n = len(weights)
    if n == 0 or total == 0:
        return [0] * n
    w = [max(0.0, float(x)) for x in weights]
    tw = float(sum(w))
    if tw <= 0.0:
        return [int(total) if i == 0 else 0 for i in range(n)]
    rel = [total * wi / tw for wi in w]
    out = [int(math.floor(x + 1e-12)) for x in rel]
    rmd = int(total) - int(sum(out))
    frac = [(rel[i] - out[i], i) for i in range(n)]
    frac.sort(key=lambda t: (-t[0], t[1]))
    for j in range(max(0, rmd)):
        if j < n:
            out[frac[j][1]] += 1
    return out


def rescale_flow_retail_m12_by_shop(
    flow_rows: list[dict[str, Any]] | None,
    sid_target_m12: dict[int, int],
) -> list[dict[str, Any]]:
    """
    After artificial-growth adjustments per size, re-split **flow_retail_m12_adj** per shop so each
    ``simp_id`` sums to the new M1–2 (adj.) target from ``variant_metrics``.
    """
    rows = [dict(r) for r in (flow_rows or [])]
    by_sid: dict[int, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        try:
            sid = int(r["simp_id"])
        except (TypeError, KeyError, ValueError):
            continue
        by_sid[sid].append(i)
    for sid, idxs in by_sid.items():
        tgt = max(0, int(sid_target_m12.get(sid, 0)))
        if tgt <= 0:
            for i in idxs:
                rows[i]["flow_retail_m12_adj"] = 0.0
            continue
        weights = [max(0.0, float(rows[i].get("flow_retail_m12_adj") or 0.0)) for i in idxs]
        if sum(weights) <= 1e-12:
            # A growth/reallocation target can contain the <=1 M3+ -> M1-2 nudge
            # even when there was no real M1-2 sale. Keep it tied to the real
            # M3+ stores instead of assigning the whole target to an arbitrary row.
            weights = [max(0.0, float(rows[i].get("retail_m3_plus_adj") or 0.0)) for i in idxs]
        alloc = _int_largest_remainder_alloc(tgt, weights)
        for j, i in enumerate(idxs):
            rows[i]["flow_retail_m12_adj"] = round(float(alloc[j]), 4)
    return rows


def apply_artificial_growth_to_variant_metrics(
    variant_metrics: list[dict[str, Any]],
    artificial_growth_pct: float,
    *,
    num_flows: int = 3,
) -> list[dict[str, Any]]:
    """
    Scale **qty buy** integers per size by ``(1 + pct/100)``, then re-split retail M1–2 / M3+ (adj.),
    re-run the ≤1 M3→M1–2 nudge, and re-map flow model bases so F1..Fn equals adjusted online buy.

    The original Retail split inputs are retained in ``*_pre_growth`` fields.  The configurable
    formula layer uses those immutable inputs and applies growth once, avoiding double-growth
    when the same payload is rendered in Product detail and Multi-SKU tables.
    """
    if not variant_metrics or abs(float(artificial_growth_pct)) < 1e-12:
        return variant_metrics
    nf = clamp_num_flows(num_flows)
    m = 1.0 + float(artificial_growth_pct) / 100.0
    out: list[dict[str, Any]] = []
    for vm in variant_metrics:
        v = dict(vm)
        old_on = max(0, int(round(float(v.get("qty_buy_online") or 0.0))))
        old_re = max(0, int(round(float(v.get("qty_buy_retail") or 0.0))))
        old_off = max(0, int(round(float(v.get("qty_buy_offline") or 0.0))))
        new_on = max(0, int(round(old_on * m)))
        new_re = max(0, int(round(old_re * m)))
        new_off = max(0, int(round(old_off * m)))

        m12a = float(v.get("qty_retail_sold_m1_2_adj") or 0.0)
        m3a = float(v.get("qty_retail_sold_m3_plus_adj") or 0.0)
        v.setdefault("qty_retail_sold_m1_2_adj_pre_growth", round(m12a, 4))
        v.setdefault("qty_retail_sold_m3_plus_adj_pre_growth", round(m3a, 4))
        na12_i, na3_i = int_two_way_split_retail_buy(new_re, m12a, m3a)
        na12f, na3f, rmov = retail_m3_reallocate_to_flow_retail_m12(float(na12_i), float(na3_i))
        v["qty_retail_sold_m1_2_adj"] = round(na12f, 4)
        v["qty_retail_sold_m3_plus_adj"] = round(na3f, 4)
        v["retail_m3_reallocated_to_m12"] = round(float(rmov), 4)
        v["qty_buy_retail"] = float(max(0, int(round(na12f + na3f))))

        bases = [float(v.get(flow_qty_base_key(i)) or 0.0) for i in range(1, nf + 1)]
        s = sum(bases)
        if new_on <= 0:
            for i in range(1, nf + 1):
                v[flow_qty_base_key(i)] = 0.0
        elif s > 1e-9:
            parts = _int_largest_remainder_alloc(new_on, bases)
            for i in range(1, nf + 1):
                v[flow_qty_base_key(i)] = round(float(parts[i - 1]), 4)
        else:
            for i in range(1, nf):
                v[flow_qty_base_key(i)] = 0.0
            v[flow_qty_base_key(nf)] = round(float(new_on), 4)

        v["qty_buy_online"] = float(new_on)
        v["qty_buy_offline"] = float(new_off)
        v["qty_buy_total"] = float(int(round(float(v["qty_buy_online"]))) + int(round(float(v["qty_buy_retail"]))))
        out.append(v)
    return out


def int_two_way_split_retail_buy(qbr: int, w_m12: float, w_m3: float) -> tuple[int, int]:
    """
    Split **qty_buy_retail** (``qbr``) into an M1-2 in-store part vs an M3+ (online / F1–F3) part using the
    same float weights as ``qty_retail_sold_m1_2_adj`` and ``qty_retail_sold_m3_plus_adj`` (largest
    remainder, two parts sum to ``qbr``). Keeps Multi-SKU pivot totals aligned with *Product detail*
    without double-counting M3+ in Online vs retail rows. If both weights are zero, all of ``qbr`` is
    the M3+ (online) part.
    """
    if int(qbr) <= 0:
        return 0, 0
    q = int(qbr)
    w1 = max(0.0, float(w_m12))
    w2 = max(0.0, float(w_m3))
    if w1 + w2 <= 1e-12:
        return 0, q
    ab = _int_largest_remainder_alloc(q, [w1, w2])
    return int(ab[0]), int(ab[1])


def allocate_retail_qty_buy_by_shop(
    sku: str,
    variant_metrics: list[dict[str, Any]] | None,
    flow_retail_m12_by_shop: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """
    Split the default formula's M1-2 in-store Retail buy to real stores.

    Primary weights are real M1-2 Flow Retail.  When a size has no M1-2 flow
    (notably when the <=1 M3+ unit was reallocated into M1-2), use that size's
    real M3+ adjusted sales by shop as the fallback.  This removes the synthetic
    ``— (no Flow Retail in range)`` row while preserving the allocated quantity.
    """
    w_m12: dict[tuple[int, str, str], float] = defaultdict(float)
    w_m3: dict[tuple[int, str, str], float] = defaultdict(float)
    for r in flow_retail_m12_by_shop or []:
        try:
            sid = int(r["simp_id"])
        except (TypeError, KeyError, ValueError):
            continue
        sc = str(r.get("shop_code") or "")
        sn = str(r.get("shop_name") or "—")
        k = (sid, sc, sn)
        w_m12[k] += max(0.0, float(r.get("flow_retail_m12_adj") or 0.0))
        w_m3[k] += max(0.0, float(r.get("retail_m3_plus_adj") or 0.0))

    out: list[dict[str, Any]] = []
    for vm in variant_metrics or []:
        try:
            sid = int(vm.get("simp_id"))  # type: ignore[arg-type]
        except (TypeError, KeyError, ValueError):
            continue
        stx = str((vm or {}).get("size_text") or "—").strip() or "—"
        qbr = int(round(float((vm or {}).get("qty_buy_retail") or 0.0)))
        m1_2 = float((vm or {}).get("qty_retail_sold_m1_2_adj") or 0.0)
        m3p = float((vm or {}).get("qty_retail_sold_m3_plus_adj") or 0.0)
        qbr_m12, _qbr_m3 = int_two_way_split_retail_buy(qbr, m1_2, m3p)
        if qbr_m12 == 0:
            continue

        pairs = [
            (sc, sn, wv)
            for (sidd, sc, sn), wv in w_m12.items()
            if sidd == sid and wv > 1e-12
        ]
        if not pairs:
            pairs = [
                (sc, sn, wv)
                for (sidd, sc, sn), wv in w_m3.items()
                if sidd == sid and wv > 1e-12
            ]
        if not pairs:
            # No real Retail shop activity for this size -> do not invent a store.
            continue

        alloc = _int_largest_remainder_alloc(qbr_m12, [p[2] for p in pairs])
        for (sc, sn, _wv), ai in zip(pairs, alloc):
            if int(ai) <= 0:
                continue
            out.append(
                {
                    "sku": sku,
                    "simp_id": sid,
                    "size_text": stx,
                    "shop_code": str(sc or ""),
                    "shop_name": str(sn or "—"),
                    "qty_buy_retail": int(ai),
                }
            )
    return out


def _last_stock_by_warehouse(
    stock_rows: list[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    """Latest calendar day in the sample: stock qty/value per warehouse (sum of simples)."""
    if not stock_rows:
        return {}
    dmax: date | None = None
    for r in stock_rows:
        d = _as_day(r["d"])
        dmax = d if dmax is None or d > dmax else dmax
    wh: dict[str, dict[str, float]] = {}
    for r in stock_rows:
        if _as_day(r["d"]) != dmax:
            continue
        wk = str(r.get("warehouse_code") or "").strip().upper()
        if not wk:
            continue
        bucket = wh.setdefault(wk, {"stock_qty": 0.0, "stock_value": 0.0})
        bucket["stock_qty"] += float(r.get("stock") or 0.0)
        bucket["stock_value"] += float(r.get("stock_value") or 0.0)
    return wh


def _last_stock_for_warehouse(
    stock_rows: list[dict[str, Any]], warehouse_code: str
) -> tuple[float, float]:
    """Latest sample-day stock qty/value for one exact warehouse code."""
    target = str(warehouse_code or "").strip().upper()
    if not target:
        return 0.0, 0.0
    rows = [
        r
        for r in stock_rows
        if str(r.get("warehouse_code") or "").strip().upper() == target
    ]
    return _last_stock_qty_value(rows)


def _parse_main_warehouse_list(val: Any) -> list[str]:
    if val is None:
        return []
    s = str(val).strip()
    if not s or s.lower() in ("null", "none"):
        return []
    parts: list[str] = []
    for p in s.replace(";", ",").split(","):
        t = p.strip()
        if t:
            parts.append(t)
    return parts


def build_retail_shops_summary(
    sales_retail_raw: list[dict[str, Any]],
    stock_retail_raw: list[dict[str, Any]],
    shop_config: list[dict[str, Any]],
    *,
    retail_margin_multiplier_by_day: dict[date, float] | None = None,
) -> list[dict[str, Any]]:
    """
    One row per retail shop that has period sales and/or last-day stock in its mapped
    `main_warehouse_codes` (from RETAIL_SHOPS_WAREHOUSES / shops_configured).

    When ``retail_margin_multiplier_by_day`` is supplied, ``period_qty_sold_adjusted``
    is calculated per shop using the same retail-wide weekly margin-floor multiplier
    as the size-level Retail metrics. This lets Multi-SKU show each shop's own Qty Sold
    and Qty Adj instead of repeating the SKU-level Retail totals on every shop row.
    """
    from collections import defaultdict

    by_shop: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            "qty_sold": 0.0,
            "qty_sold_in_bundle": 0.0,
            "qty_sold_adjusted": 0.0,
            "turnover": 0.0,
            "margin": 0.0,
        }
    )
    name_by: dict[str, str] = {}
    for r in sales_retail_raw:
        sc = str(r.get("shop_code") or "")
        if not sc:
            continue
        b = by_shop[sc]
        qv = float(r.get("qty_sold") or 0)
        b["qty_sold"] += qv
        if int(r.get("sold_in_bundle") or 0):
            b["qty_sold_in_bundle"] += qv
        if retail_margin_multiplier_by_day is None:
            b["qty_sold_adjusted"] += qv
        else:
            try:
                rd = _as_day(r["d"])
            except (TypeError, KeyError, ValueError):
                rd = None
            mult = float(retail_margin_multiplier_by_day.get(rd, 0.0)) if rd is not None else 0.0
            b["qty_sold_adjusted"] += apply_margin_floor_to_qty(qv, mult)
        b["turnover"] += float(r.get("turnover") or 0)
        b["margin"] += float(r.get("margin") or 0)
        if sc not in name_by and r.get("shop_name"):
            name_by[sc] = str(r.get("shop_name") or "")

    wh_last = _last_stock_by_warehouse(stock_retail_raw)

    rows: list[dict[str, Any]] = []
    for s in shop_config:
        sc = str(s.get("shop_code") or "")
        if not sc:
            continue
        wlist = _parse_main_warehouse_list(s.get("main_warehouse_codes"))
        a = by_shop.get(sc) or {
            "qty_sold": 0.0,
            "qty_sold_in_bundle": 0.0,
            "qty_sold_adjusted": 0.0,
            "turnover": 0.0,
            "margin": 0.0,
        }
        q = float(a["qty_sold"])
        stq = 0.0
        stv = 0.0
        for w in wlist:
            wv = wh_last.get(str(w).strip().upper()) or {}
            stq += float(wv.get("stock_qty") or 0.0)
            stv += float(wv.get("stock_value") or 0.0)
        if q == 0.0 and stq == 0.0:
            continue
        nm = str(s.get("shop_name") or "") or name_by.get(sc) or "—"
        mwc = s.get("main_warehouse_codes")
        mwc_s = (str(mwc).strip() if mwc is not None and str(mwc).lower() not in ("none", "null") else "—")
        if not mwc_s or mwc_s in ("",):
            mwc_s = "—"
        rows.append(
            {
                "shop_code": sc,
                "shop_name": nm,
                "main_warehouse_codes": mwc_s,
                "period_qty_sold": round(q, 4),
                "period_qty_sold_in_bundle": round(float(a["qty_sold_in_bundle"]), 4),
                "period_qty_sold_adjusted": round(float(a["qty_sold_adjusted"]), 4),
                "period_turnover": round(float(a["turnover"]), 4),
                "period_margin": round(float(a["margin"]), 4),
                "period_margin_pct": round(
                    (100.0 * float(a["margin"]) / float(a["turnover"]))
                    if abs(float(a["turnover"])) > 1e-12
                    else 0.0,
                    4,
                ),
                "stock_qty_last": round(stq, 4),
                "stock_value_last": round(stv, 4),
            }
        )

    seen = {r["shop_code"] for r in rows}
    for sc, a in by_shop.items():
        if sc in seen:
            continue
        if float(a.get("qty_sold") or 0) == 0.0:
            continue
        rows.append(
            {
                "shop_code": sc,
                "shop_name": name_by.get(sc) or "—",
                "main_warehouse_codes": "—",
                "period_qty_sold": round(float(a["qty_sold"]), 4),
                "period_qty_sold_in_bundle": round(float(a["qty_sold_in_bundle"]), 4),
                "period_qty_sold_adjusted": round(float(a["qty_sold_adjusted"]), 4),
                "period_turnover": round(float(a["turnover"]), 4),
                "period_margin": round(float(a["margin"]), 4),
                "period_margin_pct": round(
                    (100.0 * float(a["margin"]) / float(a["turnover"]))
                    if abs(float(a["turnover"])) > 1e-12
                    else 0.0,
                    4,
                ),
                "stock_qty_last": 0.0,
                "stock_value_last": 0.0,
            }
        )
    rows.sort(
        key=lambda r: (
            -float(r.get("period_qty_sold") or 0) - float(r.get("stock_qty_last") or 0),
            str(r.get("shop_code") or ""),
        )
    )
    return rows


def _retail_size_insights(
    sales_retail_raw: list[dict[str, Any]],
    eans: list[dict[str, Any]],
) -> tuple[dict[str, str], str]:
    """
    Per shop: "size: qty, size: qty" (label from EANs). Overall: best retail sizes for a one-line note.
    """
    from collections import defaultdict

    simp_to_size: dict[int, str] = {}
    for e in eans:
        try:
            sid = int(e.get("simp_id", 0))
        except (TypeError, ValueError):
            continue
        st = e.get("size_text")
        simp_to_size[sid] = (str(st).strip() if st is not None else "") or f"#{sid}"

    pair_qty: dict[tuple[str, int], float] = defaultdict(float)
    for r in sales_retail_raw:
        sc = str(r.get("shop_code") or "")
        if not sc:
            continue
        raw_id = r.get("simple_id", r.get("simp_id", r.get("simple_product_id")))
        try:
            sid = int(raw_id) if raw_id is not None else 0
        except (TypeError, ValueError):
            continue
        if sid == 0:
            continue
        pair_qty[(sc, sid)] += float(r.get("qty_sold") or 0)

    by_shop: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    size_retail_total: dict[str, float] = defaultdict(float)
    for (sc, sid), q in pair_qty.items():
        if q == 0:
            continue
        lab = simp_to_size.get(sid) or f"#{sid}"
        by_shop[sc][lab] += q
        size_retail_total[lab] += q

    def _fmt_q(q: float) -> str:
        r = float(q)
        if abs(r - round(r)) < 1e-6 and abs(r) < 1e9:
            return str(int(round(r)))
        t = f"{r:.2f}"
        return t.rstrip("0").rstrip(".")

    shop_str: dict[str, str] = {}
    for sc, smap in by_shop.items():
        if not smap:
            continue
        items = sorted(smap.items(), key=lambda x: (-x[1], str(x[0]).lower()))
        shop_str[sc] = ", ".join(f"{lab}: {_fmt_q(q)}" for lab, q in items)
    if not size_retail_total:
        return shop_str, "—"
    top = sorted(
        size_retail_total.items(),
        key=lambda x: (-x[1], str(x[0]).lower()),
    )[:8]
    best = " · ".join(f"{lab}: {_fmt_q(q)}" for lab, q in top if q > 0) or "—"
    return shop_str, best


def _enrich_retail_shops_sold_sizes(
    rows: list[dict[str, Any]], sales_retail_raw: list[dict[str, Any]], eans: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], str]:
    m, best = _retail_size_insights(sales_retail_raw, eans)
    for r in rows:
        sc = str(r.get("shop_code") or "")
        r["sold_sizes"] = m.get(sc) or "—"
    return rows, best


def _reconcile_at_a_glance_with_variants(
    at_a_glance: dict[str, Any], variant_metrics: list[dict[str, Any]]
) -> dict[str, Any]:
    """
    When size-level `variant_metrics` exist, set channel **online** / **retail** At a glance fields to the
    **sum of the same row keys** used in Sizes / EANs, so the card matches that table (product-level
    daily rollups can differ slightly from per-EAN then summed).
    """
    if not variant_metrics:
        return at_a_glance

    on = {**(at_a_glance.get("online") or {})}
    re = {**(at_a_glance.get("retail") or {})}

    # One shared aggregation path with Product Page and Multi-SKU: sum raw
    # size/EAN metrics first. UI display rounding is applied afterwards.
    _on_metrics = channel_metric_totals(variant_metrics, "online")
    _re_metrics = channel_metric_totals(variant_metrics, "retail")
    s_qso = float(_on_metrics["qty_sold"] or 0.0)
    s_qsr = float(_re_metrics["qty_sold"] or 0.0)
    s_qso_b = float(_on_metrics["qty_in_bundle"] or 0.0)
    s_qsr_b = float(_re_metrics["qty_in_bundle"] or 0.0)
    s_oadj = float(_on_metrics["qty_sold_adjusted"] or 0.0)
    s_radj = float(_re_metrics["qty_sold_adjusted"] or 0.0)
    s_miss = float(_on_metrics["qty_missed"] or 0.0)
    s_bon = float(int_qty_buy_online_total(s_oadj, s_miss))
    s_bre = float(int(round(s_radj)))
    t_on = float(_on_metrics["turnover"] or 0.0)
    t_re = float(_re_metrics["turnover"] or 0.0)
    m_on = float(_on_metrics["margin"] or 0.0)
    m_re = float(_re_metrics["margin"] or 0.0)

    def _mp(m: float, t: float) -> float:
        return round((100.0 * m / t) if t else 0.0, 4)

    on.update(
        {
            "qty_sold": round(s_qso, 4),
            "qty_sold_in_bundle": round(s_qso_b, 4),
            "qty_sold_adjusted": round(s_oadj, 4),
            "missed_est": round(s_miss, 4),
            "qty_buy": round(s_bon, 4),
            "turnover": round(t_on, 4),
            "margin": round(m_on, 4),
            "margin_pct": _mp(m_on, t_on),
        }
    )
    re.update(
        {
            "qty_sold": round(s_qsr, 4),
            "qty_sold_in_bundle": round(s_qsr_b, 4),
            "qty_sold_adjusted": round(s_radj, 4),
            "missed_est": 0.0,
            "qty_buy": round(s_bre, 4),
            "turnover": round(t_re, 4),
            "margin": round(m_re, 4),
            "margin_pct": _mp(m_re, t_re),
        }
    )
    off = at_a_glance.get("offline")
    if off is not None:
        s_qsf = sum(float(v.get("qty_sold_offline") or 0) for v in variant_metrics)
        s_qsf_b = sum(float(v.get("qty_sold_offline_in_bundle") or 0) for v in variant_metrics)
        s_boff = float(sum(int(round(float(v.get("qty_buy_offline") or 0))) for v in variant_metrics))
        t_off = sum(float(v.get("turnover_offline") or 0) for v in variant_metrics)
        m_off = sum(float(v.get("margin_offline") or 0) for v in variant_metrics)
        off.update(
            {
                "qty_sold": round(s_qsf, 4),
                "qty_sold_in_bundle": round(s_qsf_b, 4),
                "qty_sold_adjusted": round(s_qsf, 4),
                "missed_est": 0.0,
                "qty_buy": round(s_boff, 4),
                "turnover": round(t_off, 4),
                "margin": round(m_off, 4),
                "margin_pct": _mp(m_off, t_off),
            }
        )
    return {**at_a_glance, "online": on, "retail": re, **({"offline": off} if off is not None else {})}


def _sum_sales_raw_totals(sales_raw: list[dict[str, Any]]) -> dict[str, float]:
    q = qb = t = m = 0.0
    for r in sales_raw:
        qv = float(r.get("qty_sold") or 0)
        q += qv
        if int(r.get("sold_in_bundle") or 0):
            qb += qv
        t += float(r.get("turnover") or 0)
        m += float(r.get("margin") or 0)
    mp = (100.0 * m / t) if t else 0.0
    return {"qty_sold": q, "qty_sold_in_bundle": qb, "turnover": t, "margin": m, "margin_pct": mp}


def _last_stock_qty_value(stock_raw: list[dict[str, Any]]) -> tuple[float, float]:
    daily = daily_totals_stock(stock_raw)
    if not daily:
        return 0.0, 0.0
    last_d = max(daily.keys())
    v = daily[last_d]
    return float(v["stock_qty"]), float(v.get("stock_value") or 0.0)


def _total_days_metric(d_from: date, d_to: date, first: date | None) -> int:
    """
    Inclusive calendar day count for scorecards, aligned with the *effective* window: **from** the later of
    ``date_from`` and **first day on sale** (when set), **through** ``date_to`` — same as the At a glance period line.
    If the effective start is after ``date_to``, returns 0.
    """
    if d_to < d_from:
        d_from, d_to = d_to, d_from
    start = d_from
    if first is not None:
        start = max(d_from, first)
    if start > d_to:
        return 0
    return (d_to - start).days + 1


def _earliest_sale_date(
    sales_lists: list[list[dict[str, Any]]],
    period_from: date,
    period_to: date,
) -> date | None:
    """First calendar day with non-zero qty_sold in any channel within the period."""
    earliest: date | None = None
    for sales_raw in sales_lists:
        for r in sales_raw or []:
            try:
                d = _as_day(r["d"])
            except (TypeError, KeyError, ValueError):
                continue
            if not (period_from <= d <= period_to):
                continue
            if abs(float(r.get("qty_sold") or 0)) < 1e-12:
                continue
            if earliest is None or d < earliest:
                earliest = d
    return earliest


def build_series(
    sku: str,
    grain: Grain,
    date_from: date | None,
    date_to: date | None,
    missed_x: float,
    rolling_days: int,
    shop_group: str = "online",
    margin_missed_threshold_pct: float = 40.0,
    *,
    artificial_growth_pct: float = 0.0,
    num_flows: int = 3,
    include_offline: bool = False,
    json_safe: bool = True,
) -> dict[str, Any]:
    nf = clamp_num_flows(num_flows)
    row, eans, simple_ids = resolve_product(sku)
    _pc_rows = fetch_all(PRODUCT_CARD, {"conf_id": int(row["conf_id"])})
    product_card = _pc_rows[0] if _pc_rows else None
    d_to = date_to or AS_OF
    d_from = date_from or (d_to - timedelta(days=364))
    if d_from > d_to:
        d_from, d_to = d_to, d_from

    params = {"conf_id": int(row["conf_id"]), "d_from": d_from, "d_to": d_to}
    sales_online_raw = fetch_all(SALES_DAILY_ONLINE, params)
    sales_retail_raw = fetch_all(SALES_DAILY_RETAIL, params)
    sales_offline_raw = fetch_all(SALES_DAILY_OFFLINE, params) if include_offline else []
    sid_totals_online = sid_totals_from_sales_raw(sales_online_raw)
    sid_totals_retail = sid_totals_from_sales_raw(sales_retail_raw)
    sid_totals_offline = sid_totals_from_sales_raw(sales_offline_raw) if include_offline else {}

    sg = shop_group.lower().strip()
    if sg == "online":
        sales_raw = sales_online_raw
    elif sg == "retail":
        sales_raw = sales_retail_raw
    elif sg == "offline":
        if not include_offline:
            raise ValueError("offline channel requires include_offline=True")
        sales_raw = sales_offline_raw
    else:
        raise ValueError(f"Unknown shop_group: {shop_group!r}")
    if simple_ids:
        id_list = ",".join(str(i) for i in simple_ids)
        sql_on = STOCK_DAILY_ONLINE.format(simple_ids=id_list)
        sql_re = STOCK_DAILY_RETAIL.format(simple_ids=id_list)
        p_stock = {"conf_id": int(row["conf_id"]), "d_from": d_from, "d_to": d_to}
        stock_online_raw = fetch_all(sql_on, p_stock)
        stock_retail_raw = fetch_all(sql_re, p_stock)
    else:
        stock_online_raw = []
        stock_retail_raw = []

    if sg == "online":
        stock_raw = stock_online_raw
    elif sg == "retail":
        stock_raw = stock_retail_raw
    else:
        stock_raw = []
    daily_stock = daily_totals_stock(stock_raw)
    daily_stock_online = daily_totals_stock(stock_online_raw)
    first = parse_first_day_on_sale(row.get("first_day_on_sale"))

    if grain in (Grain.since_fs_day, Grain.since_fs_week, Grain.since_fs_month) and first is None:
        raise LookupError("first_day_on_sale is required for since–first-sale time grains.")

    week_m, week_t = _weekly_margin_and_turnover(sales_online_raw)
    t_floor = float(margin_missed_threshold_pct)
    sales_channel_daily = aggregate_sales_daily(sales_raw, Grain.daily)
    if sg == "offline":
        sales_channel_daily_adj = [
            {**r, "qty_sold_adjusted": float(r.get("qty_sold") or 0)} for r in sales_channel_daily
        ]
    elif sg == "retail":
        week_m_retail, week_t_retail = _weekly_margin_and_turnover(sales_retail_raw)
        sales_channel_daily_adj = enrich_sales_daily_with_qty_sold_adj(
            sales_channel_daily, week_m_retail, week_t_retail, t_floor
        )
    else:
        sales_channel_daily_adj = enrich_sales_daily_with_qty_sold_adj(
            sales_channel_daily, week_m, week_t, t_floor
        )

    overview_x_field = "d"

    if is_calendar_grain(grain):
        sales_agg = aggregate_sales_daily(sales_raw, grain)
        merge_qty_sold_adj_into_bucketed_sales(
            sales_agg, sum_qty_sold_adj_by_grain(sales_channel_daily_adj, grain)
        )
        stock_agg = aggregate_stock_daily(daily_stock, grain)
    elif grain == Grain.since_fs_day:
        stock_daily_for_fs = aggregate_stock_daily(daily_stock, Grain.daily)
        s_sales, s_stock = series_since_fs_daily(sales_channel_daily_adj, stock_daily_for_fs, first)
        sales_agg = s_sales
        stock_agg = s_stock
        overview_x_field = "since_fs"
    elif grain == Grain.since_fs_week:
        sw_sales, sw_stock = since_fs_weekly_blocks(sales_channel_daily_adj, daily_stock, first)
        sales_agg = sw_sales
        stock_agg = sw_stock
        overview_x_field = "since_fs_week"
    else:
        sm_sales, sm_stock = since_fs_monthly_blocks(
            sales_channel_daily_adj, daily_stock, first, block_days=30
        )
        sales_agg = sm_sales
        stock_agg = sm_stock
        overview_x_field = "since_fs_month"

    stock_daily_for_fs = aggregate_stock_daily(daily_stock, Grain.daily)
    since_fs_sales, since_fs_stock = series_since_fs_daily(
        sales_channel_daily_adj, stock_daily_for_fs, first
    )
    sf_week_sales, sf_week_stock = since_fs_weekly_blocks(
        sales_channel_daily_adj, daily_stock, first
    )
    sf_month_sales, sf_month_stock = since_fs_monthly_blocks(
        sales_channel_daily_adj, daily_stock, first, 30
    )

    (
        missed_daily,
        missed_weekly_gate,
        variant_metrics,
        flow_retail_m12_by_shop,
    ) = compute_missed_sales_by_size(
        sales_online_raw,
        stock_online_raw,
        daily_stock_online,
        sales_raw,
        stock_raw,
        sales_retail_raw,
        sales_offline_raw if include_offline else [],
        simple_ids,
        eans,
        sku=str(row.get("sku") or sku),
        conf_id=int(row["conf_id"]),
        sid_totals_online=sid_totals_online,
        sid_totals_retail=sid_totals_retail,
        period_from=d_from,
        period_to=d_to,
        first_sale=first,
        x=missed_x,
        rolling_days=rolling_days,
        margin_threshold_pct=margin_missed_threshold_pct,
        num_flows=nf,
        sid_totals_offline=sid_totals_offline if include_offline else None,
        shop_group=sg,
    )

    ag_pct = float(artificial_growth_pct or 0.0)
    if variant_metrics and abs(ag_pct) > 1e-12:
        variant_metrics = apply_artificial_growth_to_variant_metrics(
            variant_metrics, ag_pct, num_flows=nf
        )
        sid_m12: dict[int, int] = {}
        for v in variant_metrics:
            try:
                sid = int(v["simp_id"])
            except (TypeError, KeyError, ValueError):
                continue
            sid_m12[sid] = max(0, int(round(float(v.get("qty_retail_sold_m1_2_adj") or 0.0))))
        flow_retail_m12_by_shop = rescale_flow_retail_m12_by_shop(flow_retail_m12_by_shop, sid_m12)

    missed_total_online = sum(float(r.get("missed_units_est") or 0) for r in missed_daily)
    on_tot = _sum_sales_raw_totals(sales_online_raw)
    re_tot = _sum_sales_raw_totals(sales_retail_raw)
    off_tot = _sum_sales_raw_totals(sales_offline_raw) if include_offline else {
        "qty_sold": 0.0,
        "turnover": 0.0,
        "margin": 0.0,
        "margin_pct": 0.0,
    }
    on_sq, on_sv = _last_stock_qty_value(stock_online_raw)
    re_sq, re_sv = _last_stock_qty_value(stock_retail_raw)
    on_mw_sq, on_mw_sv = _last_stock_for_warehouse(stock_online_raw, "WEB-STOCK")
    _td = _total_days_metric(d_from, d_to, first)

    purchase_lines_raw = fetch_all(PURCHASE_LINES_INBOUND, {"conf_id": int(row["conf_id"])})
    retail_purchase_lines_raw = fetch_all(RETAIL_PURCHASE_LINES_INBOUND, {"conf_id": int(row["conf_id"])})
    _rec_d, _tor_d = build_purchase_rec_tor_by_day(purchase_lines_raw, d_from, d_to)
    _re_rec_d, _re_tor_d = build_purchase_rec_tor_by_day(retail_purchase_lines_raw, d_from, d_to)
    _acc_pr, _acc_tr = accumulate_purchase_by_overview_x(
        _rec_d, _tor_d, d_from, d_to, grain, overview_x_field, first
    )
    _re_acc_pr, _re_acc_tr = accumulate_purchase_by_overview_x(
        _re_rec_d, _re_tor_d, d_from, d_to, grain, overview_x_field, first
    )
    _timeline_ov = stock_agg if stock_agg else sales_agg
    purchase_timeseries = align_purchase_series_to_timeline(
        _timeline_ov or [],
        overview_x_field,
        _acc_pr,
        _acc_tr,
        _re_acc_pr,
        _re_acc_tr,
    )
    _pur_tot = purchase_inbound_period_totals(purchase_lines_raw, d_from, d_to)
    _re_pur_tot = purchase_inbound_period_totals(retail_purchase_lines_raw, d_from, d_to)
    _tor_sum_all = purchase_inbound_qty_to_receive_sum_all(purchase_lines_raw)
    _re_tor_sum_all = purchase_inbound_qty_to_receive_sum_all(retail_purchase_lines_raw)

    _daily_on_adj = enrich_sales_daily_with_qty_sold_adj(
        aggregate_sales_daily(sales_online_raw, Grain.daily), week_m, week_t, t_floor
    )
    _week_m_re, _week_t_re = _weekly_margin_and_turnover(sales_retail_raw)
    _daily_re_adj = enrich_sales_daily_with_qty_sold_adj(
        aggregate_sales_daily(sales_retail_raw, Grain.daily), _week_m_re, _week_t_re, t_floor
    )
    on_qty_sold_adj = sum(float(r.get("qty_sold_adjusted") or 0) for r in _daily_on_adj)
    re_qty_sold_adj = sum(float(r.get("qty_sold_adjusted") or 0) for r in _daily_re_adj)

    # Same as variant / buy_formula: online = round(adj) + round(missed); retail = round(adj total).
    _qb_on = float(int_qty_buy_online_total(on_qty_sold_adj, missed_total_online))
    _qb_re = float(int(round(re_qty_sold_adj)))
    _qb_off = float(int(round(off_tot["qty_sold"]))) if include_offline else 0.0
    if not variant_metrics and abs(ag_pct) > 1e-12:
        mf = 1.0 + ag_pct / 100.0
        _qb_on = float(_qb_on * mf)
        _qb_re = float(_qb_re * mf)

    shop_cfg = fetch_all(RETAIL_SHOPS_WAREHOUSES, {"conf_id": int(row["conf_id"])}) or []
    _retail_days: list[date] = []
    _rd = d_from
    while _rd <= d_to:
        _retail_days.append(_rd)
        _rd += timedelta(days=1)
    _retail_margin_mult = margin_floor_by_day(
        _retail_days, _week_m_re, _week_t_re, t_floor
    )
    retail_shops = build_retail_shops_summary(
        sales_retail_raw,
        stock_retail_raw,
        shop_cfg,
        retail_margin_multiplier_by_day=_retail_margin_mult,
    )
    retail_shops, retail_best_sizes = _enrich_retail_shops_sold_sizes(
        retail_shops, sales_retail_raw, eans
    )
    retail_qty_buy_by_shop = allocate_retail_qty_buy_by_shop(
        str(row.get("sku") or sku),
        variant_metrics,
        flow_retail_m12_by_shop,
    )
    _retail_wh_last = _last_stock_by_warehouse(stock_retail_raw)
    _mapped_retail_wh = {
        str(w).strip().upper()
        for cfg in shop_cfg
        for w in _parse_main_warehouse_list(cfg.get("main_warehouse_codes"))
        if str(w).strip()
    }
    retail_stock_qty = sum(
        float((_retail_wh_last.get(w) or {}).get("stock_qty") or 0.0)
        for w in _mapped_retail_wh
    )
    retail_stock_value = sum(
        float((_retail_wh_last.get(w) or {}).get("stock_value") or 0.0)
        for w in _mapped_retail_wh
    )
    stock_summary = {
        "online_mainwarehouse": {
            "warehouse_code": "WEB-STOCK",
            "stock_qty": round(on_mw_sq, 4),
            "stock_value": round(on_mw_sv, 4),
        },
        "retail_mapped_shops_total": {
            "stock_qty": round(retail_stock_qty, 4),
            "stock_value": round(retail_stock_value, 4),
        },
        "retail_by_shop": [
            {
                "shop_code": str(r.get("shop_code") or ""),
                "shop_name": str(r.get("shop_name") or "—"),
                "main_warehouse_codes": r.get("main_warehouse_codes"),
                "stock_qty": round(float(r.get("stock_qty_last") or 0.0), 4),
                "stock_value": round(float(r.get("stock_value_last") or 0.0), 4),
            }
            for r in retail_shops
        ],
    }

    at_a_glance = {
        "online": {
            "channel": "Online",
            "qty_sold": round(on_tot["qty_sold"], 4),
            "qty_sold_in_bundle": round(on_tot["qty_sold_in_bundle"], 4),
            "qty_sold_adjusted": round(on_qty_sold_adj, 4),
            "missed_est": round(missed_total_online, 4),
            "qty_buy": round(_qb_on, 4),
            "turnover": round(on_tot["turnover"], 4),
            "margin": round(on_tot["margin"], 4),
            "margin_pct": round(on_tot["margin_pct"], 4),
            "stock_qty_last": round(on_sq, 4),
            "stock_value_last": round(on_sv, 4),
            "total_days": _td,
            "qty_received_total": round(_pur_tot["qty_received_total"], 4),
            "qty_to_receive_total": round(_tor_sum_all, 4),
            "total_purchased": round(_pur_tot["total_purchased"], 4),
            "total_purchased_fair": round(_pur_tot["total_purchased_fair"], 4),
            "avg_ph_price": round(_pur_tot["avg_ph_price"], 4),
        },
        "retail": {
            "channel": "Retail",
            "qty_sold": round(re_tot["qty_sold"], 4),
            "qty_sold_in_bundle": round(re_tot["qty_sold_in_bundle"], 4),
            "qty_sold_adjusted": round(re_qty_sold_adj, 4),
            "missed_est": 0.0,
            "qty_buy": round(_qb_re, 4),
            "turnover": round(re_tot["turnover"], 4),
            "margin": round(re_tot["margin"], 4),
            "margin_pct": round(re_tot["margin_pct"], 4),
            "stock_qty_last": round(re_sq, 4),
            "stock_value_last": round(re_sv, 4),
            "total_days": _td,
            "qty_received_total": round(_re_pur_tot["qty_received_total"], 4),
            "qty_to_receive_total": round(_re_tor_sum_all, 4),
            "total_purchased": round(_re_pur_tot["total_purchased"], 4),
            "total_purchased_fair": round(_re_pur_tot["total_purchased_fair"], 4),
            "avg_ph_price": round(_re_pur_tot["avg_ph_price"], 4),
        },
        **(
            {
                "offline": {
                    "channel": "Offline",
                    "qty_sold": round(off_tot["qty_sold"], 4),
                    "qty_sold_in_bundle": round(off_tot["qty_sold_in_bundle"], 4),
                    "qty_sold_adjusted": round(off_tot["qty_sold"], 4),
                    "missed_est": 0.0,
                    "qty_buy": round(_qb_off, 4),
                    "turnover": round(off_tot["turnover"], 4),
                    "margin": round(off_tot["margin"], 4),
                    "margin_pct": round(off_tot["margin_pct"], 4),
                    "stock_qty_last": 0.0,
                    "stock_value_last": 0.0,
                    "total_days": _td,
                    "qty_received_total": 0.0,
                    "qty_to_receive_total": 0.0,
                    "total_purchased": 0.0,
                    "total_purchased_fair": 0.0,
                    "avg_ph_price": 0.0,
                }
            }
            if include_offline
            else {}
        ),
        "total_days_note": (
            "Days = inclusive calendar count from max(date_from, first_day_on_sale) through date_to; "
            "if first day on sale is not set, from date_from through date_to. "
            "0 if that effective start is after date_to."
        ),
        "missed_channel_note": (
            "Missed sales use online sales velocity and online stock (OOS) only; retail excluded. "
            "The stock snapshot table only lists in-stock rows, so missing days are treated as OOS "
            "unless they are a short export gap (1–3 missing days between two in-stock snapshots "
            "with stock above the OOS threshold; single-day gaps always count as gaps)."
        ),
        "margin_floor_note": (
            "Qty sold (adj) weights each day's units by that channel's ISO week margin % vs. "
            "*Weekly margin % floor (missed sales)*: online adj uses **online** weekly margin; "
            "retail adj uses **retail** weekly margin; below T/3 → 0; T/3 to T → a/T; at or above T → 1. "
            "T ≤ 0: no down-weight. See `margin_floor_qty_sold_rule` in the response. "
            "Negative **qty_sold** is not adjusted (left as-is). **Offline** has no margin-floor adjustment."
        ),
        "offline_channel_note": (
            "Offline = Channel 'OFFLINE'. No stock, purchase, missed sales, "
            "or margin-floor qty sold (adj.); **Qty buy** = round(qty sold) per size."
        ),
        "purchase_fair_note": (
            "Total purchased (fair) = sum over received purchase lines in the period: (qty×unit PH) × "
            "min(days from **received date** to **period end (date_to)**, 30) / 30. "
            "Same-day receipt = 0 accrual; 10 days before end = 10/30 of that line; ≥30 days = full line. "
            "**Online** = central receipts; **Retail** = store receipts. T/O : T/P uses this fair cost per channel."
        ),
    }
    if variant_metrics:
        at_a_glance = _reconcile_at_a_glance_with_variants(at_a_glance, variant_metrics)

    flow_suggestion = aggregate_flow_suggestion_from_variant_metrics(
        variant_metrics, effective_flow_days=_td, num_flows=nf
    )
    flow_suggestion["first_day_on_sale"] = first.isoformat() if first else None
    flow_suggestion["bucket_rule"] = (
        f"F1–F{nf} **time** buckets split **total_days** (inclusive from max(date_from, first_day_on_sale) through date_to; "
        "if first sale unknown, from date_from) into **near-equal integer day spans** (remainder days assigned "
        "to earlier flows — see `flow_f1_days` … `flow_fN_days` and `flow_f123_interval_note`). "
        "Day index for bucketing is from effective first sale day (or period start). "
        f"Suggested F1–F{nf} % are vs **sum(qty_buy_online)** (adj online + missed, retail excluded). "
        f"Flow allocation: F1 = P1×qty_buy_online + M3+ retail (adj), F2..F{nf - 1} = Pk×qty_buy_online, "
        f"F{nf} = online remainder; M1-2 retail is reported separately in **flow_retail_m12_by_shop**."
    )

    missed_rollup_grain = grain.value if is_calendar_grain(grain) else "daily"
    _sales_for_earliest = [sales_online_raw, sales_retail_raw]
    if include_offline:
        _sales_for_earliest.append(sales_offline_raw)
    earliest_sale_date = _earliest_sale_date(_sales_for_earliest, d_from, d_to)

    out: dict[str, Any] = {
        "sku": sku,
        "grain": grain.value,
        "shop_group": sg,
        "include_offline": bool(include_offline),
        "overview_x_field": overview_x_field,
        "missed_rollup_grain": missed_rollup_grain,
        "date_from": d_from,
        "date_to": d_to,
        "earliest_sale_date": earliest_sale_date.isoformat() if earliest_sale_date else None,
        "attribution": row,
        "variants": eans,
        "sales": sales_agg,
        "stock": stock_agg,
        "since_fs_daily": {"sales": since_fs_sales, "stock": since_fs_stock},
        "since_fs_weekly": {"sales": sf_week_sales, "stock": sf_week_stock},
        "since_fs_monthly": {"sales": sf_month_sales, "stock": sf_month_stock},
        "missed_sales_daily": missed_daily,
        "missed_sales_weekly_margin": missed_weekly_gate,
        "variant_metrics": variant_metrics,
        "missed_x": missed_x,
        "rolling_days": rolling_days,
        "margin_missed_threshold_pct": margin_missed_threshold_pct,
        "margin_floor_qty_sold_rule": (
            "a = ISO-week achieved margin % (0–100) for the channel being adjusted "
            "(online sales for online adj; retail sales for retail adj); "
            "T = margin_missed_threshold_pct. "
            "T<=0: factor=1. If a is null (no channel turnover that ISO week): factor=0. "
            "a < T/3: factor=0. T/3 <= a < T: factor = a / T. a >= T: factor=1. "
            "Per-day nonnegative qty (channel or per-channel) × factor(week of that day). "
            "If qty_sold < 0 that day, adj. = qty_sold (no margin-floor factor)."
        ),
        "buy_formula": (
            "Per size: qty_buy_online = int(round(qty_sold_online_adjusted)) + int(round(missed_qty_est)); "
            "qty_buy_retail = int(round(qty_retail_sold_m1_2_adj)) + int(round(qty_retail_sold_m3_plus_adj)); "
            "At a glance (SKU): Qty buy online = int(round(sum adj)) + int(round(sum missed)) over sizes; "
            "retail Qty buy = int(round(sum retail adj.)). "
            "qty_buy_total = qty_buy_online + qty_buy_retail per size. "
            "If M3+ (adj) > 0, up to 1 is reallocated to M1–2 (flow retail), remainder M3+ (adj) unchanged; "
            "see retail_m3_reallocated_to_m12. "
            "Flow F1–F{n} for online: LRM + F1 borrows from later flows when F1 would be 0 (uses float online buy before the int store). "
            "Dashboard ‘Qty buy’ matches *Product detail*: [Online] qty_buy_online + qty_retail_sold_m3_plus_adj (M3+ adj; "
            "F1..Fn) vs [Retail – per shop] in-store (M1-2) share of qty_buy_retail to shops in proportion to "
            "Flow Retail: qty_sold_retail_M12_adj (flow_retail_m12_adj). Same build_series/variant_metrics; no M3+ double count."
        ).format(n=nf),
        "purchase_fair_rule": (
            f"For each INBOUND line with received_date in [date_from,date_to]: "
            f"fair_€ = (qty_received × unit_ph_price) × min((date_to - received_date).days, {PURCHASE_FAIR_PAYBACK_DAYS}) / {PURCHASE_FAIR_PAYBACK_DAYS}. "
            f"nominal_€ = full line without time weight. at_a_glance uses fair for 'Total purchased (fair)' and T/O:T/P."
        ),
        "flow_suggestion": flow_suggestion,
        "at_a_glance": at_a_glance,
        "purchase_timeseries": purchase_timeseries,
        "purchase_lines_raw": purchase_lines_raw,
        "retail_purchase_lines_raw": retail_purchase_lines_raw,
        "purchase_note": (
            "central receipts (online): received_qty / qty_to_receive; store receipts (retail): "
            "received_qty_retail / qty_to_receive_retail — all mapped to the overview time axis."
        ),
        "product_card": product_card,
        "retail_shops": retail_shops,
        "retail_best_sizes": retail_best_sizes,
        "flow_retail_m12_by_shop": flow_retail_m12_by_shop,
        "retail_qty_buy_by_shop": retail_qty_buy_by_shop,
        "stock_summary": stock_summary,
        "artificial_growth_pct": round(ag_pct, 4),
        "num_flows": nf,
    }
    return serialize(out) if json_safe else out
