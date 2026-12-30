from __future__ import annotations

from app.db import AS_OF
import math
from collections import defaultdict
from datetime import date, datetime, timedelta
from enum import Enum
from typing import Any


class Grain(str, Enum):
    daily = "daily"
    weekly = "weekly"
    monthly = "monthly"
    since_fs_day = "since_fs_day"
    since_fs_week = "since_fs_week"
    since_fs_month = "since_fs_month"  # 30-day blocks from first sale


def is_calendar_grain(grain: Grain) -> bool:
    return grain in (Grain.daily, Grain.weekly, Grain.monthly)


FLOW_COUNT_MIN = 1
FLOW_COUNT_MAX = 6
FLOW_COUNT_DEFAULT = 3
# Stock snapshots only include in-stock rows; at most this many consecutive missing
# days between two in-stock snapshots are treated as an export gap (not OOS).
STOCK_EXPORT_GAP_MAX_DAYS = 3


def clamp_num_flows(num_flows: int) -> int:
    try:
        n = int(num_flows)
    except (TypeError, ValueError):
        n = FLOW_COUNT_DEFAULT
    return max(FLOW_COUNT_MIN, min(FLOW_COUNT_MAX, n))


def flow_qty_base_key(flow_index: int) -> str:
    return f"flow{int(flow_index)}_qty_base"


def flow_qty_key(flow_index: int) -> str:
    return f"flow{int(flow_index)}_qty"


def flow_pct_key(flow_index: int) -> str:
    return f"f{int(flow_index)}_pct"


def flow_days_key(flow_index: int) -> str:
    return f"flow_f{int(flow_index)}_days"


def _as_date(d: Any) -> date:
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    if isinstance(d, str):
        return date.fromisoformat(d[:10])
    raise TypeError(f"Expected date, got {type(d)}")


def week_key(d: date) -> date:
    """Monday as week start (ISO)."""
    return d - timedelta(days=d.weekday())


def month_key(d: date) -> date:
    return date(d.year, d.month, 1)


def bucket_date_fixed(d: date, grain: Grain) -> date:
    if grain == Grain.daily:
        return d
    if grain == Grain.weekly:
        return week_key(d)
    return month_key(d)


def enrich_sales_margin_pct(rows: list[dict[str, Any]]) -> None:
    """Set margin_pct = 100 * margin / turnover (0 if no turnover)."""
    for r in rows:
        m = float(r.get("margin") or 0)
        t = float(r.get("turnover") or 0)
        r["margin_pct"] = (100.0 * m / t) if t else 0.0


def aggregate_sales_daily(rows: list[dict[str, Any]], grain: Grain) -> list[dict[str, Any]]:
    """Sum qty, turnover, margin within calendar buckets."""
    buckets: dict[date, dict[str, float]] = defaultdict(
        lambda: {"qty_sold": 0.0, "turnover": 0.0, "margin": 0.0}
    )
    for r in rows:
        d = _as_date(r["d"])
        b = bucket_date_fixed(d, grain)
        buckets[b]["qty_sold"] += float(r["qty_sold"] or 0)
        buckets[b]["turnover"] += float(r["turnover"] or 0)
        buckets[b]["margin"] += float(r["margin"] or 0)
    out = [{"d": k, **v} for k, v in sorted(buckets.items(), key=lambda x: x[0])]
    enrich_sales_margin_pct(out)
    return out


def daily_totals_stock(rows: list[dict[str, Any]]) -> dict[date, dict[str, float]]:
    """Per calendar day: total stock qty and stock value (sum across warehouses/lines)."""
    by_day: dict[date, dict[str, float]] = defaultdict(
        lambda: {"stock_qty": 0.0, "stock_value": 0.0}
    )
    for r in rows:
        d = _as_date(r["d"])
        by_day[d]["stock_qty"] += float(r["stock"] or 0)
        by_day[d]["stock_value"] += float(r["stock_value"] or 0)
    return dict(by_day)


def stock_observation_keys(
    rows: list[dict[str, Any]],
    *,
    warehouse_code: str | None = None,
) -> set[tuple[date, int]]:
    """(calendar day, simple_id) pairs with at least one stock snapshot row."""
    out: set[tuple[date, int]] = set()
    wh = (warehouse_code or "").strip().upper()
    for r in rows:
        if wh and str(r.get("warehouse_code") or "").strip().upper() != wh:
            continue
        out.add((_as_date(r["d"]), int(r["simple_id"])))
    return out


def _calendar_days_inclusive(start: date, end: date) -> list[date]:
    out: list[date] = []
    cur = start
    while cur <= end:
        out.append(cur)
        cur += timedelta(days=1)
    return out


def _missing_stock_run_bounds(
    d: date,
    sid: int,
    observed: set[tuple[date, int]],
    d_min: date,
    d_max: date,
) -> tuple[date, date]:
    """Longest consecutive run of calendar days without a snapshot, containing ``d``."""
    run_start = d
    while run_start > d_min:
        prev_d = run_start - timedelta(days=1)
        if (prev_d, sid) in observed:
            break
        run_start -= timedelta(days=1)
    run_end = d
    while run_end < d_max:
        next_d = run_end + timedelta(days=1)
        if (next_d, sid) in observed:
            break
        run_end += timedelta(days=1)
    return run_start, run_end


def is_stock_export_gap_day(
    d: date,
    sid: int,
    stock_by_day_sid: dict[tuple[date, int], float],
    observed: set[tuple[date, int]],
    qty_by_day_sid: dict[tuple[date, int], float],
    *,
    d_min: date,
    d_max: date,
    oos_threshold_qty: float = 0.0,
    max_gap_days: int = STOCK_EXPORT_GAP_MAX_DAYS,
) -> bool:
    """
    True when a missing snapshot is likely a table/export gap rather than true OOS.

    The daily stock snapshot table only stores in-stock rows, so both export gaps and
    true OOS appear as missing rows. A missing day is classified as a gap when it sits
    in a short run (<= ``max_gap_days``) strictly between two in-stock snapshots with
    stock above the OOS threshold, and either:

    - the run is a single calendar day (isolated glitch), or
    - at least one day in the run had channel sales (stock was available to sell).

    Longer runs with zero sales are treated as true OOS (sold out until the next snapshot).
    """
    if (d, sid) in observed:
        return False

    run_start, run_end = _missing_stock_run_bounds(d, sid, observed, d_min, d_max)
    run_len = (run_end - run_start).days + 1
    if run_len > max_gap_days:
        return False

    day_before = run_start - timedelta(days=1)
    day_after = run_end + timedelta(days=1)
    if (day_before, sid) not in observed or (day_after, sid) not in observed:
        return False

    st_before = float(stock_by_day_sid.get((day_before, sid), 0.0))
    st_after = float(stock_by_day_sid.get((day_after, sid), 0.0))
    if st_before <= oos_threshold_qty or st_after <= oos_threshold_qty:
        return False

    if run_len == 1:
        return True

    run_sales = sum(
        float(qty_by_day_sid.get((rd, sid), 0.0))
        for rd in _calendar_days_inclusive(run_start, run_end)
    )
    return run_sales > 0.0


def is_size_oos_for_missed_sales(
    d: date,
    sid: int,
    stock_by_day_sid: dict[tuple[date, int], float],
    observed: set[tuple[date, int]],
    qty_by_day_sid: dict[tuple[date, int], float],
    *,
    d_min: date,
    d_max: date,
    oos_threshold_qty: float = 0.0,
    max_gap_days: int = STOCK_EXPORT_GAP_MAX_DAYS,
) -> bool:
    """
    OOS for missed-sales when snapshots only list in-stock rows.

    - Snapshot present and stock <= threshold → OOS
    - Missing row classified as export gap → not OOS
    - Other missing rows → OOS (no in-stock snapshot that day)
    """
    if (d, sid) in observed:
        return float(stock_by_day_sid.get((d, sid), 0.0)) <= oos_threshold_qty

    if is_stock_export_gap_day(
        d,
        sid,
        stock_by_day_sid,
        observed,
        qty_by_day_sid,
        d_min=d_min,
        d_max=d_max,
        oos_threshold_qty=oos_threshold_qty,
        max_gap_days=max_gap_days,
    ):
        return False

    return True


def aggregate_stock_daily(
    daily_totals: dict[date, dict[str, float]], grain: Grain
) -> list[dict[str, Any]]:
    """Stock: last day in bucket (not sum of days). Value uses same day's totals."""
    if grain == Grain.daily:
        return [
            {"d": d, "stock_qty": v["stock_qty"], "stock_value": v["stock_value"]}
            for d, v in sorted(daily_totals.items(), key=lambda x: x[0])
        ]
    buckets: dict[date, list[date]] = defaultdict(list)
    for d in daily_totals:
        buckets[bucket_date_fixed(d, grain)].append(d)
    out: list[dict[str, Any]] = []
    for b_start, days in sorted(buckets.items(), key=lambda x: x[0]):
        last_d = max(days)
        v = daily_totals[last_d]
        out.append(
            {
                "d": b_start,
                "stock_asof": last_d.isoformat(),
                "stock_qty": v["stock_qty"],
                "stock_value": v["stock_value"],
            }
        )
    return out


def since_fs_day_index(first: date | None, d: date) -> int | None:
    if first is None:
        return None
    return (d - first).days


def series_since_fs_daily(
    sales_agg: list[dict[str, Any]],
    stock_agg: list[dict[str, Any]],
    first: date | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Remap `d` to `since_fs` (day index). Skip if first is None."""
    if first is None:
        return [], []

    s_rows = []
    for r in sales_agg:
        d = r["d"] if isinstance(r["d"], date) else _as_date(r["d"])
        idx = since_fs_day_index(first, d)
        if idx is not None and idx >= 0:
            row: dict[str, Any] = {
                "since_fs": idx,
                "qty_sold": r["qty_sold"],
                "turnover": r["turnover"],
                "margin": r["margin"],
            }
            if "qty_sold_adjusted" in r:
                row["qty_sold_adjusted"] = r["qty_sold_adjusted"]
            s_rows.append(row)
    enrich_sales_margin_pct(s_rows)
    s_rows.sort(key=lambda x: x["since_fs"])

    st_rows = []
    for r in stock_agg:
        d = r["d"] if isinstance(r["d"], date) else _as_date(r["d"])
        idx = since_fs_day_index(first, d)
        if idx is not None and idx >= 0:
            st_rows.append(
                {
                    "since_fs": idx,
                    "stock_qty": r["stock_qty"],
                    "stock_value": r.get("stock_value"),
                }
            )
    st_rows.sort(key=lambda x: x["since_fs"])
    return s_rows, st_rows


def since_fs_weekly_blocks(
    sales_daily_rows: list[dict[str, Any]],
    stock_daily_totals: dict[date, dict[str, float]],
    first: date | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Every 7 days since first sale: bucket index w where since_fs in [w*7, w*7+6]."""
    if first is None:
        return [], []

    # Sum sales per week block
    def _w0() -> dict[str, float]:
        return {
            "qty_sold": 0.0,
            "turnover": 0.0,
            "margin": 0.0,
            "qty_sold_adjusted": 0.0,
        }

    sales_w: dict[int, dict[str, float]] = defaultdict(_w0)
    for r in sales_daily_rows:
        d = _as_date(r["d"])
        idx = since_fs_day_index(first, d)
        if idx is None or idx < 0:
            continue
        w = idx // 7
        sales_w[w]["qty_sold"] += float(r["qty_sold"] or 0)
        sales_w[w]["turnover"] += float(r["turnover"] or 0)
        sales_w[w]["margin"] += float(r["margin"] or 0)
        sales_w[w]["qty_sold_adjusted"] += float(r.get("qty_sold_adjusted") or 0)

    # Stock: last day of block (max day in range)
    stock_w: dict[int, dict[str, Any]] = {}
    for d, v in daily_totals_sorted(stock_daily_totals):
        idx = since_fs_day_index(first, d)
        if idx is None or idx < 0:
            continue
        w = idx // 7
        if w not in stock_w or d > stock_w[w]["_d"]:
            stock_w[w] = {
                "_d": d,
                "since_fs_week": w,
                "stock_qty": v["stock_qty"],
                "stock_value": v["stock_value"],
            }

    sales_out = [
        {"since_fs_week": w, **{k: v for k, v in vals.items()}}
        for w, vals in sorted(sales_w.items(), key=lambda x: x[0])
    ]
    stock_out = [
        {"since_fs_week": w, "stock_qty": data["stock_qty"], "stock_value": data["stock_value"]}
        for w, data in sorted(stock_w.items(), key=lambda x: x[0])
    ]
    enrich_sales_margin_pct(sales_out)
    return sales_out, stock_out


def since_fs_monthly_blocks(
    sales_daily_rows: list[dict[str, Any]],
    stock_daily_totals: dict[date, dict[str, float]],
    first: date | None,
    block_days: int = 30,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Blocks of `block_days` days since first sale (month ≈ 30)."""
    if first is None:
        return [], []

    def _m0() -> dict[str, float]:
        return {
            "qty_sold": 0.0,
            "turnover": 0.0,
            "margin": 0.0,
            "qty_sold_adjusted": 0.0,
        }

    sales_m: dict[int, dict[str, float]] = defaultdict(_m0)
    for r in sales_daily_rows:
        d = _as_date(r["d"])
        idx = since_fs_day_index(first, d)
        if idx is None or idx < 0:
            continue
        m = idx // block_days
        sales_m[m]["qty_sold"] += float(r["qty_sold"] or 0)
        sales_m[m]["turnover"] += float(r["turnover"] or 0)
        sales_m[m]["margin"] += float(r["margin"] or 0)
        sales_m[m]["qty_sold_adjusted"] += float(r.get("qty_sold_adjusted") or 0)

    stock_m: dict[int, dict[str, Any]] = {}
    for d, v in daily_totals_sorted(stock_daily_totals):
        idx = since_fs_day_index(first, d)
        if idx is None or idx < 0:
            continue
        mb = idx // block_days
        if mb not in stock_m or d > stock_m[mb]["_d"]:
            stock_m[mb] = {
                "_d": d,
                "since_fs_month": mb,
                "stock_qty": v["stock_qty"],
                "stock_value": v["stock_value"],
            }

    sales_out = [
        {"since_fs_month": k, **vals}
        for k, vals in sorted(sales_m.items(), key=lambda x: x[0])
    ]
    enrich_sales_margin_pct(sales_out)
    stock_out = [
        {
            "since_fs_month": k,
            "stock_qty": data["stock_qty"],
            "stock_value": data["stock_value"],
        }
        for k, data in sorted(stock_m.items(), key=lambda x: x[0])
    ]
    return sales_out, stock_out


def daily_totals_sorted(daily_totals: dict[date, dict[str, float]]):
    return sorted(daily_totals.items(), key=lambda x: x[0])


def _weekly_margin_and_turnover(sales_raw: list[dict[str, Any]]) -> tuple[dict[date, float], dict[date, float]]:
    """ISO week start -> summed margin, summed turnover."""
    week_m: dict[date, float] = defaultdict(float)
    week_t: dict[date, float] = defaultdict(float)
    for r in sales_raw:
        d = _as_date(r["d"])
        wk = week_key(d)
        week_m[wk] += float(r.get("margin") or 0)
        week_t[wk] += float(r.get("turnover") or 0)
    return dict(week_m), dict(week_t)


def iso_week_achieved_margin_pct(
    week_m: dict[date, float],
    week_t: dict[date, float],
    iso_week_start: date,
) -> float | None:
    """
    Blended channel margin % for a calendar ISO week: 100 * sum(m) / sum(t) for that week.
    None if the week has no turnover in that channel.
    """
    t_w = float(week_t.get(iso_week_start, 0.0))
    if t_w <= 0.0:
        return None
    return 100.0 * float(week_m.get(iso_week_start, 0.0)) / t_w


def online_iso_week_achieved_margin_pct(
    week_m: dict[date, float],
    week_t: dict[date, float],
    iso_week_start: date,
) -> float | None:
    """Alias for :func:`iso_week_achieved_margin_pct` (online weekly margin rows)."""
    return iso_week_achieved_margin_pct(week_m, week_t, iso_week_start)


def margin_floor_qty_sold_multiplier(
    weekly_achieved_margin_pct: float | None,
    margin_floor_threshold_pct: float,
) -> float:
    """
    **Central rule** for *Qty sold adj.*: weight daily quantity by that channel's ISO-week margin vs.
    the margin floor **T** (the same *Weekly margin % floor* as missed sales, 0–100).
    - If **T ≤ 0** → 1.0 (no down-weight; leave interpretation to callers).
    - If **achieved** is *None* (no channel sales that ISO week) → 0.0
    - If **a** < T/3 → 0.0
    - If T/3 ≤ **a** < T → a / T
    - If **a** ≥ T → 1.0
    (a, T are the same kind of percentage: 0 = 0 %, 40 = 40 %)
    """
    t = float(margin_floor_threshold_pct)
    if t <= 0.0:
        return 1.0
    if weekly_achieved_margin_pct is None:
        return 0.0
    a = float(weekly_achieved_margin_pct)
    t_lo = t / 3.0
    if a < t_lo:
        return 0.0
    if a >= t:
        return 1.0
    return a / t


def apply_margin_floor_to_qty(q: float, m: float) -> float:
    """Apply margin-floor multiplier to **non-negative** qty; negative `qty_sold` is left unchanged."""
    x = float(q or 0.0)
    if x < 0.0:
        return x
    return x * m


def margin_floor_by_day(
    all_days: list[date],
    week_m: dict[date, float],
    week_t: dict[date, float],
    margin_floor_threshold_pct: float,
) -> dict[date, float]:
    out: dict[date, float] = {}
    for d in all_days:
        wk = week_key(d)
        wm = iso_week_achieved_margin_pct(week_m, week_t, wk)
        out[d] = margin_floor_qty_sold_multiplier(wm, margin_floor_threshold_pct)
    return out


def largest_remainder_split(total: int, pcts: list[float]) -> list[int]:
    """Split nonnegative ``total`` into integer parts by percentage weights (sum ~100)."""
    t = int(total)
    n = len(pcts)
    if t <= 0 or n == 0:
        return [0] * n
    s = sum(float(p) for p in pcts)
    if s <= 0.0:
        base = t // n
        rem = t - base * n
        out = [base] * n
        for i in range(rem):
            out[i] += 1
        return out
    raw = [t * float(p) / 100.0 for p in pcts]
    floors = [math.floor(x) for x in raw]
    rem = t - sum(floors)
    fracs = sorted([(raw[i] - floors[i], i) for i in range(n)], key=lambda x: -x[0])
    out = floors[:]
    for i in range(int(rem)):
        out[fracs[i][1]] += 1
    return out


def largest_remainder_split3(total: int, p1: float, p2: float, p3: float) -> tuple[int, int, int]:
    """Split nonnegative `total` into three integer parts by percentages p1, p2, p3 (sum to ~100)."""
    a, b, c = largest_remainder_split(total, [p1, p2, p3])
    return (a, b, c)


def apply_last_flow_share_cap(
    pcts: list[float], last_max_percent: float | None
) -> list[float]:
    """
    Cap the **last flow** share of the (already normalized) percentage mix.

    Excess is split between earlier flows in proportion to their pre-cap shares.
    """
    if not pcts:
        return []
    if last_max_percent is None:
        return [float(p) for p in pcts]
    cap = float(last_max_percent)
    if cap < 0.0:
        return [float(p) for p in pcts]
    s0 = sum(float(p) for p in pcts)
    if s0 <= 0.0:
        share = 100.0 / len(pcts)
        return [share] * len(pcts)
    normed = [100.0 * float(p) / s0 for p in pcts]
    if len(normed) == 1:
        return [100.0]
    last = len(normed) - 1
    if normed[last] <= cap + 1e-6:
        return normed
    ex = normed[last] - cap
    normed[last] = cap
    pool = sum(normed[:last])
    if pool > 1e-9:
        for i in range(last):
            normed[i] = normed[i] + ex * normed[i] / pool
    else:
        share = ex / last if last > 0 else 0.0
        for i in range(last):
            normed[i] = normed[i] + share
    s2 = sum(normed)
    if s2 <= 0.0:
        return normed
    return [100.0 * p / s2 for p in normed]


def apply_f3_share_cap(
    p1: float, p2: float, p3: float, f3_max_percent: float | None
) -> tuple[float, float, float]:
    a, b, c = apply_last_flow_share_cap([p1, p2, p3], f3_max_percent)
    return a, b, c


def f1_borrow_from_later_flows(flows: list[int]) -> list[int]:
    """
    After LRM, ensure no online buy sits only in later flows with F1 empty: move 1+ from
    last flows backwards into F1. Sum unchanged.
    """
    if not flows:
        return []
    out = [int(x) for x in flows]
    while out[0] == 0 and any(x > 0 for x in out[1:]):
        moved = False
        for i in range(len(out) - 1, 0, -1):
            if out[i] > 0:
                out[0] += 1
                out[i] -= 1
                moved = True
                break
        if not moved:
            break
    return out


def f1_borrow_from_f3_then_f2(
    a: int, b: int, c: int
) -> tuple[int, int, int]:
    x, y, z = f1_borrow_from_later_flows([a, b, c])
    return x, y, z


def split_flow_qty_for_variant_n(
    qty_buy_online: float,
    qty_retail_m3_plus_adj: float,
    flow_pcts: list[float],
) -> list[int]:
    """
    Split online buy across flows; M3+ retail (adj) is added to **F1** only.
    """
    m3i = int(round(qty_retail_m3_plus_adj))
    qn = int(round(qty_buy_online))
    nf = len(flow_pcts)
    if nf <= 0:
        return []
    if qn < 0:
        out = [0] * nf
        out[0] = m3i
        return out
    parts = largest_remainder_split(qn, flow_pcts)
    parts = f1_borrow_from_later_flows(parts)
    parts[0] += m3i
    return parts


def split_flow_qty_for_variant(
    qty_buy_online: float,
    qty_retail_m3_plus_adj: float,
    f1_pct: float,
    f2_pct: float,
    f3_pct: float,
) -> tuple[int, int, int]:
    parts = split_flow_qty_for_variant_n(
        qty_buy_online, qty_retail_m3_plus_adj, [f1_pct, f2_pct, f3_pct]
    )
    return (parts[0], parts[1], parts[2])


def retail_m3_reallocate_to_flow_retail_m12(
    m1_adj: float, m3_plus_adj: float
) -> tuple[float, float, float]:
    """
    If M3+ (adj) > 0 for a size, move up to 1.0 of it into the M1–2 (flow retail) bucket; remainder M3+ goes
    to F1 with the online F1 part (same `qty_buy_retail` total).
    Returns (m1_adj', m3_plus_adj', reallocated_amount).
    """
    if m3_plus_adj <= 0.0:
        return m1_adj, m3_plus_adj, 0.0
    r = min(1.0, m3_plus_adj)
    return m1_adj + r, m3_plus_adj - r, r


def enrich_sales_daily_with_qty_sold_adj(
    sales_calendar_daily: list[dict[str, Any]],
    week_m: dict[date, float],
    week_t: dict[date, float],
    margin_floor_threshold_pct: float,
) -> list[dict[str, Any]]:
    """
    Copy of calendar-**daily** `aggregate_sales_daily(..., daily)` rows, with `qty_sold_adjusted` added
    (same dates and `qty_sold`); factor from `margin_floor_qty_sold_multiplier` using the channel's
    `week_m` / `week_t` (online or retail, depending on caller).
    Negative `qty_sold` is stored unchanged in `qty_sold_adjusted` (no margin-floor weighting).
    """
    out: list[dict[str, Any]] = []
    for r in sales_calendar_daily:
        d = r["d"] if isinstance(r["d"], date) else _as_date(r["d"])
        wk = week_key(d)
        wm = iso_week_achieved_margin_pct(week_m, week_t, wk)
        m = margin_floor_qty_sold_multiplier(wm, margin_floor_threshold_pct)
        q = float(r.get("qty_sold", 0) or 0)
        row = dict(r)
        row["qty_sold_adjusted"] = round(apply_margin_floor_to_qty(q, m), 4)
        out.append(row)
    return out


def sum_qty_sold_adj_by_grain(
    sales_daily_enriched: list[dict[str, Any]],
    grain: Grain,
) -> dict[date, float]:
    """Map bucket start date (same as `bucket_date_fixed`) -> sum of `qty_sold_adjusted` in that bucket."""
    by_b: dict[date, float] = defaultdict(float)
    for r in sales_daily_enriched:
        d = r["d"] if isinstance(r["d"], date) else _as_date(r["d"])
        b = bucket_date_fixed(d, grain)
        by_b[b] += float(r.get("qty_sold_adjusted", 0) or 0)
    return dict(by_b)


def merge_qty_sold_adj_into_bucketed_sales(
    sales_agg: list[dict[str, Any]],
    adj_sums: dict[date, float],
) -> None:
    """In-place: set `qty_sold_adjusted` on each bucket using `d` = bucket start (aligns with `sum_qty_sold_adj_by_grain`)."""
    for r in sales_agg:
        d = r["d"] if isinstance(r["d"], date) else _as_date(r["d"])
        v = float(adj_sums.get(d, 0.0) or 0.0)
        r["qty_sold_adjusted"] = round(v, 4)


def _weekly_margin_pct_by_week(sales_raw: list[dict[str, Any]]) -> dict[date, float]:
    week_m, week_t = _weekly_margin_and_turnover(sales_raw)
    out: dict[date, float] = {}
    for wk in week_m:
        t = week_t[wk]
        out[wk] = (100.0 * week_m[wk] / t) if t else 0.0
    return out


def _week_starts_in_range(d_min: date, d_max: date) -> list[date]:
    out: list[date] = []
    seen: set[date] = set()
    cur = d_min
    while cur <= d_max:
        wk = week_key(cur)
        if wk not in seen:
            seen.add(wk)
            out.append(wk)
        cur += timedelta(days=1)
    return sorted(out)


def _weekly_gate_with_carry_forward(
    sales_raw: list[dict[str, Any]],
    d_min: date,
    d_max: date,
    margin_threshold_pct: float,
) -> tuple[dict[date, bool], list[dict[str, Any]]]:
    """
    For each ISO week in [d_min, d_max]: if the week has sales, gate = (margin% >= threshold).
    If the week has **no** sales, gate = last gate from the most recent week that **had** sales
    (carry forward). Weeks before any sale gate to False.
    """
    week_m, week_t = _weekly_margin_and_turnover(sales_raw)
    weeks = _week_starts_in_range(d_min, d_max)
    gate: dict[date, bool] = {}
    rows: list[dict[str, Any]] = []
    last_gate_from_week_with_sales: bool | None = None

    for wk in weeks:
        t = float(week_t.get(wk, 0.0))
        m = float(week_m.get(wk, 0.0))
        if t > 0:
            wm = 100.0 * m / t
            ok = wm >= margin_threshold_pct
            last_gate_from_week_with_sales = ok
            gate[wk] = ok
            rows.append(
                {
                    "week_start": wk.isoformat(),
                    "weekly_margin_pct": round(wm, 4),
                    "had_sales": True,
                    "missed_sales_counted": ok,
                    "gate_carry_forward": False,
                }
            )
        else:
            ok = last_gate_from_week_with_sales if last_gate_from_week_with_sales is not None else False
            gate[wk] = ok
            rows.append(
                {
                    "week_start": wk.isoformat(),
                    "weekly_margin_pct": None,
                    "had_sales": False,
                    "missed_sales_counted": ok,
                    "gate_carry_forward": True,
                }
            )

    return gate, rows


def int_qty_buy_online(adj: float, missed: float) -> int:
    """Integer online buy: round adj and missed separately, then add (matches At a glance)."""
    return int(round(float(adj))) + int(round(float(missed)))


def int_qty_buy_retail(m12_adj: float, m3_adj: float) -> int:
    """Integer retail buy: round M1–2 and M3+ (adj.) separately, then add."""
    return int(round(float(m12_adj))) + int(round(float(m3_adj)))


def int_qty_buy_online_total(adj_sum: float, missed_sum: float) -> int:
    """SKU-level online buy from summed per-size adj / missed (At a glance)."""
    return int(round(float(adj_sum))) + int(round(float(missed_sum)))


def effective_window_day_count(period_from: date, period_to: date, first_sale: date | None) -> int:
    """
    Inclusive calendar days in the analysis window: from max(period_from, first_sale) through period_to.
    If first_sale is None, uses period_from. Matches ``service._total_days_metric`` / at_a_glance total_days.
    """
    if period_to < period_from:
        period_from, period_to = period_to, period_from
    start = period_from
    if first_sale is not None:
        start = max(period_from, first_sale)
    if start > period_to:
        return 0
    return (period_to - start).days + 1


def flow_bucket_lengths(n_total: int, num_flows: int) -> list[int]:
    """Split ``n_total`` into ``num_flows`` near-equal integer spans; remainder to earlier flows."""
    n = max(0, int(n_total))
    nf = clamp_num_flows(num_flows)
    if nf <= 0:
        return [0]
    if n <= 0:
        return [0] * nf
    q, r = divmod(n, nf)
    return [q + (1 if i < r else 0) for i in range(nf)]


def flow_third_lengths(n: int) -> tuple[int, int, int]:
    """Split n into three near-equal integer spans (remainder goes to F1, then F2)."""
    l1, l2, l3 = flow_bucket_lengths(n, 3)
    return (l1, l2, l3)


def _flow_bucket_index(
    first_sale: date | None,
    period_from: date,
    d: date,
    n_total: int,
    num_flows: int,
) -> int:
    """
    Day index from effective first (first_sale or period_from). Maps to flow bucket 0..num_flows-1.
    Pre–first-sale days map to the last flow. If n_total <= 0, all in-window days map to last flow.
    """
    nf = clamp_num_flows(num_flows)
    last = nf - 1
    if first_sale is not None:
        idx = (d - first_sale).days
    else:
        idx = (d - period_from).days
    if idx < 0:
        return last
    if n_total <= 0:
        return last
    lengths = flow_bucket_lengths(n_total, nf)
    cum = 0
    for i, ln in enumerate(lengths):
        cum += ln
        if idx < cum:
            return i
    return last


def _flow_bucket_equal_thirds(
    first_sale: date | None, period_from: date, d: date, n_total: int
) -> int:
    return _flow_bucket_index(first_sale, period_from, d, n_total, 3)


def _sum_sid_flow_bucket_values(
    all_days: list[date],
    period_from: date,
    period_to: date,
    first_sale: date | None,
    flow_effective_days: int,
    num_flows: int,
    day_value_fn,
) -> list[float]:
    """Sum per-day values into the first ``num_flows - 1`` flow buckets; last flow is residual."""
    nf = clamp_num_flows(num_flows)
    buckets = [0.0] * max(0, nf - 1)
    for d in all_days:
        if not (period_from <= d <= period_to):
            continue
        b = _flow_bucket_index(first_sale, period_from, d, flow_effective_days, nf)
        if b < nf - 1:
            buckets[b] += float(day_value_fn(d))
    return buckets


def _sum_online_sid_flow_buckets(
    qty_online_ds: dict[tuple[date, int], float],
    sid: int,
    all_days: list[date],
    period_from: date,
    period_to: date,
    first_sale: date | None,
    flow_effective_days: int,
    num_flows: int = 3,
) -> list[float]:
    return _sum_sid_flow_bucket_values(
        all_days,
        period_from,
        period_to,
        first_sale,
        flow_effective_days,
        num_flows,
        lambda d: float(qty_online_ds.get((d, sid), 0.0)),
    )


def _sum_missed_sid_flow_buckets(
    daily_missed_by_sid: dict[date, dict[int, float]],
    gate_by_week: dict[date, bool],
    sid: int,
    all_days: list[date],
    period_from: date,
    period_to: date,
    first_sale: date | None,
    flow_effective_days: int,
    num_flows: int = 3,
) -> list[float]:
    def _day_val(d: date) -> float:
        raw = float(daily_missed_by_sid.get(d, {}).get(sid, 0.0))
        if not gate_by_week.get(week_key(d), False):
            return 0.0
        return raw

    return _sum_sid_flow_bucket_values(
        all_days,
        period_from,
        period_to,
        first_sale,
        flow_effective_days,
        num_flows,
        _day_val,
    )


def _sum_online_adj_sid_flow_buckets(
    qty_online_ds: dict[tuple[date, int], float],
    m_floor: dict[date, float],
    sid: int,
    all_days: list[date],
    period_from: date,
    period_to: date,
    first_sale: date | None,
    flow_effective_days: int,
    num_flows: int = 3,
) -> list[float]:
    """Margin-floor-adjusted online qty in the first ``num_flows - 1`` flow buckets."""
    return _sum_sid_flow_bucket_values(
        all_days,
        period_from,
        period_to,
        first_sale,
        flow_effective_days,
        num_flows,
        lambda d: apply_margin_floor_to_qty(
            float(qty_online_ds.get((d, sid), 0.0)), m_floor.get(d, 0.0)
        ),
    )


def _flow_suggestion_interval_fields(
    effective_flow_days: int, num_flows: int = 3
) -> dict[str, Any]:
    nf = clamp_num_flows(num_flows)
    lengths = flow_bucket_lengths(effective_flow_days, nf)
    parts: list[str] = []
    for i, ln in enumerate(lengths, start=1):
        parts.append(f"F{i} = {ln} day(s)")
    note = (
        f"Flow time split uses total_days = {effective_flow_days} (inclusive days from "
        f"max(date_from, first_day_on_sale) through date_to; "
        + "; ".join(parts)
        + " (integer division; extra days go to earlier flows)."
    )
    if effective_flow_days <= 0:
        note = (
            "Flow time split uses total_days = 0 (no inclusive days in the effective window); "
            + "; ".join(f"F{i} = 0 day(s)" for i in range(1, nf + 1))
            + "; in-window sales/missed are attributed to the last flow for the flow model."
        )
    out: dict[str, Any] = {
        "flow_effective_total_days": int(effective_flow_days),
        "flow_bucket_lengths": [int(x) for x in lengths],
        "num_flows": nf,
        "flow_f123_interval_note": note,
    }
    for i, ln in enumerate(lengths, start=1):
        out[flow_days_key(i)] = int(ln)
    return out


def aggregate_flow_suggestion_from_variant_metrics(
    variant_metrics: list[dict[str, Any]],
    *,
    effective_flow_days: int = 0,
    num_flows: int = 3,
) -> dict[str, Any]:
    """
    Suggested global F1..Fn %: model bases (online+missed **only**) vs **sum(qty_buy_online)**.
    """
    nf = clamp_num_flows(num_flows)
    lengths = flow_bucket_lengths(effective_flow_days, nf)
    labels: dict[str, str] = {}
    for i in range(1, nf + 1):
        if i < nf:
            labels[f"f{i}"] = (
                f"F{i}: adj online (bucket {i}, {lengths[i - 1]} day(s)) + missed in same span"
            )
        else:
            labels[f"f{i}"] = (
                f"F{i}: remaining online buy (last bucket + rounding)"
            )
    interval = _flow_suggestion_interval_fields(effective_flow_days, nf)
    share = round(100.0 / nf, 2)
    empty_totals = {
        "qty_buy_total": 0.0,
        "qty_buy_online": 0.0,
    }
    for i in range(1, nf + 1):
        empty_totals[flow_qty_base_key(i)] = 0.0
    if not variant_metrics:
        out: dict[str, Any] = {
            "totals": empty_totals,
            "window_labels": labels,
            "formula": (
                f"F1..F{nf} model bases split the effective window into {nf} near-equal day spans; "
                f"F{nf} = qty_buy_online − sum(F1..F{nf - 1}). "
                "Suggested % = (sum Fk bases) / (sum qty_buy_online) × 100."
            ),
            **interval,
        }
        for i in range(1, nf + 1):
            out[flow_pct_key(i)] = share
        return out

    base_totals = [
        sum(float(v.get(flow_qty_base_key(i)) or 0.0) for v in variant_metrics)
        for i in range(1, nf + 1)
    ]
    tb = sum(float(v.get("qty_buy_total") or 0.0) for v in variant_metrics)
    tbo = sum(float(v.get("qty_buy_online") or 0.0) for v in variant_metrics)
    if tbo <= 0:
        pcts = [100.0 / nf] * nf
    else:
        pcts = [100.0 * base_totals[i - 1] / tbo for i in range(1, nf + 1)]

    totals = {
        "qty_buy_total": round(tb, 4),
        "qty_buy_online": round(tbo, 4),
    }
    for i in range(1, nf + 1):
        totals[flow_qty_base_key(i)] = round(base_totals[i - 1], 4)

    span_parts = [
        f"F{i} = bucket {i} ({lengths[i - 1]} day(s))" for i in range(1, nf)
    ]
    formula = (
        f"F1..F{nf - 1} = margin-adj. online + missed in their time buckets ({'; '.join(span_parts)}); "
        f"F{nf} = qty_buy_online (online adj + missed) − sum(F1..F{nf - 1}). "
        "Retail is excluded from the model % (see `qty_buy_online`). "
        "Suggested % = (sum Fk bases) / (sum qty_buy_online) × 100."
    )

    out = {
        "totals": totals,
        "window_labels": labels,
        "formula": formula,
        **interval,
    }
    for i in range(1, nf + 1):
        out[flow_pct_key(i)] = round(pcts[i - 1], 2)
    return out


def sid_totals_from_sales_raw(sales_raw: list[dict[str, Any]]) -> dict[int, dict[str, float]]:
    """Per simple_id: summed qty_sold, qty_sold_in_bundle, turnover, margin (period totals)."""
    agg: dict[int, dict[str, float]] = defaultdict(
        lambda: {"qty_sold": 0.0, "qty_sold_in_bundle": 0.0, "turnover": 0.0, "margin": 0.0}
    )
    for r in sales_raw:
        sid = int(r["simple_id"])
        q = float(r.get("qty_sold") or 0)
        agg[sid]["qty_sold"] += q
        if int(r.get("sold_in_bundle") or 0):
            agg[sid]["qty_sold_in_bundle"] += q
        agg[sid]["turnover"] += float(r.get("turnover") or 0)
        agg[sid]["margin"] += float(r.get("margin") or 0)
    return dict(agg)


def qty_sold_in_bundle_from_sales_raw(sales_raw: list[dict[str, Any]]) -> float:
    """SKU-level units sold as part of a bundle (``bundle_product_id`` set)."""
    return sum(
        float(r.get("qty_sold") or 0)
        for r in sales_raw
        if int(r.get("sold_in_bundle") or 0)
    )


def _margin_pct(m: float, t: float) -> float:
    return (100.0 * m / t) if t else 0.0


# Split retail sales vs **first_day_on_sale**: first `RETAIL_DAYS_M1_2` calendar days vs after.
RETAIL_DAYS_M1_2: int = 60


def _retail_effective_first_sale(
    first_sale: date | None, period_from: date
) -> date:
    """If product first sale is unknown, align with other metrics: day index from **period start**."""
    return first_sale if first_sale is not None else period_from


def _retail_qty_split_by_first_sale(
    qty_retail_ds: dict[tuple[date, int], float],
    sid: int,
    all_days: list[date],
    first_sale: date | None,
    period_from: date,
    *,
    early_end_day_excl: int = RETAIL_DAYS_M1_2,
) -> tuple[float, float]:
    """
    (qty in days [0, early_end_day_excl) since **effective** first day, qty in [early_end_day_excl, ∞)).
    `first_sale` **None** → use `period_from` (same idea as F-buckets when `first_day_on_sale` is missing).
    """
    fs = _retail_effective_first_sale(first_sale, period_from)
    a = 0.0
    b = 0.0
    for d in all_days:
        if d < fs:
            continue
        day_idx = (d - fs).days
        q = float(qty_retail_ds.get((d, sid), 0.0) or 0.0)
        if day_idx < int(early_end_day_excl):
            a += q
        else:
            b += q
    return a, b


def _retail_qty_split_by_first_sale_adj(
    qty_retail_ds: dict[tuple[date, int], float],
    m_floor: dict[date, float],
    sid: int,
    all_days: list[date],
    first_sale: date | None,
    period_from: date,
    *,
    early_end_day_excl: int = RETAIL_DAYS_M1_2,
) -> tuple[float, float]:
    """M1-2 / M3+ using **margin-floor-adjusted** retail per day (same day windows as raw split)."""
    fs = _retail_effective_first_sale(first_sale, period_from)
    a = 0.0
    b = 0.0
    for d in all_days:
        if d < fs:
            continue
        day_idx = (d - fs).days
        q_raw = float(qty_retail_ds.get((d, sid), 0.0) or 0.0)
        qx = apply_margin_floor_to_qty(q_raw, m_floor.get(d, 0.0))
        if day_idx < int(early_end_day_excl):
            a += qx
        else:
            b += qx
    return a, b


def _build_variant_metrics(
    eans: list[dict[str, Any]],
    qty_ds: dict[tuple[date, int], float],
    stock_ds: dict[tuple[date, int], float],
    all_days: list[date],
    daily_missed_by_sid: dict[date, dict[int, float]],
    gate_by_week: dict[date, bool],
    sids: list[int],
    sales_online_raw: list[dict[str, Any]],
    period_from: date,
    period_to: date,
    first_sale: date | None,
    week_m: dict[date, float],
    week_t: dict[date, float],
    margin_floor_threshold_pct: float,
    sales_retail_raw: list[dict[str, Any]],
    sales_offline_raw: list[dict[str, Any]] | None = None,
    *,
    shop_group: str = "online",
    sku: str,
    conf_id: int,
    sid_totals_online: dict[int, dict[str, float]],
    sid_totals_retail: dict[int, dict[str, float]],
    flow_effective_days: int,
    num_flows: int = 3,
    sid_totals_offline: dict[int, dict[str, float]] | None = None,
    stock_observed: set[tuple[date, int]] | None = None,
    oos_threshold_qty: float = 0.0,
) -> list[dict[str, Any]]:
    qty_online_ds: dict[tuple[date, int], float] = defaultdict(float)
    for r in sales_online_raw:
        d = _as_date(r["d"])
        if period_from <= d <= period_to:
            qty_online_ds[(d, int(r["simple_id"]))] += float(r.get("qty_sold") or 0)

    qty_retail_ds: dict[tuple[date, int], float] = defaultdict(float)
    for r in sales_retail_raw:
        d = _as_date(r["d"])
        if period_from <= d <= period_to:
            qty_retail_ds[(d, int(r["simple_id"]))] += float(r.get("qty_sold") or 0)

    qty_offline_ds: dict[tuple[date, int], float] = defaultdict(float)
    for r in sales_offline_raw or []:
        d = _as_date(r["d"])
        if period_from <= d <= period_to:
            qty_offline_ds[(d, int(r["simple_id"]))] += float(r.get("qty_sold") or 0)

    m_floor_online = margin_floor_by_day(all_days, week_m, week_t, margin_floor_threshold_pct)
    week_m_retail, week_t_retail = _weekly_margin_and_turnover(sales_retail_raw)
    m_floor_retail = margin_floor_by_day(
        all_days, week_m_retail, week_t_retail, margin_floor_threshold_pct
    )
    sg = shop_group.lower().strip()
    by_sid_meta = {int(e["simp_id"]): e for e in eans}
    nf = clamp_num_flows(num_flows)
    out: list[dict[str, Any]] = []
    _today = AS_OF
    for sid in sids:
        qty_channel = sum(float(qty_ds.get((d, sid), 0.0)) for d in all_days)
        if sg == "offline":
            qty_sold_adj = sum(float(qty_ds.get((d, sid), 0.0)) for d in all_days)
        else:
            m_floor_channel = m_floor_retail if sg == "retail" else m_floor_online
            qty_sold_adj = sum(
                apply_margin_floor_to_qty(float(qty_ds.get((d, sid), 0.0)), m_floor_channel[d])
                for d in all_days
            )
        qty_online_adj = sum(
            apply_margin_floor_to_qty(float(qty_online_ds.get((d, sid), 0.0)), m_floor_online[d])
            for d in all_days
        )
        qty_retail_adj = sum(
            apply_margin_floor_to_qty(float(qty_retail_ds.get((d, sid), 0.0)), m_floor_retail[d])
            for d in all_days
        )
        oos_days = 0
        d_lo = all_days[0] if all_days else period_from
        d_hi = all_days[-1] if all_days else period_to
        for d in all_days:
            # OOS day counts: exclude today (incomplete day), future days, and pre–first-sale days.
            if d >= _today:
                continue
            if first_sale is not None and d < first_sale:
                continue
            if stock_observed is not None:
                if is_size_oos_for_missed_sales(
                    d,
                    sid,
                    stock_ds,
                    stock_observed,
                    qty_ds,
                    d_min=d_lo,
                    d_max=d_hi,
                    oos_threshold_qty=oos_threshold_qty,
                ):
                    oos_days += 1
            elif float(stock_ds.get((d, sid), 0.0)) <= 0:
                oos_days += 1
        stock_last = float(stock_ds.get((all_days[-1], sid), 0.0)) if all_days else 0.0
        missed_raw = sum(float(daily_missed_by_sid.get(d, {}).get(sid, 0.0)) for d in all_days)
        missed_est = sum(
            float(daily_missed_by_sid.get(d, {}).get(sid, 0.0))
            * (1.0 if gate_by_week.get(week_key(d), False) else 0.0)
            for d in all_days
        )
        on = sid_totals_online.get(
            sid, {"qty_sold": 0.0, "qty_sold_in_bundle": 0.0, "turnover": 0.0, "margin": 0.0}
        )
        re = sid_totals_retail.get(
            sid, {"qty_sold": 0.0, "qty_sold_in_bundle": 0.0, "turnover": 0.0, "margin": 0.0}
        )
        off = (sid_totals_offline or {}).get(
            sid, {"qty_sold": 0.0, "qty_sold_in_bundle": 0.0, "turnover": 0.0, "margin": 0.0}
        )
        qty_online = float(on["qty_sold"])
        qty_retail = float(re["qty_sold"])
        qty_offline = float(off["qty_sold"])
        qty_online_bundle = float(on.get("qty_sold_in_bundle") or 0)
        qty_retail_bundle = float(re.get("qty_sold_in_bundle") or 0)
        qty_offline_bundle = float(off.get("qty_sold_in_bundle") or 0)
        if sg == "retail":
            qty_channel_bundle = qty_retail_bundle
        elif sg == "offline":
            qty_channel_bundle = qty_offline_bundle
        else:
            qty_channel_bundle = qty_online_bundle
        to_on = float(on["turnover"])
        mg_on = float(on["margin"])
        to_re = float(re["turnover"])
        mg_re = float(re["margin"])
        to_off = float(off["turnover"])
        mg_off = float(off["margin"])
        to_tot = to_on + to_re
        mg_tot = mg_on + mg_re
        meta = by_sid_meta.get(sid, {})
        re_m1_2, re_m3p = _retail_qty_split_by_first_sale(
            qty_retail_ds, sid, all_days, first_sale, period_from
        )
        re_m1_2_adj, re_m3p_adj = _retail_qty_split_by_first_sale_adj(
            qty_retail_ds, m_floor_retail, sid, all_days, first_sale, period_from
        )
        re_m1_2_adj, re_m3p_adj, _retail_m3_to_m12 = retail_m3_reallocate_to_flow_retail_m12(
            re_m1_2_adj, re_m3p_adj
        )
        # Round adj and missed (or M1–2 / M3+) per size before adding so each row and At a glance reconcile.
        _ibuy_on = int_qty_buy_online(qty_online_adj, missed_est)
        _ibuy_re = int_qty_buy_retail(re_m1_2_adj, re_m3p_adj)
        _ibuy_off = int(round(qty_offline))
        qty_buy_online = float(_ibuy_on)
        qty_buy_retail = float(_ibuy_re)
        qty_buy_offline = float(_ibuy_off)
        _ibuy_to = _ibuy_on + _ibuy_re
        on_buckets = _sum_online_adj_sid_flow_buckets(
            qty_online_ds,
            m_floor_online,
            sid,
            all_days,
            period_from,
            period_to,
            first_sale,
            flow_effective_days,
            nf,
        )
        ms_buckets = _sum_missed_sid_flow_buckets(
            daily_missed_by_sid,
            gate_by_week,
            sid,
            all_days,
            period_from,
            period_to,
            first_sale,
            flow_effective_days,
            nf,
        )

        flow_bases: list[float] = []
        for i in range(nf - 1):
            flow_bases.append(float(on_buckets[i]) + float(ms_buckets[i]))
        flow_bases.append(float(qty_buy_online) - sum(flow_bases))

        row: dict[str, Any] = {
                "sku": sku,
                "conf_id": conf_id,
                "simp_id": sid,
                "ean": meta.get("ean"),
                "size_text": meta.get("size_text"),
                "qty_sold": round(qty_channel, 4),
                "qty_sold_adjusted": round(qty_sold_adj, 4),
                "qty_sold_in_bundle": round(qty_channel_bundle, 4),
                "qty_sold_online": round(qty_online, 4),
                "qty_sold_online_in_bundle": round(qty_online_bundle, 4),
                "qty_sold_online_adjusted": round(qty_online_adj, 4),
                "qty_sold_retail": round(qty_retail, 4),
                "qty_sold_retail_in_bundle": round(qty_retail_bundle, 4),
                "qty_sold_offline": round(qty_offline, 4),
                "qty_sold_offline_in_bundle": round(qty_offline_bundle, 4),
                "qty_retail_sold_m1_2": round(re_m1_2, 4),
                "qty_retail_sold_m3_plus": round(re_m3p, 4),
                "qty_retail_sold_m1_2_adj": round(re_m1_2_adj, 4),
                "qty_retail_sold_m3_plus_adj": round(re_m3p_adj, 4),
                "retail_m3_reallocated_to_m12": round(_retail_m3_to_m12, 4),
                "qty_buy_online": float(_ibuy_on),
                "qty_buy_retail": float(_ibuy_re),
                "qty_buy_offline": float(_ibuy_off),
                "qty_sold_retail_adjusted": round(qty_retail_adj, 4),
                "turnover_online": round(to_on, 4),
                "margin_online": round(mg_on, 4),
                "margin_pct_online": round(_margin_pct(mg_on, to_on), 4),
                "turnover_retail": round(to_re, 4),
                "margin_retail": round(mg_re, 4),
                "margin_pct_retail": round(_margin_pct(mg_re, to_re), 4),
                "turnover_offline": round(to_off, 4),
                "margin_offline": round(mg_off, 4),
                "margin_pct_offline": round(_margin_pct(mg_off, to_off), 4),
                "turnover_total": round(to_tot, 4),
                "margin_total": round(mg_tot, 4),
                "margin_pct_total": round(_margin_pct(mg_tot, to_tot), 4),
                "stock_last": round(stock_last, 4),
                "oos_days": oos_days,
                "missed_qty_raw": round(missed_raw, 4),
                "missed_qty_est": round(missed_est, 4),
                "qty_buy_total": float(_ibuy_to),
        }
        for i in range(1, nf + 1):
            row[flow_qty_base_key(i)] = round(flow_bases[i - 1], 4)
        out.append(row)
    return out


def build_flow_retail_m12_by_shop(
    sales_retail_raw: list[dict[str, Any]],
    all_days: list[date],
    period_from: date,
    period_to: date,
    first_sale: date | None,
    m_floor: dict[date, float],
    sids: set[int],
    eans: list[dict[str, Any]],
    *,
    sku: str,
) -> list[dict[str, Any]]:
    """
    Retail shop/size allocation weights for Multi-SKU Qty Buy.

    ``flow_retail_m12_adj`` remains the real M1-2 margin-adjusted flow used by the
    default split formula.  The extra raw/adjusted M3+ and all-period fields let
    formula-aware shop allocation fall back to the *real stores that sold the
    size* instead of creating a synthetic "no Flow Retail" row.
    """
    by_sid = {int(e["simp_id"]): e for e in eans}
    fs = _retail_effective_first_sale(first_sale, period_from)
    acc: dict[tuple[str, str, int], dict[str, float]] = defaultdict(
        lambda: {
            "retail_qty_sold": 0.0,
            "retail_qty_sold_adjusted": 0.0,
            "retail_m12_qty": 0.0,
            "flow_retail_m12_adj": 0.0,
            "retail_m3_plus_qty": 0.0,
            "retail_m3_plus_adj": 0.0,
        }
    )
    for r in sales_retail_raw:
        d = _as_date(r["d"])
        if not (period_from <= d <= period_to):
            continue
        try:
            sid = int(r["simple_id"])
        except (TypeError, KeyError, ValueError):
            continue
        if sid not in sids:
            continue
        sc = str(r.get("shop_code") or "")
        sn = str(r.get("shop_name") or "—")
        q_raw = float(r.get("qty_sold") or 0.0)
        q_adj = apply_margin_floor_to_qty(q_raw, m_floor.get(d, 0.0))
        a = acc[(sc, sn, sid)]
        a["retail_qty_sold"] += q_raw
        a["retail_qty_sold_adjusted"] += q_adj

        # M1-2 / M3+ follows the same effective-first-sale rules as variant_metrics.
        if d < fs:
            continue
        if (d - fs).days < int(RETAIL_DAYS_M1_2):
            a["retail_m12_qty"] += q_raw
            a["flow_retail_m12_adj"] += q_adj
        else:
            a["retail_m3_plus_qty"] += q_raw
            a["retail_m3_plus_adj"] += q_adj

    out: list[dict[str, Any]] = []
    for (sc, sn, sid), vals in acc.items():
        if not any(abs(float(v)) > 1e-12 for v in vals.values()):
            continue
        em = by_sid.get(sid, {})
        out.append(
            {
                "shop_code": sc,
                "shop_name": sn,
                "simp_id": sid,
                "sku": sku,
                "size_text": str(em.get("size_text") or "—"),
                "ean": em.get("ean"),
                **{k: round(float(v), 4) for k, v in vals.items()},
            }
        )
    out.sort(
        key=lambda r: (
            -float(r.get("flow_retail_m12_adj") or 0.0),
            -float(r.get("retail_m3_plus_adj") or 0.0),
            str(r.get("shop_name") or ""),
            int(r.get("simp_id") or 0),
        )
    )
    return out


def compute_missed_sales_by_size(
    sales_online_raw: list[dict[str, Any]],
    stock_online_raw: list[dict[str, Any]],
    daily_stock_totals_online: dict[date, dict[str, float]],
    sales_channel_raw: list[dict[str, Any]],
    stock_channel_raw: list[dict[str, Any]],
    sales_retail_raw: list[dict[str, Any]],
    sales_offline_raw: list[dict[str, Any]],
    simple_ids: list[int],
    eans: list[dict[str, Any]],
    sku: str,
    conf_id: int,
    sid_totals_online: dict[int, dict[str, float]],
    sid_totals_retail: dict[int, dict[str, float]],
    period_from: date,
    period_to: date,
    first_sale: date | None,
    x: float,
    rolling_days: int,
    margin_threshold_pct: float,
    oos_threshold_qty: float = 0.0,
    num_flows: int = 3,
    sid_totals_offline: dict[int, dict[str, float]] | None = None,
    shop_group: str = "online",
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """
    Missed sales are **online-only** (velocity + OOS on online stock; weekly gate from online sales).

    `sales_channel_raw` / `stock_channel_raw` are the sidebar-selected channel for variant **qty_sold** /
    **stock_last** / **oos_days** only.

    Per simple product (size): rolling velocity → if OOS for that size, missed ≈ x × rolling avg qty.
    OOS uses snapshot rows when present; missing rows are OOS unless classified as a short
    export gap (missing day sandwiched between two in-stock snapshots). Sum per day, then gate.

    Returns (daily_series, weekly_detail_rows, variant_metrics, flow_retail_m12_by_shop).
    """
    qty_ds_online: dict[tuple[date, int], float] = defaultdict(float)
    for r in sales_online_raw:
        qty_ds_online[(_as_date(r["d"]), int(r["simple_id"]))] += float(r.get("qty_sold") or 0)

    stock_ds_online: dict[tuple[date, int], float] = defaultdict(float)
    stock_observed_online = stock_observation_keys(stock_online_raw)
    for r in stock_online_raw:
        stock_ds_online[(_as_date(r["d"]), int(r["simple_id"]))] += float(r.get("stock") or 0)

    # WEB-STOCK only (excl. central receipts) for display on missed-sales chart
    stock_mw_ds: dict[tuple[date, int], float] = defaultdict(float)
    for r in stock_online_raw:
        if str(r.get("warehouse_code") or "").strip().upper() != "WEB-STOCK":
            continue
        stock_mw_ds[(_as_date(r["d"]), int(r["simple_id"]))] += float(r.get("stock") or 0)

    qty_ds_channel: dict[tuple[date, int], float] = defaultdict(float)
    for r in sales_channel_raw:
        qty_ds_channel[(_as_date(r["d"]), int(r["simple_id"]))] += float(r.get("qty_sold") or 0)

    stock_ds_channel: dict[tuple[date, int], float] = defaultdict(float)
    stock_observed_channel = stock_observation_keys(stock_channel_raw)
    for r in stock_channel_raw:
        stock_ds_channel[(_as_date(r["d"]), int(r["simple_id"]))] += float(r.get("stock") or 0)

    stock_days_observed_online = set(daily_stock_totals_online.keys())

    by_day_total_qty: dict[date, float] = defaultdict(float)
    for (d, _sid), q in qty_ds_online.items():
        by_day_total_qty[d] += q

    dates = sorted(
        set(by_day_total_qty.keys())
        | set(daily_stock_totals_online.keys())
        | {d for (d, _) in stock_ds_online.keys()}
        | {d for (d, _) in qty_ds_online.keys()}
    )
    if not dates:
        return [], [], [], []

    flow_effective_days = effective_window_day_count(period_from, period_to, first_sale)

    d_data_min, d_data_max = min(dates), max(dates)
    d_min = min(d_data_min, period_from)
    d_max = max(d_data_max, period_to)

    all_days: list[date] = []
    cur = d_min
    while cur <= d_max:
        all_days.append(cur)
        cur += timedelta(days=1)

    sids = sorted(
        set(simple_ids)
        | {sid for (_d, sid) in qty_ds_online.keys()}
        | {sid for (_d, sid) in stock_ds_online.keys()}
        | {sid for (_d, sid) in stock_mw_ds.keys()}
        | {sid for (_d, sid) in qty_ds_channel.keys()}
        | {sid for (_d, sid) in stock_ds_channel.keys()}
    )

    daily_missed_raw: dict[date, float] = defaultdict(float)
    daily_missed_by_sid: dict[date, dict[int, float]] = {d: {} for d in all_days}
    oos_by_day_sid: dict[tuple[date, int], bool] = {}

    for sid in sids:
        rolling: list[float] = []
        for d in all_days:
            qty = float(qty_ds_online.get((d, sid), 0.0))
            oos = is_size_oos_for_missed_sales(
                d,
                sid,
                stock_ds_online,
                stock_observed_online,
                qty_ds_online,
                d_min=d_min,
                d_max=d_max,
                oos_threshold_qty=oos_threshold_qty,
            )
            oos_by_day_sid[(d, sid)] = oos
            prev_avg = sum(rolling) / len(rolling) if rolling else 0.0
            missed_s = x * prev_avg if oos else 0.0
            daily_missed_raw[d] += missed_s
            daily_missed_by_sid[d][sid] = missed_s
            rolling.append(qty)
            if len(rolling) > rolling_days:
                rolling.pop(0)

    gate_by_week, weekly_detail_rows = _weekly_gate_with_carry_forward(
        sales_online_raw, d_min, d_max, margin_threshold_pct
    )
    week_m, week_t = _weekly_margin_and_turnover(sales_online_raw)

    sid_to_size: dict[int, str] = {}
    for e in eans:
        try:
            sid = int(e["simp_id"])
        except (TypeError, KeyError, ValueError):
            continue
        stx = str(e.get("size_text") or "—").strip() or "—"
        sid_to_size[sid] = stx

    series: list[dict[str, Any]] = []
    rolling_total: list[float] = []
    for d in all_days:
        qty = by_day_total_qty.get(d, 0.0)
        st = daily_stock_totals_online.get(d, {"stock_qty": 0.0, "stock_value": 0.0})
        stock_qty = float(st["stock_qty"])
        prev_avg_tot = sum(rolling_total) / len(rolling_total) if rolling_total else 0.0
        rolling_total.append(qty)
        if len(rolling_total) > rolling_days:
            rolling_total.pop(0)

        wk = week_key(d)
        t_w = float(week_t.get(wk, 0.0))
        wm = (100.0 * float(week_m.get(wk, 0.0)) / t_w) if t_w > 0 else None
        gate_ok = gate_by_week.get(wk, False)
        raw_missed = float(daily_missed_raw.get(d, 0.0))
        missed_final = raw_missed if gate_ok else 0.0
        mf = margin_floor_qty_sold_multiplier(wm, margin_threshold_pct)

        missed_by_size: list[dict[str, Any]] = []
        online_qty_by_sid: dict[str, float] = {}
        stock_mw_by_sid: dict[str, float] = {}
        stock_mw_total = 0.0
        for sid in sids:
            raw_s = float(daily_missed_by_sid.get(d, {}).get(sid, 0.0))
            est_s = raw_s * (1.0 if gate_ok else 0.0)
            online_qty_by_sid[str(sid)] = round(float(qty_ds_online.get((d, sid), 0.0)), 4)
            mwq = float(stock_mw_ds.get((d, sid), 0.0))
            stock_mw_by_sid[str(sid)] = round(mwq, 4)
            stock_mw_total += mwq
            if raw_s > 1e-12 or est_s > 1e-12:
                missed_by_size.append(
                    {
                        "simp_id": int(sid),
                        "size": sid_to_size.get(sid, str(sid)),
                        "missed_raw": round(raw_s, 4),
                        "missed_est": round(est_s, 4),
                    }
                )
        missed_by_size.sort(key=lambda p: -float(p.get("missed_est", 0.0) or 0.0))

        series.append(
            {
                "d": d.isoformat(),
                "qty_sold": round(qty, 4),
                "qty_sold_adjusted": round(apply_margin_floor_to_qty(qty, mf), 4),
                "stock_qty": round(stock_qty, 4),
                "rolling_avg_qty": round(prev_avg_tot, 4),
                "oos": any(oos_by_day_sid.get((d, sid), False) for sid in sids),
                "stock_snapshot": d in stock_days_observed_online,
                "missed_units_raw": round(raw_missed, 4),
                "missed_units_est": round(missed_final, 4),
                "week_start": wk.isoformat(),
                "weekly_margin_pct": round(wm, 4) if wm is not None else None,
                "missed_sales_included": gate_ok,
                "missed_by_size": missed_by_size,
                "online_qty_by_sid": online_qty_by_sid,
                "stock_qty_mw": round(stock_mw_total, 4),
                "stock_mw_by_sid": stock_mw_by_sid,
            }
        )

    variant_metrics = _build_variant_metrics(
        eans,
        qty_ds_channel,
        stock_ds_channel,
        all_days,
        daily_missed_by_sid,
        gate_by_week,
        sids,
        sales_online_raw,
        period_from,
        period_to,
        first_sale,
        week_m,
        week_t,
        margin_threshold_pct,
        sales_retail_raw,
        sales_offline_raw,
        sku=sku,
        conf_id=conf_id,
        sid_totals_online=sid_totals_online,
        sid_totals_retail=sid_totals_retail,
        flow_effective_days=flow_effective_days,
        num_flows=num_flows,
        sid_totals_offline=sid_totals_offline,
        stock_observed=stock_observed_channel,
        oos_threshold_qty=oos_threshold_qty,
        shop_group=shop_group,
    )

    week_m_retail, week_t_retail = _weekly_margin_and_turnover(sales_retail_raw)
    m_fl_retail = margin_floor_by_day(all_days, week_m_retail, week_t_retail, margin_threshold_pct)
    flow_retail_m12 = build_flow_retail_m12_by_shop(
        sales_retail_raw,
        all_days,
        period_from,
        period_to,
        first_sale,
        m_fl_retail,
        set(sids),
        eans,
        sku=sku,
    )

    return series, weekly_detail_rows, variant_metrics, flow_retail_m12


def build_purchase_rec_tor_by_day(
    rows: list[dict[str, Any]],
    d_from: date,
    d_to: date,
) -> tuple[dict[date, float], dict[date, float]]:
    """Daily sums: received by received_date; to-receive by expected_date (INBOUND scope)."""
    rec: dict[date, float] = defaultdict(float)
    tor: dict[date, float] = defaultdict(float)
    for r in rows:
        qrec = float(r.get("qty_received") or 0)
        qtr = float(r.get("qty_to_receive") or 0)
        rdt = r.get("received_date")
        if rdt is not None:
            d = _as_date(rdt)
            if d_from <= d <= d_to:
                rec[d] += qrec
        edt = r.get("expected_date")
        if edt is not None:
            d = _as_date(edt)
            if d_from <= d <= d_to:
                tor[d] += qtr
    return dict(rec), dict(tor)


def _purchase_x_key_for_date(
    d: date, grain: Grain, overview_x_field: str, first: date | None
) -> Any:
    if overview_x_field == "d":
        if grain == Grain.daily:
            return d.isoformat()
        if grain == Grain.weekly:
            return week_key(d).isoformat()
        return month_key(d).isoformat()
    if first is None:
        return 0
    idx = (d - first).days
    if idx < 0:
        # Before first sale: bucket with day/week/month 0 so inbound qty still appears on the chart
        return 0
    if overview_x_field == "since_fs":
        return idx
    if overview_x_field == "since_fs_week":
        return idx // 7
    return idx // 30


def accumulate_purchase_by_overview_x(
    rec: dict[date, float],
    tor: dict[date, float],
    d_from: date,
    d_to: date,
    grain: Grain,
    overview_x_field: str,
    first: date | None,
) -> tuple[dict[Any, float], dict[Any, float]]:
    """Aggregate purchase daily amounts into overview x buckets — only from days that have receipts/expected lines.

    (Do not walk every calendar day in [d_from, d_to]: that would create a bucket key for each day and pad charts
    from the period start when merged with sales/stock.)
    """
    acc_r: dict[Any, float] = defaultdict(float)
    acc_t: dict[Any, float] = defaultdict(float)
    for d, v in rec.items():
        if not (d_from <= d <= d_to) or not v:
            continue
        k = _purchase_x_key_for_date(d, grain, overview_x_field, first)
        acc_r[k] += float(v)
    for d, v in tor.items():
        if not (d_from <= d <= d_to) or not v:
            continue
        k = _purchase_x_key_for_date(d, grain, overview_x_field, first)
        acc_t[k] += float(v)
    return dict(acc_r), dict(acc_t)


def _x_key_for_purchase_lookup(k: Any, overview_x_field: str) -> Any:
    if overview_x_field == "d":
        if isinstance(k, str):
            return k[:10]
        if isinstance(k, datetime):
            return k.date().isoformat()
        if isinstance(k, date):
            return k.isoformat()
    return k


def _sort_purchase_extra_keys(keys: list[Any], overview_x_field: str) -> list[Any]:
    """Sort x keys for purchase-only rows so they appear in chart order."""
    if not keys:
        return []
    if overview_x_field == "d":

        def _dkey(k: Any) -> date:
            if isinstance(k, str):
                try:
                    return date.fromisoformat(k[:10])
                except ValueError:
                    return date.min
            if isinstance(k, date):
                return k
            if isinstance(k, datetime):
                return k.date()
            return date.min

        return sorted(keys, key=_dkey)
    try:
        return sorted(keys, key=lambda x: (x is None, x))
    except TypeError:
        return sorted(keys, key=str)


def align_purchase_series_to_timeline(
    timeline: list[dict[str, Any]],
    overview_x_field: str,
    acc_r: dict[Any, float],
    acc_t: dict[Any, float],
    acc_r_retail: dict[Any, float] | None = None,
    acc_t_retail: dict[Any, float] | None = None,
) -> list[dict[str, Any]]:
    """Map purchase aggregates to overview x; includes x keys that only have inbound activity (outer-merge).

    - ``acc_r`` / ``acc_t`` = central receipts (online supply) received / to-receive
    - ``acc_r_retail`` / ``acc_t_retail`` = store receipts (retail) when provided
    """
    tl_by_rk: dict[Any, Any] = {}
    order_rks: list[Any] = []
    for row in timeline:
        k = row[overview_x_field]
        rk = _x_key_for_purchase_lookup(k, overview_x_field)
        if rk not in tl_by_rk:
            tl_by_rk[rk] = k
            order_rks.append(rk)

    acc_keys = set(acc_r.keys()) | set(acc_t.keys())
    if acc_r_retail is not None:
        acc_keys |= set(acc_r_retail.keys())
    if acc_t_retail is not None:
        acc_keys |= set(acc_t_retail.keys())
    extra_rks = [k for k in acc_keys if k not in tl_by_rk]
    extra_sorted = _sort_purchase_extra_keys(extra_rks, overview_x_field)
    for rk in extra_sorted:
        tl_by_rk[rk] = rk

    all_rks = order_rks + extra_sorted
    out: list[dict[str, Any]] = []
    for rk in all_rks:
        k = tl_by_rk[rk]
        rq = float(acc_r.get(rk, acc_r.get(k, 0.0)))
        tq = float(acc_t.get(rk, acc_t.get(k, 0.0)))
        rqr = 0.0
        tqr = 0.0
        if acc_r_retail is not None:
            rqr = float(acc_r_retail.get(rk, acc_r_retail.get(k, 0.0)))
        if acc_t_retail is not None:
            tqr = float(acc_t_retail.get(rk, acc_t_retail.get(k, 0.0)))
        row_out: dict[str, Any] = {
            overview_x_field: k,
            "received_qty": round(rq, 4),
            "qty_to_receive": round(tq, 4),
            "received_qty_retail": round(rqr, 4),
            "qty_to_receive_retail": round(tqr, 4),
        }
        out.append(row_out)
    return out


# Purchase "fair" value: assume up to this many **calendar** days from receipt to period end
# to accrue 100% of a line’s Σ(qty×PH) toward the period. Later receipts count fractionally.
PURCHASE_FAIR_PAYBACK_DAYS: int = 30


def purchase_fair_purchase_accrual_weight(
    received: date, period_end: date, payback_days: int = PURCHASE_FAIR_PAYBACK_DAYS
) -> float:
    """
    Accrual factor in [0,1] for fair purchase cost vs period end: **min(elapsed, payback_days) / payback_days**,
    where `elapsed = (period_end - received).days` (0 on receipt day, 1 one day after, etc.).
    Receipts **older** than the window count fully: weight = 1.
    """
    d_el = (period_end - received).days
    if d_el < 0:
        return 0.0
    return min(float(d_el), float(payback_days)) / float(payback_days)


def purchase_inbound_period_totals(
    rows: list[dict[str, Any]], d_from: date, d_to: date
) -> dict[str, float]:
    """
    Period totals for INBOUND lines: received qty, Σ(qty×PH) (nominal), fair Σ(qty×PH) (time-weighted to period end),
    and qty-weighted avg PH (from nominal).
    """
    total_rec = 0.0
    w_price = 0.0
    w_price_fair = 0.0
    for r in rows:
        rdt = r.get("received_date")
        if rdt is not None:
            d = _as_date(rdt)
            if d_from <= d <= d_to:
                q = float(r.get("qty_received") or 0)
                p = float(r.get("unit_ph_price") or 0)
                line_nom = p * q
                total_rec += q
                w_price += line_nom
                w = purchase_fair_purchase_accrual_weight(d, d_to)
                w_price_fair += line_nom * w
    avg_ph = (w_price / total_rec) if total_rec else 0.0
    return {
        "qty_received_total": total_rec,
        "total_purchased": w_price,
        "total_purchased_fair": w_price_fair,
        "avg_ph_price": avg_ph,
    }


def purchase_inbound_qty_to_receive_sum_all(rows: list[dict[str, Any]]) -> float:
    """Sum of qty_to_receive on all INBOUND lines (no date filter)."""
    return sum(float(r.get("qty_to_receive") or 0) for r in rows)

