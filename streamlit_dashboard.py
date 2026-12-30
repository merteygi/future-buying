"""
Future Buying — Streamlit dashboard.

Run from repo root:
  streamlit run streamlit_dashboard.py

Full-width layout uses ``width="stretch"`` on Streamlit **≥ 1.48** (see ``_layout_full_width_kwargs``); older
releases keep ``use_container_width=True``. We use a **version check**, not type-string sniffing, so Linux
servers behave the same as Windows (typing annotations for ``width`` differ across Python builds).
"""

from __future__ import annotations

import contextlib
import html
import inspect
import io
import math
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

_REPO_ROOT = Path(__file__).resolve().parent

BACKEND = _REPO_ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.analytics import (  # noqa: E402
    FLOW_COUNT_DEFAULT,
    FLOW_COUNT_MAX,
    FLOW_COUNT_MIN,
    Grain,
    apply_last_flow_share_cap,
    clamp_num_flows,
    flow_pct_key,
    flow_qty_base_key,
    flow_qty_key,
    week_key,
)
from app.db import AS_OF
from app.channel_metrics import channel_metric_display_summary  # noqa: E402
from app.qty_buy_formula import (  # noqa: E402
    QtyBuyFormulaConfig,
    compute_channel_accs,
    compute_size_buys,
    default_qty_buy_formula,
    flow_caption_lines,
    formula_overlap_warnings,
    formula_preview_parts,
    normalize_qty_buy_formula,
    online_buy_breakdown_text,
    retail_qty_by_shop_size_map,
    sku_channel_qty_buy_totals,
    sku_formula_component_totals,
    split_flows_for_size,
)
from app.table_totals import (  # noqa: E402
    append_total_row,
    build_at_a_glance_total_row,
    split_trailing_total_row,
)
from app.service import (  # noqa: E402
    _total_days_metric,
    build_series,
    parse_first_day_on_sale,
    product_shop_card_for_sku,
    resolve_product,
)
from app.product_pairs.cache import (  # noqa: E402
    load_products_cache,
    pairs_for_sku,
)

st.set_page_config(
    page_title="Future Buying",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _streamlit_version_tuple() -> tuple[int, int, int]:
    """``(major, minor, patch)`` from ``st.__version__`` (ignores pre-release suffixes)."""
    m = re.match(r"(\d+)\.(\d+)\.(\d+)", getattr(st, "__version__", "0.0.0") or "0.0.0")
    if not m:
        return (0, 0, 0)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def _layout_full_width_kwargs(element_fn: object) -> dict[str, object]:
    """
    Prefer ``width="stretch"`` on Streamlit **≥ 1.48** when the element has a ``width`` parameter.

    Do **not** rely on ``str(parameter.annotation)`` containing ``stretch``: on some Linux/Python stacks
    annotations are forward refs or unions that stringify without that substring, which incorrectly
    forced ``use_container_width=True`` and kept deprecation warnings on new Streamlit.
    """
    try:
        if "width" not in inspect.signature(element_fn).parameters:
            return {"use_container_width": True}
        if _streamlit_version_tuple() >= (1, 48, 0):
            return {"width": "stretch"}
    except (TypeError, ValueError):
        pass
    return {"use_container_width": True}


_L_STRETCH_BUTTON = _layout_full_width_kwargs(st.button)
_L_STRETCH_PLOTLY = _layout_full_width_kwargs(st.plotly_chart)
_L_STRETCH_DOWNLOAD = _layout_full_width_kwargs(st.download_button)
_L_STRETCH_DATAFRAME = _layout_full_width_kwargs(st.dataframe)

def _flow_w_key(flow_index: int) -> str:
    return f"flow_w{int(flow_index)}"


_QBF_SESSION_KEYS = (
    "qbf_online_base",
    "qbf_online_missed",
    "qbf_online_m3",
    "qbf_retail_mode",
    "qbf_retail_m12",
    "qbf_retail_m3",
    "qbf_offline_sold",
)


def _ensure_qty_buy_formula_state() -> None:
    defaults = default_qty_buy_formula()
    if "qbf_online_base" not in st.session_state:
        if st.session_state.get("qbf_online_sold"):
            st.session_state["qbf_online_base"] = "sold"
        else:
            st.session_state["qbf_online_base"] = "adj"
    if "qbf_retail_mode" not in st.session_state:
        if st.session_state.get("qbf_retail_sold"):
            st.session_state["qbf_retail_mode"] = "sold"
        elif st.session_state.get("qbf_retail_adj"):
            st.session_state["qbf_retail_mode"] = "adj"
        else:
            st.session_state["qbf_retail_mode"] = "split"
    if "qbf_online_missed" not in st.session_state:
        st.session_state["qbf_online_missed"] = defaults.online_missed
    if "qbf_online_m3" not in st.session_state:
        st.session_state["qbf_online_m3"] = defaults.online_m3
    if "qbf_retail_m12" not in st.session_state:
        st.session_state["qbf_retail_m12"] = defaults.retail_m12
    if "qbf_retail_m3" not in st.session_state:
        st.session_state["qbf_retail_m3"] = defaults.retail_m3
    if "qbf_offline_sold" not in st.session_state:
        st.session_state["qbf_offline_sold"] = defaults.offline_sold


def _qty_buy_formula_from_session() -> QtyBuyFormulaConfig:
    _ensure_qty_buy_formula_state()
    base = str(st.session_state.get("qbf_online_base") or "adj")
    rmode = str(st.session_state.get("qbf_retail_mode") or "split")
    split = rmode == "split"
    _online_m3 = bool(st.session_state.get("qbf_online_m3")) and split
    return normalize_qty_buy_formula(
        QtyBuyFormulaConfig(
            online_sold=base == "sold",
            online_adj=base == "adj",
            online_missed=bool(st.session_state.get("qbf_online_missed")),
            online_m3=_online_m3,
            retail_sold=rmode == "sold",
            retail_adj=rmode == "adj",
            retail_m12=split and bool(st.session_state.get("qbf_retail_m12")),
            retail_m3=split and bool(st.session_state.get("qbf_retail_m3")),
            offline_sold=bool(st.session_state.get("qbf_offline_sold")),
        )
    )


def _qbf_reset_defaults() -> None:
    d = default_qty_buy_formula()
    st.session_state["qbf_online_base"] = "adj"
    st.session_state["qbf_online_missed"] = d.online_missed
    st.session_state["qbf_online_m3"] = d.online_m3
    st.session_state["qbf_retail_mode"] = "split"
    st.session_state["qbf_retail_m12"] = d.retail_m12
    st.session_state["qbf_retail_m3"] = d.retail_m3
    st.session_state["qbf_offline_sold"] = d.offline_sold


def _qbf_retail_mode_change() -> None:
    if st.session_state.get("qbf_retail_mode") != "split":
        st.session_state["qbf_retail_m12"] = False
        st.session_state["qbf_retail_m3"] = False
        st.session_state["qbf_online_m3"] = False
    elif not st.session_state.get("qbf_retail_m12") and not st.session_state.get("qbf_retail_m3"):
        st.session_state["qbf_retail_m12"] = True


def _qbf_retail_split_toggle() -> None:
    if st.session_state.get("qbf_retail_m12") or st.session_state.get("qbf_retail_m3"):
        st.session_state["qbf_retail_mode"] = "split"
    elif st.session_state.get("qbf_retail_mode") == "split":
        st.session_state["qbf_retail_m12"] = True


def _qbf_plus_mark(col) -> None:
    col.markdown(
        "<div style='color:#94a3b8;font-weight:600;font-size:1.1rem;"
        "padding-top:0.35rem;text-align:center'>+</div>",
        unsafe_allow_html=True,
    )


def _qbf_formula_result(text: str) -> str:
    return (
        f"<div style='color:#475569;font-size:0.92rem;padding-top:0.3rem;"
        f"font-family:ui-monospace,Consolas,monospace'>= {text}</div>"
    )


def _qbf_qty_base_label(mode: str) -> str:
    return "Adjusted Qty Sold" if mode == "adj" else "Exact Qty Sold"

def _render_qty_buy_formula_bar() -> QtyBuyFormulaConfig:
    """Per-channel Qty Buy formula (Product detail + Multi-SKU)."""
    _ensure_qty_buy_formula_state()
    with st.container(border=True):
        _head, _rst = st.columns([10, 1])
        _head.markdown("##### Qty Buy formula")
        _head.caption("Round **per size**, then sum. **Artificial growth %** scales channel totals.")
        if _rst.button("Reset", key="qbf_reset", help="Restore default formula.", use_container_width=True):
            _qbf_reset_defaults()
            st.rerun()

        _lbl_w = 0.78

        _on_l, _on_r = st.columns([_lbl_w, 12 - _lbl_w])
        _on_l.markdown(
            "<p style='margin:0.6rem 0 0;font-weight:600'>Online</p>",
            unsafe_allow_html=True,
        )
        with _on_r:
            _retail_split = str(st.session_state.get("qbf_retail_mode") or "split") == "split"
            _c = st.columns([2.4, 0.28, 1.35, 0.28, 2.35, 3.2])
            with _c[0]:
                st.radio(
                    "Online quantity",
                    options=["adj", "sold"],
                    format_func=_qbf_qty_base_label,
                    horizontal=True,
                    key="qbf_online_base",
                    label_visibility="collapsed",
                )
            _qbf_plus_mark(_c[1])
            _c[2].checkbox(
                "Missed",
                key="qbf_online_missed",
                help="Online OOS estimate; weekly margin-floor gate uses sidebar **Margin floor %**.",
            )
            _qbf_plus_mark(_c[3])
            _c[4].checkbox(
                "Retail M3+ (adj.)",
                key="qbf_online_m3",
                disabled=not _retail_split,
                help=(
                    "Adds retail M3+ (adj.) to **Online** buy (flows to F1). "
                    "Only when **Retail → Split** is selected."
                ),
            )
            _on_p, _, _ = formula_preview_parts(_qty_buy_formula_from_session())
            _c[5].markdown(_qbf_formula_result(_on_p), unsafe_allow_html=True)

        _re_l, _re_r = st.columns([_lbl_w, 12 - _lbl_w])
        _re_l.markdown(
            "<p style='margin:0.6rem 0 0;font-weight:600'>Retail</p>",
            unsafe_allow_html=True,
        )
        with _re_r:
            _c = st.columns([3.1, 0.28, 2.2, 2.2, 2.8])
            with _c[0]:
                st.radio(
                    "Retail quantity",
                    options=["split", "adj", "sold"],
                    format_func=lambda x: (
                        "Split"
                        if x == "split"
                        else _qbf_qty_base_label(x)
                    ),
                    horizontal=True,
                    key="qbf_retail_mode",
                    label_visibility="collapsed",
                    on_change=_qbf_retail_mode_change,
                )
            _retail_split = str(st.session_state.get("qbf_retail_mode") or "split") == "split"
            if _retail_split:
                _qbf_plus_mark(_c[1])
                _c[2].checkbox(
                    "Retail M1–2 (adj.)",
                    key="qbf_retail_m12",
                    on_change=_qbf_retail_split_toggle,
                    help="Retail in first 60 days from launch, margin-adj. (flow retail / in-store split).",
                )
                _c[3].checkbox(
                    "Retail M3+ (adj.)",
                    key="qbf_retail_m3",
                    on_change=_qbf_retail_split_toggle,
                    help="Retail from day 61 onward, margin-adj.; can add to Online buy (F1) when enabled there.",
                )
            else:
                _c[1].markdown(
                    "<div style='color:#cbd5e1;padding-top:0.35rem;text-align:center'>—</div>",
                    unsafe_allow_html=True,
                )
                _c[2].caption("Split terms hidden")
                _c[3].empty()
            _, _re_p, _ = formula_preview_parts(_qty_buy_formula_from_session())
            _c[4].markdown(_qbf_formula_result(_re_p), unsafe_allow_html=True)

        _off_l, _off_r = st.columns([_lbl_w, 12 - _lbl_w])
        _off_l.markdown(
            "<p style='margin:0.6rem 0 0;font-weight:600'>Offline</p>",
            unsafe_allow_html=True,
        )
        with _off_r:
            _c = st.columns([1.2, 9])
            _c[0].checkbox("Exact Qty Sold", key="qbf_offline_sold")
            _, _, _off_p = formula_preview_parts(_qty_buy_formula_from_session())
            _c[1].markdown(_qbf_formula_result(_off_p), unsafe_allow_html=True)

        if str(st.session_state.get("qbf_retail_mode") or "split") != "split":
            st.caption(
                "With **Retail → Adjusted** or **Exact Qty Sold**, **Retail M3+ (adj.)** on Online is off to avoid double-counting."
            )
        st.caption(
            "**Adjusted qty sold** — units sold × per-week margin-floor factor from sidebar **Margin floor %** "
            "(low-margin ISO weeks count less toward buy). "
            "**Missed** — estimated online units lost to out-of-stock days; the same **Margin floor %** "
            "weekly gate can reduce missed qty when margin is weak."
        )
        st.caption(
            "**Retail M1–2 (adj.)** — retail sold in the first **60 calendar days** from launch (margin-adj.). "
            "**Retail M3+ (adj.)** — retail sold from day **61** onward (margin-adj.); optional on **Online** for F1."
        )

    cfg = _qty_buy_formula_from_session()
    for w in formula_overlap_warnings(cfg):
        st.warning(w, icon="⚠️")
    return cfg


def _flow_metric_help(flow_index: int, num_flows: int) -> str:
    i = int(flow_index)
    nf = clamp_num_flows(num_flows)
    if i == 1:
        return (
            "Receiving units, flow 1. Integer LRM split of **qty_buy_online** by effective F1% + "
            "**qty_retail_sold_m3_plus_adj**; F1 can borrow from later flows if F1 would be 0."
        )
    if i == nf:
        return f"Receiving units, flow {i}. Online remainder after F1..F{i - 1} (whole units)."
    return (
        f"Receiving units, flow {i}. LRM part of **qty_buy_online** for F{i}% (after earlier-flow priority)."
    )


def _flow_base_help(flow_index: int, num_flows: int) -> str:
    i = int(flow_index)
    nf = clamp_num_flows(num_flows)
    if i == nf:
        return f"Model base for F{i}%: **qty_buy_online** minus earlier flow bases (before suggested %)."
    return (
        f"Model numerator for F{i}%: **sid** online in flow-{i} time bucket (adj) + missed in that span."
    )


def _variant_metric_header_groups(num_flows: int) -> dict[str, str]:
    groups = dict(VARIANT_METRIC_HEADER_GROUP)
    for i in range(1, clamp_num_flows(num_flows) + 1):
        groups[flow_qty_key(i)] = "online"
        groups[flow_qty_base_key(i)] = "online"
    return groups


def _build_variant_col_def(num_flows: int) -> list[tuple[str, str]]:
    nf = clamp_num_flows(num_flows)
    cols: list[tuple[str, str]] = [
        ("sku_size", "SKU — Size"),
        ("sku", "SKU"),
        ("size_text", "Size"),
    ]
    for i in range(1, nf + 1):
        cols.append((flow_qty_key(i), f"Flow {i}"))
    cols.extend(
        [
            ("flow_retail", "Flow Retail"),
            ("qty_buy_total", "Qty buy total"),
            ("qty_buy_online", "Qty buy online"),
            ("qty_sold_online", "Qty sold online"),
            ("qty_sold_online_adjusted", "Qty sold online (adj.)"),
            ("missed_qty_est", "Missed qty (est.)"),
            ("qty_buy_retail", "Qty buy retail"),
            ("qty_retail_sold_m1_2_adj", "Qty sold retail M1–2 (adj.)"),
            ("qty_retail_sold_m3_plus_adj", "Qty sold retail M3+ (adj.)"),
            ("qty_sold_retail_adjusted", "Qty sold retail (adj.)"),
            ("qty_sold_retail", "Qty sold retail"),
            ("qty_buy_offline", "Qty buy offline"),
            ("qty_sold_offline", "Qty sold offline"),
            ("qty_sold_offline_in_bundle", "Qty in bundle (offline)"),
            ("turnover_offline", "Turnover offline"),
            ("margin_offline", "Margin offline"),
            ("margin_pct_offline", "Margin % offline"),
            ("qty_sold", "Qty sold (selected channel)"),
            ("qty_sold_adjusted", "Qty sold (adj.)"),
            ("qty_retail_sold_m1_2", "Qty retail (M1–2)"),
            ("qty_retail_sold_m3_plus", "Qty retail (M3+)"),
            ("turnover_online", "Turnover online"),
            ("margin_online", "Margin online"),
            ("margin_pct_online", "Margin % online"),
            ("turnover_retail", "Turnover retail"),
            ("margin_retail", "Margin retail"),
            ("margin_pct_retail", "Margin % retail"),
            ("turnover_total", "Turnover total"),
            ("margin_total", "Margin total"),
            ("margin_pct_total", "Margin % total"),
            ("stock_last", "Stock (last day)"),
            ("oos_days", "Days OOS"),
            ("missed_qty_raw", "Missed qty (raw)"),
        ]
    )
    for i in range(1, nf + 1):
        cols.append((flow_qty_base_key(i), f"Flow {i} model qty"))
    cols.extend(
        [
            ("ean", "EAN"),
            ("conf_id", "Config ID"),
            ("simp_id", "Simple ID"),
        ]
    )
    return cols


def _default_flows_table_cols(num_flows: int, *, include_offline: bool = False) -> list[str]:
    """Default Rows/Columns to show: F1..Fn then Flow Retail, buy & missed metrics."""
    nf = clamp_num_flows(num_flows)
    cols = [flow_qty_key(i) for i in range(1, nf + 1)] + [
        "flow_retail",
        "qty_buy_total",
        "qty_buy_online",
        "missed_qty_est",
    ]
    if include_offline:
        cols.extend(["qty_buy_offline", "qty_sold_offline"])
    return cols


def _default_variant_metric_cols(num_flows: int) -> list[str]:
    nf = clamp_num_flows(num_flows)
    return [flow_qty_key(i) for i in range(1, nf + 1)] + [
        "flow_retail",
        "qty_buy_total",
        "qty_buy_online",
        "qty_sold_online",
        "qty_sold_online_adjusted",
        "missed_qty_est",
        "qty_buy_retail",
        "qty_retail_sold_m1_2_adj",
        "qty_retail_sold_m3_plus_adj",
        "qty_sold_retail_adjusted",
        "qty_sold_retail",
    ]


def _variant_metric_col_help(num_flows: int) -> dict[str, str]:
    nf = clamp_num_flows(num_flows)
    help_map = dict(VARIANT_METRIC_COL_HELP)
    for i in range(1, nf + 1):
        help_map[flow_qty_key(i)] = _flow_metric_help(i, nf)
        help_map[flow_qty_base_key(i)] = _flow_base_help(i, nf)
    return help_map


def _request_flows_reload() -> None:
    st.session_state["_reload_flows_pending"] = True



# Per-variant / batch-debug: integer qty/flow; 2dp for money, margin %, and missed qty only.
VM_METRIC_COL_ROUND2: frozenset[str] = frozenset(
    {
        "turnover_online",
        "margin_online",
        "margin_pct_online",
        "turnover_retail",
        "margin_retail",
        "margin_pct_retail",
        "turnover_total",
        "margin_total",
        "margin_pct_total",
        "missed_qty_raw",
        "missed_qty_est",
    }
)
VM_METRIC_COL_INT: frozenset[str] = frozenset(
    {
        "qty_sold",
        "qty_sold_adjusted",
        "qty_sold_online",
        "qty_sold_online_adjusted",
        "qty_sold_retail",
        "qty_retail_sold_m1_2",
        "qty_retail_sold_m3_plus",
        "qty_retail_sold_m1_2_adj",
        "qty_retail_sold_m3_plus_adj",
        "qty_sold_retail_adjusted",
        "qty_buy_online",
        "qty_buy_retail",
        "qty_buy_offline",
        "qty_sold_offline",
        "qty_sold_offline_in_bundle",
        "stock_last",
        "qty_buy_total",
        "flow1_qty_base",
        "flow2_qty_base",
        "flow3_qty_base",
        "flow4_qty_base",
        "flow5_qty_base",
        "flow6_qty_base",
        "flow1_qty",
        "flow2_qty",
        "flow3_qty",
        "flow4_qty",
        "flow5_qty",
        "flow6_qty",
        "flow_retail",
        "oos_days",
        "simp_id",
        "conf_id",
    }
)
QTY_BUY_PIVOT_TOTAL = "Qty total buy"
QTY_BUY_PIVOT_SIZE_MAP = "Size mapping"
QTY_BUY_PIVOT_SOURCE = "Source"
QTY_BUY_PIVOT_WARN = "Warning"
QTY_BUY_PIVOT_FIRST = "First day on sale"
QTY_BUY_PIVOT_STOCK_QTY = "Stock Qty"
QTY_BUY_PIVOT_STOCK_VALUE = "Stock Value"
QTY_BUY_PIVOT_WIND = "Window (days)"
QTY_BUY_PIVOT_CALC_WIN = "Calculation window"
QTY_BUY_PIVOT_QTY_SOLD = "Qty sold"
QTY_BUY_PIVOT_QTY_IN_BUNDLE = "Qty in bundle"
QTY_BUY_PIVOT_QTY_SOLD_ADJ = "Qty sold (adj.)"
QTY_BUY_PIVOT_QTY_MISSED = "Qty missed"
QTY_BUY_PIVOT_MARGIN_PCT = "Margin %"
QTY_BUY_PIVOT_GROWTH = "Growth %"
QTY_BUY_PIVOT_SKU = "SKU"
QTY_BUY_PIVOT_NAME = "Name"
QTY_BUY_PIVOT_ENTERED = "Entered input"
# Internal-only fields used to calculate ratio totals correctly. They are never
# included in the displayed dataframe column order.
_QTY_BUY_MARGIN_NUM = "__margin_amount"
_QTY_BUY_MARGIN_DEN = "__turnover_amount"
_COMBINED_CHANNEL_ONLINE = "Online"
_COMBINED_CHANNEL_OFFLINE = "Offline"
_COMBINED_CHANNEL_RETAIL = "Retail"
_COMBINED_CHANNEL_OPTIONS = (
    _COMBINED_CHANNEL_ONLINE,
    _COMBINED_CHANNEL_OFFLINE,
    _COMBINED_CHANNEL_RETAIL,
)
_QTY_BUY_WARN_BG = "#fff8e1"  # soft yellow for rows with a batch warning
_QTY_BUY_METRIC_BG = "#eef2ff"  # Margin % / Qty total buy (matches At a glance metric columns)
_MAIN_TAB_PRODUCT = "Product detail"
_MAIN_TAB_MULTI = "Multi-SKU: Qty buy by size"
_MAIN_TAB_PAIRS = "Product Pairs"
_PAIR_DEFAULT_COLS = ["image_url", "sku", "name", "first_day_on_sale", "release_date"]
_PAIR_ALWAYS_HIDDEN = frozenset({"product_id", "image_id", "pair_group"})
_PAIR_COL_LABELS = {
    "image_url": "Image",
    "sku": "SKU",
    "name": "Name",
    "first_day_on_sale": "First day on sale",
    "release_date": "Release date",
}
_BATCH_MAX_WORKERS = 8

_DASH_LOG_LOCK = threading.Lock()


def _dash_log(msg: str) -> None:
    """Timestamped line to stderr (always) and optional file for server-side troubleshooting."""
    line = f"{datetime.now().isoformat(timespec='seconds')} [future-buying] {msg}\n"
    try:
        sys.stderr.write(line)
        sys.stderr.flush()
    except Exception:
        pass
    log_path = (os.environ.get("FUTURE_BUYING_LOG_PATH") or "").strip()
    if not log_path:
        return
    try:
        with _DASH_LOG_LOCK:
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(line)
    except Exception:
        pass

# Qty buy pivot legend: field names in green (HTML, use with st.markdown unsafe_allow_html=True)
def _gmetric(name: str) -> str:
    return f'<code style="color:#1b5e20;font-size:0.95em;">{html.escape(name)}</code>'


def _fmt_batch_first_day(d: object) -> str:
    if d is None:
        return "—"
    if isinstance(d, date):
        return d.isoformat()
    return "—"


def _fmt_growth_pct_display(val: object) -> str:
    """Same as At a glance **Growth %** column: signed percent with two decimals."""
    if val is None or (isinstance(val, float) and math.isnan(float(val))):
        return "—"
    try:
        return f"{float(val):+.2f}%"
    except (TypeError, ValueError):
        return "—"


def _fmt_batch_window_days(n: object) -> str:
    if n is None:
        return "—"
    try:
        return str(int(n))
    except (TypeError, ValueError):
        return "—"


def _effective_calc_window_bounds(
    d_from: object,
    d_to: object,
    first_sale: object = None,
) -> tuple[date | None, date | None]:
    """
    Inclusive analysis window passed to metrics: max(date_from, first day on sale) … date_to.
    Matches **Window (days)** / ``_total_days_metric``.
    """
    df = d_from if isinstance(d_from, date) else _coerce_date_val(d_from)
    dt = d_to if isinstance(d_to, date) else _coerce_date_val(d_to)
    fs = first_sale if isinstance(first_sale, date) else _coerce_date_val(first_sale)
    if df is None or dt is None:
        return None, None
    if dt < df:
        df, dt = dt, df
    start = df
    if fs is not None:
        start = max(df, fs)
    if start > dt:
        return None, None
    return start, dt


def _display_calc_window_bounds(
    d_from: object,
    d_to: object,
    first_sale: object = None,
    earliest_sale: object = None,
) -> tuple[date | None, date | None]:
    """
    Display window for Multi-SKU **Calculation window** / **Window (days)**.

    When sales exist before PIM **first day on sale**, keep the requested ``date_from`` as the
    lower bound instead of bumping to first day on sale (avoids awkward labels when history predates PIM).
    """
    df = d_from if isinstance(d_from, date) else _coerce_date_val(d_from)
    dt = d_to if isinstance(d_to, date) else _coerce_date_val(d_to)
    fs = first_sale if isinstance(first_sale, date) else _coerce_date_val(first_sale)
    es = earliest_sale if isinstance(earliest_sale, date) else _coerce_date_val(earliest_sale)
    if df is None or dt is None:
        return None, None
    if dt < df:
        df, dt = dt, df
    if fs is not None and es is not None and es < fs:
        start = df
    elif fs is not None:
        start = max(df, fs)
    else:
        start = df
    if start > dt:
        return None, None
    return start, dt


def _display_window_days(
    d_from: object,
    d_to: object,
    first_sale: object = None,
    earliest_sale: object = None,
) -> int | None:
    eff_from, eff_to = _display_calc_window_bounds(d_from, d_to, first_sale, earliest_sale)
    if eff_from is None or eff_to is None:
        return None
    return (eff_to - eff_from).days + 1


def _fmt_batch_calc_window(
    d_from: object,
    d_to: object,
    first_sale: object = None,
    earliest_sale: object = None,
) -> str:
    eff_from, eff_to = _display_calc_window_bounds(d_from, d_to, first_sale, earliest_sale)
    if eff_from is None or eff_to is None:
        return "—"
    return f"[{eff_from.isoformat()}, {eff_to.isoformat()}]"


def _batch_row_calc_window_display(br: dict | None) -> str:
    b = br or {}
    return _fmt_batch_calc_window(
        b.get("batch_calc_d_from"),
        b.get("batch_calc_d_to"),
        b.get("batch_display_first"),
        b.get("batch_earliest_sale"),
    )


def _batch_row_window_days_display(br: dict | None) -> str:
    b = br or {}
    return _fmt_batch_window_days(
        _display_window_days(
            b.get("batch_calc_d_from"),
            b.get("batch_calc_d_to"),
            b.get("batch_display_first"),
            b.get("batch_earliest_sale"),
        )
    )


def _empty_sku_pivot_summary() -> dict[str, object]:
    return {
        QTY_BUY_PIVOT_QTY_SOLD: pd.NA,
        QTY_BUY_PIVOT_QTY_IN_BUNDLE: pd.NA,
        QTY_BUY_PIVOT_QTY_SOLD_ADJ: pd.NA,
        QTY_BUY_PIVOT_QTY_MISSED: pd.NA,
        QTY_BUY_PIVOT_MARGIN_PCT: pd.NA,
        _QTY_BUY_MARGIN_NUM: pd.NA,
        _QTY_BUY_MARGIN_DEN: pd.NA,
    }

def _float_or_zero(value: object) -> float:
    """Convert a scalar to float; treat missing/invalid values as 0.0."""
    if value is None or value is pd.NA:
        return 0.0

    try:
        if pd.isna(value):
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0
        
def _summary_dict_from_shared_metrics(metrics: dict[str, object]) -> dict[str, object]:
    """Map canonical channel metrics to the Multi-SKU table column names."""
    _margin_pct = metrics.get("margin_pct")
    return {
        QTY_BUY_PIVOT_QTY_SOLD: metrics.get("qty_sold", pd.NA),
        QTY_BUY_PIVOT_QTY_IN_BUNDLE: metrics.get("qty_in_bundle", pd.NA),
        QTY_BUY_PIVOT_QTY_SOLD_ADJ: (
            pd.NA if metrics.get("qty_sold_adjusted") is None else metrics.get("qty_sold_adjusted")
        ),
        QTY_BUY_PIVOT_QTY_MISSED: (
            pd.NA if metrics.get("qty_missed") is None else metrics.get("qty_missed")
        ),
        QTY_BUY_PIVOT_MARGIN_PCT: pd.NA if _margin_pct is None else _margin_pct,
        _QTY_BUY_MARGIN_NUM: _float_or_zero(metrics.get("margin")),
        _QTY_BUY_MARGIN_DEN: _float_or_zero(metrics.get("turnover")),
    }


def _vm_sku_online_summary(vms: list) -> dict[str, object]:
    """Canonical SKU-level Online metrics shared with Product Page."""
    if not vms:
        return _empty_sku_pivot_summary()
    return _summary_dict_from_shared_metrics(channel_metric_display_summary(vms, "online"))


def _vm_sku_retail_summary(vms: list) -> dict[str, object]:
    """Canonical SKU-level Retail metrics shared with Product Page."""
    if not vms:
        return _empty_sku_pivot_summary()
    return _summary_dict_from_shared_metrics(channel_metric_display_summary(vms, "retail"))


def _retail_shop_pivot_summary(shop_row: dict | None) -> dict[str, object]:
    """Per-shop Retail metrics for the Multi-SKU Retail table."""
    r = shop_row or {}
    if not r:
        out = _empty_sku_pivot_summary()
        out[QTY_BUY_PIVOT_QTY_MISSED] = 0
        return out
    turnover = float(r.get("period_turnover") or 0.0)
    margin = float(r.get("period_margin") or 0.0)
    margin_pct = 100.0 * margin / turnover if abs(turnover) > 1e-12 else pd.NA
    return {
        QTY_BUY_PIVOT_QTY_SOLD: int(round(float(r.get("period_qty_sold") or 0.0))),
        QTY_BUY_PIVOT_QTY_IN_BUNDLE: int(
            round(float(r.get("period_qty_sold_in_bundle") or 0.0))
        ),
        QTY_BUY_PIVOT_QTY_SOLD_ADJ: int(
            round(float(r.get("period_qty_sold_adjusted") or 0.0))
        ),
        QTY_BUY_PIVOT_QTY_MISSED: 0,
        QTY_BUY_PIVOT_MARGIN_PCT: round(100.0 * margin / turnover, 2)
        if abs(turnover) > 1e-12
        else pd.NA,
        _QTY_BUY_MARGIN_NUM: margin,
        _QTY_BUY_MARGIN_DEN: turnover,
    }


def _vm_sku_offline_summary(vms: list) -> dict[str, object]:
    """Canonical SKU-level Offline metrics shared with Product Page."""
    if not vms:
        return _empty_sku_pivot_summary()
    return _summary_dict_from_shared_metrics(channel_metric_display_summary(vms, "offline"))


def _vm_sku_product_summary(vms: list) -> dict[str, object]:
    """Backward-compatible alias (online summary)."""
    return _vm_sku_online_summary(vms)


def _load_one_sku_for_batch(
    s: str,
    grain: Grain,
    d_from: date,
    d_to: date,
    missed_x: float,
    rolling_days: int,
    shop_group: str,
    margin_missed_threshold_pct: float,
    *,
    artificial_growth_pct: float = 0.0,
    num_flows: int = FLOW_COUNT_DEFAULT,
    batch_warning: str = "",
    skip_load: bool = False,
    pref_name: str = "",
    batch_display_first: date | None = None,
    batch_display_window: int | None = None,
    batch_entered_input: str = "",
    batch_calc_d_from: date | None = None,
    batch_calc_d_to: date | None = None,
) -> dict:
    s = s.strip()
    if not s:
        return {
            "sku": "",
            "name": "—",
            "variant_metrics": [],
            "retail_qty_buy_by_shop": [],
            "flow_retail_m12_by_shop": [],
            "retail_shops": [],
            "stock_summary": {},
            "error": "empty",
            "batch_warning": batch_warning,
            "skip_load": False,
            "batch_display_first": batch_display_first,
            "batch_display_window": batch_display_window,
            "batch_entered_input": batch_entered_input,
            "batch_calc_d_from": batch_calc_d_from,
            "batch_calc_d_to": batch_calc_d_to,
            "artificial_growth_pct": float(artificial_growth_pct or 0.0),
        }
    if skip_load:
        return {
            "sku": s,
            "name": str(pref_name or "—"),
            "variant_metrics": [],
            "retail_qty_buy_by_shop": [],
            "flow_retail_m12_by_shop": [],
            "retail_shops": [],
            "stock_summary": {},
            "error": None,
            "batch_warning": batch_warning,
            "skip_load": True,
            "batch_display_first": batch_display_first,
            "batch_display_window": batch_display_window,
            "batch_entered_input": batch_entered_input,
            "batch_calc_d_from": batch_calc_d_from,
            "batch_calc_d_to": batch_calc_d_to,
            "artificial_growth_pct": float(artificial_growth_pct or 0.0),
        }
    try:
        pack = build_series(
            s,
            grain,
            d_from,
            d_to,
            float(missed_x),
            int(rolling_days or 28),
            shop_group=shop_group,
            margin_missed_threshold_pct=margin_missed_threshold_pct,
            artificial_growth_pct=float(artificial_growth_pct or 0.0),
            num_flows=clamp_num_flows(num_flows),
            include_offline=True,
            json_safe=True,
        )
        attr = pack.get("attribution") or {}
        name = str(attr.get("name") or "—")
        return {
            "sku": s,
            "name": name,
            "variant_metrics": pack.get("variant_metrics") or [],
            "retail_qty_buy_by_shop": list(pack.get("retail_qty_buy_by_shop") or []),
            "flow_retail_m12_by_shop": list(pack.get("flow_retail_m12_by_shop") or []),
            "retail_shops": list(pack.get("retail_shops") or []),
            "stock_summary": dict(pack.get("stock_summary") or {}),
            "error": None,
            "batch_warning": batch_warning,
            "skip_load": False,
            "batch_display_first": batch_display_first,
            "batch_display_window": batch_display_window,
            "batch_entered_input": batch_entered_input,
            "batch_calc_d_from": batch_calc_d_from,
            "batch_calc_d_to": batch_calc_d_to,
            "batch_earliest_sale": _coerce_date_val(pack.get("earliest_sale_date")),
            "artificial_growth_pct": float(pack.get("artificial_growth_pct") or artificial_growth_pct or 0.0),
        }
    except Exception as e:  # noqa: BLE001
        _dash_log(f"batch build_series error sku={s!r} err={e!r}")
        return {
            "sku": s,
            "name": "—",
            "variant_metrics": [],
            "retail_qty_buy_by_shop": [],
            "flow_retail_m12_by_shop": [],
            "retail_shops": [],
            "stock_summary": {},
            "error": str(e),
            "batch_warning": batch_warning,
            "skip_load": False,
            "batch_display_first": batch_display_first,
            "batch_display_window": batch_display_window,
            "batch_entered_input": batch_entered_input,
            "batch_calc_d_from": batch_calc_d_from,
            "batch_calc_d_to": batch_calc_d_to,
            "artificial_growth_pct": float(artificial_growth_pct or 0.0),
        }


# Letter-size column order (left → right) when size_text is not numeric.
_SIZE_ALPHA_ORDER: tuple[str, ...] = (
    "XXS",
    "XS",
    "XS-T",
    "S",
    "S-T",
    "M",
    "M-T",
    "L",
    "L-T",
    "XL",
    "XL-T",
    "XXL",
    "XXL-T",
    "XXXL",
    "3XL-T",
    "XXXXL",
)
_SIZE_ALPHA_RANK: dict[str, int] = {label: i for i, label in enumerate(_SIZE_ALPHA_ORDER)}
_SIZE_ALPHA_UNKNOWN_RANK = len(_SIZE_ALPHA_ORDER)


def _normalize_alpha_size_label(st: str) -> str:
    t = re.sub(r"\s+", " ", (st or "").strip())
    t = re.sub(r"\s*-\s*", "-", t)
    return t.upper()


def _alpha_size_rank(st: str) -> int:
    norm = _normalize_alpha_size_label(st)
    return _SIZE_ALPHA_RANK.get(norm, _SIZE_ALPHA_UNKNOWN_RANK)


def _size_order_key(st: str) -> tuple:
    """
    Sort key for size labels: numeric / fractional (e.g. 36, 36 2/3) first, then letter
    sizes in ``_SIZE_ALPHA_ORDER``, then any other labels alphabetically.
    """
    t = (st or "").strip() or "—"
    if t == "—":
        return (2, 1e9, t)
    m = re.match(r"^(\d+(?:\.\d+)?)\s+(\d)\s*/\s*(\d+)$", t)
    if m:
        w = float(m.group(1)) + int(m.group(2)) / int(m.group(3))
        return (0, w, t)
    m2 = re.match(r"^(\d+)([.,](\d+))?$", t)
    if m2:
        if m2.group(2) is not None and m2.group(3) is not None:
            w = float(f"{m2.group(1)}.{m2.group(3)}")
        else:
            w = float(m2.group(1))
        return (0, w, t)
    norm = _normalize_alpha_size_label(t)
    return (1, float(_alpha_size_rank(t)), norm)


def _size_mapping_str(sorted_sizes: list[str]) -> str:
    return "|".join(f"S{i + 1}:{s}" for i, s in enumerate(sorted_sizes))


def _sizes_for_product_vms(vms: list) -> list[str]:
    u: set[str] = set()
    for vm in vms or []:
        s = str((vm or {}).get("size_text") or "—").strip() or "—"
        u.add(s)
    return sorted(u, key=_size_order_key)


def _variant_metrics_by_size_lookup(vdf: pd.DataFrame) -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    for _, row in vdf.iterrows():
        key = str(row.get("size_text") or "—").strip() or "—"
        out[key] = row
    return out


def _format_transposed_metric_cell(val: object, col: str, *, total_col: bool = False) -> str:
    """Display string for sizes-on-columns view: ints without decimals; blank zeros in size cells."""
    if col in ("sku", "size_text", "ean"):
        return "—"
    if col in VM_METRIC_COL_INT:
        n = int(round(float(pd.to_numeric(val, errors="coerce") or 0)))
        if n == 0 and not total_col:
            return ""
        return str(n)
    if col in VM_METRIC_COL_ROUND2:
        f = float(pd.to_numeric(val, errors="coerce") or 0)
        if abs(f) < 1e-9 and not total_col:
            return ""
        text = f"{f:.2f}".rstrip("0").rstrip(".")
        return text if text else ("0" if total_col else "")
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    text = str(val).strip()
    return text if text else "—"


def _format_variant_metric_scalar(val: object, col: str) -> object:
    if col in ("sku", "size_text", "ean"):
        return "—"
    if col in VM_METRIC_COL_INT:
        return int(round(float(pd.to_numeric(val, errors="coerce") or 0)))
    if col in VM_METRIC_COL_ROUND2:
        return round(float(pd.to_numeric(val, errors="coerce") or 0), 2)
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    return val


def _sum_variant_metric_column(vdf: pd.DataFrame, col: str) -> object:
    if col in ("sku", "size_text", "ean"):
        return "—"
    if col not in vdf.columns:
        return "—"
    if col in VM_METRIC_COL_INT:
        return int(pd.to_numeric(vdf[col], errors="coerce").fillna(0).round().sum())
    if col in VM_METRIC_COL_ROUND2:
        return round(float(pd.to_numeric(vdf[col], errors="coerce").fillna(0).sum()), 2)
    return "—"


def _build_variant_metrics_transposed_df(
    vdf: pd.DataFrame,
    show: list[str],
    sku: str,
    variant_labels: dict[str, str],
) -> tuple[pd.DataFrame, dict[str, str], str | None, dict[str, str], list[str]]:
    """
    Pivot variant metrics: index = metric labels, columns = SKU + sizes + Total.
    """
    sizes = _sizes_for_product_vms(vdf.to_dict("records"))
    by_size = _variant_metrics_by_size_lookup(vdf)
    sku_label = variant_labels.get("sku", "SKU")
    sku_str = str(sku or "—").strip() or "—"

    rows: list[dict[str, object]] = []
    index_labels: list[str] = []
    index_to_internal: dict[str, str] = {}

    for col in show:
        disp = str(variant_labels.get(col, col))
        index_labels.append(disp)
        index_to_internal[disp] = col
        row: dict[str, object] = {sku_label: sku_str}
        for sz in sizes:
            src = by_size.get(sz)
            raw = src.get(col) if src is not None else None
            row[sz] = _format_transposed_metric_cell(raw, col)
        row["Total"] = _format_transposed_metric_cell(
            _sum_variant_metric_column(vdf, col), col, total_col=True
        )
        rows.append(row)

    out = pd.DataFrame(rows, index=index_labels)
    out.index.name = "Metric"
    renames = {c: variant_labels.get(c, c) for c in show}
    qty_row = variant_labels.get("qty_buy_total", "Qty buy total") if "qty_buy_total" in show else None
    return out, renames, qty_row, index_to_internal, sizes


def _vm_qty_buy_accs(
    vms: list,
    *,
    growth_pct: float = 0.0,
    formula: QtyBuyFormulaConfig | None = None,
) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    cfg = formula or _qty_buy_formula_from_session()
    return compute_channel_accs(vms, cfg, growth_pct=float(growth_pct or 0.0))


def _vm_qty_buy_online_including_m3(
    vms: list,
    *,
    growth_pct: float = 0.0,
    formula: QtyBuyFormulaConfig | None = None,
) -> dict[str, int]:
    on, _, _ = _vm_qty_buy_accs(vms, growth_pct=growth_pct, formula=formula)
    return on


def _vm_qty_buy_offline(
    vms: list,
    *,
    growth_pct: float = 0.0,
    formula: QtyBuyFormulaConfig | None = None,
) -> dict[str, int]:
    _, off, _ = _vm_qty_buy_accs(vms, growth_pct=growth_pct, formula=formula)
    return off


def _vm_qty_buy_retail_total(
    vms: list,
    *,
    growth_pct: float = 0.0,
    formula: QtyBuyFormulaConfig | None = None,
) -> dict[str, int]:
    _, _, re = _vm_qty_buy_accs(vms, growth_pct=growth_pct, formula=formula)
    return re


def _merge_qty_buy_accs(
    channels: list[str],
    on_acc: dict[str, int],
    off_acc: dict[str, int],
    re_acc: dict[str, int],
) -> dict[str, int]:
    out: dict[str, int] = {}
    if _COMBINED_CHANNEL_ONLINE in channels:
        for k, v in on_acc.items():
            out[k] = out.get(k, 0) + int(v)
    if _COMBINED_CHANNEL_OFFLINE in channels:
        for k, v in off_acc.items():
            out[k] = out.get(k, 0) + int(v)
    if _COMBINED_CHANNEL_RETAIL in channels:
        for k, v in re_acc.items():
            out[k] = out.get(k, 0) + int(v)
    return out


def _vm_pivot_summary_for_channels(vms: list, channels: list[str]) -> dict[str, object]:
    """Combined summary built from the same canonical channel rows users see elsewhere."""
    if not channels:
        return _empty_sku_pivot_summary()

    summaries: list[dict[str, object]] = []
    if _COMBINED_CHANNEL_ONLINE in channels:
        summaries.append(_vm_sku_online_summary(vms))
    if _COMBINED_CHANNEL_OFFLINE in channels:
        summaries.append(_vm_sku_offline_summary(vms))
    if _COMBINED_CHANNEL_RETAIL in channels:
        summaries.append(_vm_sku_retail_summary(vms))

    def _sum_visible_int(key: str) -> object:
        vals: list[int] = []
        for row in summaries:
            v = row.get(key)
            if v is None or v is pd.NA:
                continue
            try:
                if pd.isna(v):
                    continue
            except (TypeError, ValueError):
                pass
            vals.append(int(v))
        return int(sum(vals)) if vals else pd.NA

    margin = sum(_float_or_zero(r.get(_QTY_BUY_MARGIN_NUM)) for r in summaries)
    turnover = sum(_float_or_zero(r.get(_QTY_BUY_MARGIN_DEN)) for r in summaries)
    margin_pct = round(100.0 * margin / turnover, 2) if abs(turnover) > 1e-12 else pd.NA
    return {
        QTY_BUY_PIVOT_QTY_SOLD: _sum_visible_int(QTY_BUY_PIVOT_QTY_SOLD),
        QTY_BUY_PIVOT_QTY_IN_BUNDLE: _sum_visible_int(QTY_BUY_PIVOT_QTY_IN_BUNDLE),
        QTY_BUY_PIVOT_QTY_SOLD_ADJ: _sum_visible_int(QTY_BUY_PIVOT_QTY_SOLD_ADJ),
        QTY_BUY_PIVOT_QTY_MISSED: _sum_visible_int(QTY_BUY_PIVOT_QTY_MISSED),
        QTY_BUY_PIVOT_MARGIN_PCT: margin_pct,
        _QTY_BUY_MARGIN_NUM: margin,
        _QTY_BUY_MARGIN_DEN: turnover,
    }


def _pivot_row_qty_channel(
    sku_disp: str,
    name_disp: str,
    entered_disp: str,
    first_display: str,
    wind_display: str,
    calc_window_display: str,
    source: str,
    sorted_sizes: list[str],
    s_cols: list[str],
    acc: dict[str, int],
    *,
    product_summary: dict[str, object] | None = None,
    stock_qty: object = pd.NA,
    stock_value: object = pd.NA,
    artificial_growth_pct: float = 0.0,
    include_source: bool = True,
    warning: str = "",
    include_warning_col: bool = True,
    use_size_mapping_cols: bool = True,
    include_size_mapping_col: bool = True,
) -> dict:
    row: dict = {
        QTY_BUY_PIVOT_SKU: sku_disp,
        QTY_BUY_PIVOT_NAME: name_disp,
        QTY_BUY_PIVOT_FIRST: first_display,
        QTY_BUY_PIVOT_STOCK_QTY: stock_qty,
        QTY_BUY_PIVOT_STOCK_VALUE: stock_value,
        QTY_BUY_PIVOT_WIND: wind_display,
    }
    if include_source:
        row[QTY_BUY_PIVOT_SOURCE] = source
    row[QTY_BUY_PIVOT_GROWTH] = round(float(artificial_growth_pct), 4)
    _ps = product_summary or _vm_sku_product_summary([])
    row[QTY_BUY_PIVOT_QTY_SOLD] = _ps.get(QTY_BUY_PIVOT_QTY_SOLD, pd.NA)
    row[QTY_BUY_PIVOT_QTY_IN_BUNDLE] = _ps.get(QTY_BUY_PIVOT_QTY_IN_BUNDLE, pd.NA)
    row[QTY_BUY_PIVOT_QTY_SOLD_ADJ] = _ps.get(QTY_BUY_PIVOT_QTY_SOLD_ADJ, pd.NA)
    row[QTY_BUY_PIVOT_QTY_MISSED] = _ps.get(QTY_BUY_PIVOT_QTY_MISSED, pd.NA)
    row[QTY_BUY_PIVOT_MARGIN_PCT] = _ps.get(QTY_BUY_PIVOT_MARGIN_PCT, pd.NA)
    row[_QTY_BUY_MARGIN_NUM] = _ps.get(_QTY_BUY_MARGIN_NUM, pd.NA)
    row[_QTY_BUY_MARGIN_DEN] = _ps.get(_QTY_BUY_MARGIN_DEN, pd.NA)
    row[QTY_BUY_PIVOT_TOTAL] = int(sum(int(v) for v in acc.values())) if acc else 0
    if use_size_mapping_cols:
        for i, scol in enumerate(s_cols):
            if i < len(sorted_sizes):
                sz = sorted_sizes[i]
                row[scol] = int(acc.get(sz, 0))
            else:
                row[scol] = pd.NA
    else:
        for scol in s_cols:
            row[scol] = int(acc[scol]) if scol in acc else pd.NA
    if include_size_mapping_col:
        row[QTY_BUY_PIVOT_SIZE_MAP] = _size_mapping_str(sorted_sizes) if sorted_sizes else "—"
    if include_warning_col:
        row[QTY_BUY_PIVOT_WARN] = (warning or "").strip()
    row[QTY_BUY_PIVOT_ENTERED] = (entered_disp or "").strip()
    row[QTY_BUY_PIVOT_CALC_WIN] = calc_window_display
    return row


def _api_formula_bullet_items(text: object) -> list[str]:
    """
    Turn long API/engine strings (often `;`‑separated) into a list of bullet lines.
    If there is no `;`, the whole string is a single item.
    """
    t = (str(text) if text is not None else "").strip()
    if not t or t == "—":
        return []
    t = " ".join(t.split())
    if ";" in t:
        return [c.strip() for c in t.split(";") if c.strip()]
    return [t]


def _st_bulleted_engine_list_html(text: object) -> None:
    """Italic, smaller, disc bullets; no title."""
    items = _api_formula_bullet_items(text)
    if not items:
        st.caption("—")
        return
    li = "".join(
        "<li style=\"font-size:0.9em;font-style:italic;line-height:1.45;margin:0.1em 0 0.25em 0\">"
        f"{html.escape(c)}</li>"
        for c in items
    )
    st.markdown(
        f'<ul style="margin:0.1rem 0 0.65rem 0.5rem;padding-left:1.05rem;list-style-type:disc">{li}</ul>',
        unsafe_allow_html=True,
    )


def _st_bulleted_engine_formulas(title: str, text: object) -> None:
    """Smaller, italic, one bullet per `;` clause from the API (heading + list)."""
    st.markdown(f"**{title}**")
    _st_bulleted_engine_list_html(text)


# Themed <thead> backgrounds for “Sizes / EANs — metrics by variant” (Pandas Styler).
VARIANT_HEADER_BG: dict[str, str] = {
    "online": "#B3E5FC",
    "offline": "#FFE0B2",
    "retail": "#A5D6A7",
    "total": "#E0E0E0",
    "neutral": "#ECEFF1",
}
# Internal `variant_metrics` / display column key → one of the keys in VARIANT_HEADER_BG
VARIANT_METRIC_HEADER_GROUP: dict[str, str] = {
    "sku_size": "neutral",
    "flow1_qty": "online",
    "flow2_qty": "online",
    "flow3_qty": "online",
    "flow4_qty": "online",
    "flow5_qty": "online",
    "flow6_qty": "online",
    "flow_retail": "retail",
    "qty_buy_total": "total",
    "qty_buy_online": "online",
    "qty_sold_online": "online",
    "qty_sold_online_adjusted": "online",
    "missed_qty_est": "online",
    "qty_buy_retail": "retail",
    "qty_retail_sold_m1_2_adj": "retail",
    "qty_retail_sold_m3_plus_adj": "retail",
    "qty_sold_retail_adjusted": "retail",
    "qty_sold_retail": "retail",
    "qty_sold_offline": "offline",
    "qty_sold_offline_in_bundle": "offline",
    "qty_buy_offline": "offline",
    "turnover_offline": "offline",
    "margin_offline": "offline",
    "margin_pct_offline": "offline",
    "turnover_online": "online",
    "margin_online": "online",
    "margin_pct_online": "online",
    "turnover_retail": "retail",
    "margin_retail": "retail",
    "margin_pct_retail": "retail",
    "turnover_total": "total",
    "margin_total": "total",
    "margin_pct_total": "total",
    "qty_sold": "neutral",
    "qty_sold_adjusted": "neutral",
    "qty_retail_sold_m1_2": "retail",
    "qty_retail_sold_m3_plus": "retail",
    "missed_qty_raw": "online",
    "flow1_qty_base": "online",
    "flow2_qty_base": "online",
    "flow3_qty_base": "online",
    "flow4_qty_base": "online",
    "flow5_qty_base": "online",
    "flow6_qty_base": "online",
    "ean": "neutral",
    "conf_id": "neutral",
    "simp_id": "neutral",
    "stock_last": "neutral",
    "oos_days": "neutral",
}

# Hover ⓘ on the Sizes / EANs table — short “equation style” + context (field names = API/variant keys).
VARIANT_METRIC_COL_HELP: dict[str, str] = {
    "flow1_qty": (
        "Receiving units, flow 1. Integer LRM split of **qty_buy_online** by effective F1% + **qty_retail_sold_m3_plus_adj**; "
        "F1 can borrow from F3/F2 if F1 would be 0. (See split_flow_qty_for_variant.)"
    ),
    "flow2_qty": "Receiving units, flow 2. LRM part of **qty_buy_online** for F2% (after F1 priority).",
    "flow3_qty": "Receiving units, flow 3. Online remainder after F1 and F2 (whole units).",
    "flow_retail": (
        "**M1–2 (adj.)** retail qty for the size: **qty_retail_sold_m1_2_adj** (retail in first 60 days on sale, margin-adj., after small M3+→M1–2 nudge if any)."
    ),
    "qty_buy_total": (
        "**qty_buy_total = qty_buy_online + qty_buy_retail** per size. "
        "Each of the three is a **whole number** at EAN/variant (rounded from the float build), so row totals and column sums match."
    ),
    "qty_buy_online": (
        "**qty_buy_online = round(qty_sold_online_adjusted) + round(missed_qty_est)** per size (integers). "
        "At a glance **Qty buy** = round(sum adj.) + round(sum missed) over sizes."
    ),
    "qty_buy_retail": (
        "**qty_buy_retail = round(qty_retail_sold_m1_2_adj + qty_retail_sold_m3_plus_adj)** to a whole number at this EAN "
        "after the optional **≤1** unit reallocation from M3+ to M1–2."
    ),
    "qty_sold_online": "Actual online units sold in the period (per size, channel as loaded).",
    "qty_sold_online_adjusted": "Online **qty_sold** × per-week **margin floor** factor using **online** ISO-week margin %.",
    "missed_qty_est": "Estimated online missed sales (velocity × OOS, gated); added only into **qty_buy_online**.",
    "qty_sold_retail": "Actual retail units sold in the period (per size).",
    "qty_sold_retail_adjusted": "Retail **qty_sold** × per-week **margin floor** factor using **retail** ISO-week margin %.",
    "qty_buy_offline": "**Offline** qty buy from the **Qty Buy formula** (default: round(**qty_sold_offline**) per size).",
    "qty_sold_offline": "Actual **offline** units sold in the period (per size; shop OFFLINE).",
    "qty_sold_offline_in_bundle": "Offline units sold as part of a bundle (`bundle_product_id` set).",
    "turnover_offline": "Offline turnover in the period (per size).",
    "margin_offline": "Offline margin € (per size).",
    "margin_pct_offline": "Offline margin % = margin / turnover (where turnover > 0).",
    "qty_retail_sold_m1_2": "Raw retail in **M1–2** day window (first 60d from effective launch, days in range).",
    "qty_retail_sold_m1_2_adj": "M1–2 raw × margin floor for those days; **flow retail** column uses this (or post–M3+ nudge).",
    "qty_retail_sold_m3_plus": "Raw retail in **M3+** window (from day 61, days in range).",
    "qty_retail_sold_m3_plus_adj": "M3+ after margin floor; can feed **F1** and, up to 1 unit, shift toward M1–2 in **buy** and flow retail.",
    "flow1_qty_base": "Model numerator for F1%: **sid** online in the **first third** of total_days (adj) + missed in that span, vs **sum(qty_buy_online)** for suggested %.",
    "flow2_qty_base": "Model base for F2%: **sid** online in the **second third** of total_days (adj) + missed in that span.",
    "flow3_qty_base": "Model base for F3%: **qty_buy_online** − F1 base − F2 base (before suggested %).",
    "turnover_online": "Online turnover in the period (per size) as in the build.",
    "margin_online": "Online margin € (per size) as in the build.",
    "margin_pct_online": "Online margin % = margin / turnover (where turnover > 0).",
    "turnover_retail": "Retail turnover in the period (per size).",
    "margin_retail": "Retail margin € (per size).",
    "margin_pct_retail": "Retail margin %.",
    "turnover_total": "**turnover_total = turnover_online + turnover_retail** (if both present; else the channel in scope).",
    "margin_total": "**margin_total = margin_online + margin_retail** (same).",
    "margin_pct_total": "Margin % on **total** turnover = margin_total / turnover_total (where turnover > 0).",
    "qty_sold": "Selected-channel / cross-channel **qty_sold** as provided on the row (if present).",
    "qty_sold_adjusted": "**qty_sold** after margin-floor weighting when present on the row.",
    "stock_last": "End-of-range stock snapshot (last in period) for that size, if in payload.",
    "oos_days": "OOS / stock-out days in range for the size (as computed).",
    "missed_qty_raw": "Raw missed component before weekly gate / final missed estimate, if present.",
    "ean": "Barcode / EAN for the size row.",
    "conf_id": "PIM / config id for the row.",
    "simp_id": "Internal simple (variant) id for the row.",
    "sku": "Product SKU (when shown as a column).",
    "size_text": "Size label (when shown as a column).",
}

# Default “Columns to show” for the variant metrics table (SKU — Size is always the **row index**, not a column).
_DEFAULT_VARIANT_METRIC_COLS: list[str] = [
    "flow1_qty",
    "flow2_qty",
    "flow3_qty",
    "flow_retail",
    "qty_buy_total",
    "qty_buy_online",
    "qty_sold_online",
    "qty_sold_online_adjusted",
    "missed_qty_est",
    "qty_buy_retail",
    "qty_retail_sold_m1_2_adj",
    "qty_retail_sold_m3_plus_adj",
    "qty_sold_retail_adjusted",
    "qty_sold_retail",
]


from app.db import image_uri as _product_image_url

def _product_shop_url(url_key):
    return None



def _euro_nl(v: float) -> str:
    return f"€{v:,.2f}".replace(",", " ")


def _pc_float(x: object) -> float | None:
    if x is None:
        return None
    if isinstance(x, float) and pd.isna(x):
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


# Order matches ATTRIBUTION in queries.py; new keys are appended in alphabetical order.
_PRODUCT_ATTR_KEY_ORDER: tuple[str, ...] = (
    "name",
    "sku",
    "conf_id",
    "brand",
    "main_category",
    "type",
    "audience",
    "league",
    "team",
    "is_teamwear",
    "color",
    "collection",
    "campaign",
    "model",
    "first_day_on_sale",
    "last_day_on_sale",
    "fit",
    "subtype",
    "gender",
    "ground",
    "features",
    "purpose",
    "players",
)
_ATTR_LABEL_OVERRIDES: dict[str, str] = {
    "conf_id": "Config ID",
    "sku": "SKU",
    "type": "Type",
    "subtype": "Subtype",
    "main_category": "Main category",
    "is_teamwear": "Team wear",
    "first_day_on_sale": "First day on sale",
    "last_day_on_sale": "Last day on sale",
    "players": "Players / icons",
    "ground": "Ground / surface",
    "audience": "Audience",
    "features": "Features",
    "purpose": "Purpose",
    "gender": "Gender",
}


def _fmt_attr_val(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "—"
    if hasattr(v, "isoformat"):
        s = str(v)[:19]
    else:
        s = str(v).strip()
    if s == "":
        return "—"
    return s


def _attr_display_label(key: str) -> str:
    if key in _ATTR_LABEL_OVERRIDES:
        return _ATTR_LABEL_OVERRIDES[key]
    return " ".join(part.capitalize() for part in str(key).replace("_", " ").split())


def _iter_product_detail_rows(
    attr: dict, *, exclude: frozenset[str] = frozenset()
) -> list[tuple[str, str]]:
    """Stable (label, value) pairs; unknown keys are appended in alphabetical order."""
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for k in _PRODUCT_ATTR_KEY_ORDER:
        if k in attr and k not in exclude:
            seen.add(k)
            out.append((_attr_display_label(k), _fmt_attr_val(attr[k])))
    for k in sorted(k for k in attr if k not in seen and k not in exclude):
        out.append((_attr_display_label(k), _fmt_attr_val(attr[k])))
    return out


def _split_attr_rows_in_thirds(
    rows: list[tuple[str, str]],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    """Evenly split ordered rows into three parts (larger first columns when n % 3 != 0)."""
    n = len(rows)
    if n == 0:
        return [], [], []
    base, rem = divmod(n, 3)
    s0 = base + (1 if rem > 0 else 0)
    s1 = s0 + base + (1 if rem > 1 else 0)
    return rows[:s0], rows[s0:s1], rows[s1:]


def _html_attr_pair_grid(rows: list[tuple[str, str]]) -> str:
    """2-column field grid (label / value) for the product details pane."""
    if not rows:
        return ""
    parts: list[str] = []
    for lb, v in rows:
        parts.append(
            f'<div style="font-size:12px;color:#6b7280;padding:4px 8px 4px 0;'
            f"border-bottom:1px solid #f0f0f0;align-self:stretch;\">{html.escape(lb)}</div>"
        )
        parts.append(
            f'<div style="font-size:13px;color:#1f2937;padding:4px 0 4px 0;'
            f"border-bottom:1px solid #f0f0f0;word-break:break-word;\">{html.escape(v)}</div>"
        )
    return (
        f'<div style="display:grid;grid-template-columns:minmax(100px,38%) 1fr;'
        f'column-gap:6px;align-items:start;row-gap:0">'
        + "".join(parts)
        + "</div>"
    )


def _format_shop_price_block(pc: dict | None) -> str:
    sp = _pc_float(pc.get("sale_price")) if pc else None
    rp = _pc_float(pc.get("rrp")) if pc else None
    if sp is not None and rp is not None and sp < rp:
        return (
            f'<div style="margin-top:10px;font-size:15px;">'
            f'<span style="color:#BF2200;font-weight:700;">{_euro_nl(sp)}</span>'
            f'<span style="color:#888;margin-left:8px;text-decoration:line-through;">{_euro_nl(rp)}</span>'
            f"</div>"
        )
    if sp is not None:
        return f'<div style="margin-top:10px;font-size:15px;font-weight:600;color:#333;">{_euro_nl(sp)}</div>'
    if rp is not None:
        return f'<div style="margin-top:10px;font-size:15px;color:#333;">{_euro_nl(rp)}</div>'
    return ""


def _render_product_section_streamlit(pc: dict | None, attr: dict) -> None:
    """
    Shop image & prices (left); name + up to three PIM field columns (right, scrollable).
    Extend _PRODUCT_ATTR_KEY_ORDER / _ATTR_LABEL_OVERRIDES when ATTRIBUTION changes.
    """
    title = html.escape(str(attr.get("name") or "—"))
    short_sku = html.escape(str(attr.get("sku") or ""))
    href = _product_shop_url(str(pc.get("url_key")).strip() if pc and pc.get("url_key") else None)
    img_src = _product_image_url(pc.get("image_id")) if pc else None
    _rows = _iter_product_detail_rows(attr, exclude=frozenset({"name"}))
    _a, _b, _c = _split_attr_rows_in_thirds(_rows)

    if img_src:
        img = (
            f'<img src="{html.escape(img_src)}" alt="{title}" '
            "style=\"width:168px;height:168px;object-fit:contain;border-radius:8px;"
            'border:1px solid #e0e0e0;background:#fff;display:block;margin:0 auto;" />'
        )
    else:
        img = (
            '<div style="width:168px;height:120px;margin:0 auto;display:flex;align-items:center;'
            'justify-content:center;border:1px dashed #ccc;border-radius:8px;color:#999;font-size:12px;">'
            "No image</div>"
        )

    price_html = _format_shop_price_block(pc)
    if href:
        shop_inner = (
            f'<a href="{html.escape(href)}" target="_blank" rel="noopener noreferrer" '
            f'style="text-decoration:none;color:inherit;">{img}{price_html}</a>'
        )
    else:
        shop_inner = f"{img}{price_html}"
    link_hint = (
        ''
        if href
        else ""
    )
    shop_col = f"""
<div style="flex:0 0 200px;max-width:200px;padding:4px 8px 0 0;text-align:center;border-right:1px solid #ececec;box-sizing:border-box;">
{shop_inner}
{link_hint}
</div>
"""
    if not _rows:
        _detail_scroll = (
            '<div style="color:#9ca3af;font-size:13px;padding:4px 0;">No PIM details for this SKU.</div>'
        )
    elif len(_rows) == 1:
        _detail_scroll = f"""
  <div style="max-height:min(420px, 55vh); overflow-y:auto; padding-right:4px; margin:0 -4px 0 0;">
    {_html_attr_pair_grid(_a)}
  </div>"""
    else:
        _g0 = _html_attr_pair_grid(_a)
        _g1 = _html_attr_pair_grid(_b)
        _g2 = _html_attr_pair_grid(_c)
        _detail_scroll = f"""
  <div style="max-height:min(420px, 55vh); overflow-y:auto; padding-right:4px; margin:0 -4px 0 0;">
    <div style="display:flex; flex-wrap:wrap; align-items:stretch; gap:10px 14px; justify-content:space-between;">
      <div style="flex:1 1 150px; min-width:0;">{_g0}</div>
      <div style="flex:1 1 150px; min-width:0;">{_g1}</div>
      <div style="flex:1 1 150px; min-width:0;">{_g2}</div>
    </div>
  </div>"""
    detail_col = f"""
<div style="flex:1;min-width:0;padding-left:16px;display:flex;flex-direction:column;">
  <div style="font-size:1.15rem;font-weight:600;color:#111827;line-height:1.35;margin:0 0 4px 0;">{title}</div>
  {f'<div style="font-size:13px;color:#6b7280;margin:0 0 12px 0;">{short_sku}</div>' if short_sku else '<div style="margin-bottom:12px;"></div>'}
  <div style="font-size:11px;font-weight:600;letter-spacing:0.04em;text-transform:uppercase;color:#9ca3af;margin:0 0 8px 0;">Product details</div>
{_detail_scroll}
</div>
"""
    st.markdown(
        f"""
<div style="display:flex; flex-wrap:wrap; align-items:flex-start; gap:0 12px; padding:16px 18px; border:1px solid #e5e7eb;
            border-radius:12px; background:linear-gradient(180deg, #fcfcfd 0%, #f9fafb 100%); max-width:100%; box-sizing:border-box;">
{shop_col}
{detail_col}
</div>
""",
        unsafe_allow_html=True,
    )


GRAIN_LABELS: dict[str, str] = {
    "daily": "Calendar — daily",
    "weekly": "Calendar — weekly (ISO weeks)",
    "monthly": "Calendar — monthly",
    "since_fs_day": "Since first sale — days (day index)",
    "since_fs_week": "Since first sale — weeks (7-day blocks)",
    "since_fs_month": "Since first sale — months (30-day blocks)",
}


def _render_header():
    st.title("Future Buying")
    st.caption("Season planning  ·  Synthetic catalogue  ·  Jan 2025 – Dec 2026  ·  Try ARC01, ARC02 or ARC03")
    

def _inject_loading_overlay_css() -> None:
    """Gray full-page overlay while ``st.spinner`` is active."""
    st.markdown(
        """
<style>
div[data-testid="stSpinner"] {
  position: fixed !important;
  inset: 0 !important;
  width: 100vw !important;
  height: 100vh !important;
  max-width: none !important;
  background: rgba(120, 120, 120, 0.45) !important;
  z-index: 999999 !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
}
div[data-testid="stSpinner"] > div {
  background: #fff !important;
  border-radius: 12px !important;
  box-shadow: 0 8px 32px rgba(0, 0, 0, 0.18) !important;
  padding: 1.75rem 2.25rem !important;
  min-width: 11rem !important;
  text-align: center !important;
  font-size: 1.15rem !important;
  font-weight: 600 !important;
  color: #111827 !important;
}
div[data-testid="stSpinner"] svg {
  width: 2.5rem !important;
  height: 2.5rem !important;
  margin-bottom: 0.75rem !important;
}
</style>
""",
        unsafe_allow_html=True,
    )


@contextlib.contextmanager
def _loading_overlay():
    _inject_loading_overlay_css()
    with st.spinner("Loading…"):
        yield


_render_header()


def _at_a_glance_display_format(df: pd.DataFrame) -> pd.DataFrame:
    """Display strings for At a glance (numeric `_gl_df` stays separate for CSV)."""
    out_rows: list[dict[str, str]] = []
    for _, r in df.iterrows():
        margin_pct = float(r["Margin %"])
        tnr = float(r["Turnover"])
        mge = float(r["Margin (€)"])
        sv = float(r["Stock value (€)"])
        tpur = float(
            r.get("Total Purchased (Fair) (€)", r.get("Total Purchased", 0) or 0) or 0
        )
        _ratio = r["T/O : T/P"]
        try:
            _rv = float(_ratio)
            _r_ok = math.isfinite(_rv)
        except (TypeError, ValueError):
            _r_ok = False
        ratio_s = f"{_rv:.2f}×" if _r_ok else "—"
        try:
            _qsa_raw = r["Qty sold (adj.)"]
            if _qsa_raw is pd.NA or (isinstance(_qsa_raw, float) and math.isnan(_qsa_raw)):
                _qsa_s = "—"
            else:
                _qsa_s = f"{int(_qsa_raw):,}"
        except (KeyError, TypeError, ValueError):
            _qsa_s = "—"
        try:
            _qm_raw = r["Qty Missed (est.)"]
            if _qm_raw is pd.NA or (isinstance(_qm_raw, float) and math.isnan(_qm_raw)):
                _qm_s = "—"
            else:
                _qm_s = f"{int(_qm_raw):,}"
        except (KeyError, TypeError, ValueError):
            _qm_s = "—"
        _ag_s = _fmt_growth_pct_display(r.get("Growth %"))
        out_rows.append(
            {
                "Channel": str(r["Channel"]),
                "Qty sold": f"{int(r['Qty sold']):,}",
                "Qty sold (adj.)": _qsa_s,
                "Qty Missed (est.)": _qm_s,
                "Growth %": _ag_s,
                "Qty Buy": f"{int(r['Qty Buy']):,}",
                "Qty in bundle": f"{int(r['Qty in bundle']):,}",
                "Turnover (€)": f"€{round(tnr):,}",
                "Margin (€)": f"€{round(mge):,}",
                "Margin %": f"{margin_pct:.1f}%",
                "Received Qty": f"{int(r['Received Qty']):,}",
                "Total Purchased (Fair) (€)": f"€{round(tpur):,}",
                "T/O : T/P": ratio_s,
                "Qty to Receive (Total)": f"{int(r['Qty to Receive (Total)']):,}",
                "Avg PH (€)": f"€{float(r['Avg PH (€)']):,.2f}",
                "Stock qty": f"{int(r['Stock qty']):,}",
                "Stock value (€)": f"€{round(sv):,}",
            }
        )
    return pd.DataFrame(out_rows)


def _retail_glimpse_notes(data: dict) -> None:
    """Short notes under At a glance: top retail shops and best retail sizes in the period."""
    rs = data.get("retail_shops") or []
    best = str(data.get("retail_best_sizes") or "").strip()
    with_qty = [r for r in rs if float(r.get("period_qty_sold") or 0) > 0]
    t3 = sorted(with_qty, key=lambda r: -float(r.get("period_qty_sold") or 0))[:3]
    if t3:
        parts: list[str] = []
        for r in t3:
            q = float(r.get("period_qty_sold") or 0)
            name = (str(r.get("shop_name") or "").strip() or str(r.get("shop_code") or "—")).strip()
            q_s = str(int(q)) if abs(q - int(q)) < 1e-6 else f"{q:.2f}".rstrip("0").rstrip(".")
            parts.append(f"{name}: {q_s}")
        st.caption("**Top-3 retail shops (period, by qty):** " + " | ".join(parts))
    if best and best not in ("—", ""):
        st.caption("**Best Retail Sizes:** " + best)


def _at_a_glance_subheader_help(data: dict) -> str:
    """Help text (ⓘ) for the 'At a glance' heading: table tips + chart/missed context."""
    try:
        _mpf = float(data.get("margin_missed_threshold_pct", 40))
    except (TypeError, ValueError):
        _mpf = 40.0
    return (
        "The **period line** above the table uses the same window as **total_days** in the data: from "
        "**max(period start, first day on sale)** through the period end, inclusive (or the selected range only if "
        "no first on sale). "
        "Hover ⓘ on a column name for a short definition. CSV = raw numbers. "
        "If this product has **size-level** metrics, Qty sold / (adj) / Missed / **Qty buy** and € turnover & margin for "
        "**Online** and **Retail** are **sums of the same fields** as in *Sizes / EANs* so the two stay aligned. "
        "Charts follow the sidebar channel; missed online uses (×"
        f"{data.get('missed_x')}, rolling {data.get('rolling_days')} d, margin floor {_mpf:.1f}%)."
    )


def _parse_first_day_attr(attr: dict) -> date | None:
    v = attr.get("first_day_on_sale")
    if v is None:
        return None
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    if isinstance(v, str):
        return date.fromisoformat(v[:10])
    return None


def _coerce_date_val(v) -> date | None:
    if v is None:
        return None
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    if isinstance(v, str):
        return date.fromisoformat(v[:10])
    return None


def _preflight_refetch_overview_channel_grain(data: dict) -> dict:
    """
    If Overview channel/grain widgets already exist in session (from a prior run), compare to ``data`` and
    refetch when they differ — so **At a glance** and the rest of the tab see the same payload as the chart.
    """
    if not data or not str(data.get("sku") or "").strip():
        return data
    sku = str(data["sku"])
    ks, kg = f"ov_shop__{sku}", f"ov_grain__{sku}"
    if ks not in st.session_state or kg not in st.session_state:
        return data
    _sp = str(st.session_state[ks]).lower().strip()
    _shop_opts_pf = ["online", "retail"]
    if bool(st.session_state.get("sidebar_include_offline")):
        _shop_opts_pf = ["online", "offline", "retail"]
    if _sp not in _shop_opts_pf:
        _sp = "online"
    _gp = str(st.session_state[kg]).strip()
    _grain_keys = list(GRAIN_LABELS.keys())
    if _gp not in _grain_keys:
        return data
    _cur_shop = str(data.get("shop_group") or "online").lower().strip()
    if _cur_shop not in _shop_opts_pf:
        _cur_shop = "online"
    _cur_grain = str(data.get("grain") or "daily").strip()
    if _cur_grain not in _grain_keys:
        _cur_grain = _grain_keys[0]
    _agp_ui = float(st.session_state.get("sidebar_artificial_growth_pct") or 0.0)
    _agp_data = float(data.get("artificial_growth_pct") or 0.0)
    _inc_ui = bool(st.session_state.get("sidebar_include_offline"))
    _inc_data = bool(data.get("include_offline"))
    if _sp == _cur_shop and _gp == _cur_grain and abs(_agp_ui - _agp_data) < 1e-6 and _inc_ui == _inc_data:
        return data
    d_from = _coerce_date_val(data.get("date_from"))
    d_to = _coerce_date_val(data.get("date_to"))
    if d_from is None or d_to is None:
        return data
    try:
        _dash_log(
            f"overview refetch start sku={sku!r} shop={_sp!r} grain={_gp!r} range={d_from}->{d_to}"
        )
        with st.spinner("Reloading series…"):
            new_data = build_series(
                sku,
                Grain(_gp),
                d_from,
                d_to,
                float(data.get("missed_x", 1.0) or 1.0),
                int(data.get("rolling_days", 28) or 28),
                shop_group=_sp,
                margin_missed_threshold_pct=float(data.get("margin_missed_threshold_pct", 40.0) or 40.0),
                artificial_growth_pct=_agp_ui,
                num_flows=clamp_num_flows(
                    int(data.get("num_flows") or st.session_state.get("sidebar_num_flows") or FLOW_COUNT_DEFAULT)
                ),
                include_offline=_inc_ui,
                json_safe=True,
            )
        st.session_state["data"] = new_data
        _nvm = len(new_data.get("variant_metrics") or [])
        _dash_log(f"overview refetch ok sku={sku!r} variant_rows={_nvm}")
        return new_data
    except LookupError as e:
        _dash_log(f"overview refetch fail sku={sku!r} err={e!r}")
        st.error(str(e))
        return data
    except ValueError as e:
        _dash_log(f"overview refetch fail sku={sku!r} err={e!r}")
        st.error(str(e))
        return data
    except Exception as e:  # noqa: BLE001
        _dash_log(f"overview refetch fail sku={sku!r} err={e!r}")
        st.error(str(e))
        return data


def _render_overview_channel_grain_selectors(data: dict) -> None:
    """Sales & stock channel + time grain (same keys as preflight); place directly above the Overview chart."""
    if not data or not str(data.get("sku") or "").strip():
        return
    sku = str(data["sku"])

    def _fmt_shop_sel(x: str) -> str:
        if x == "online":
            return "Online — web sales + WEB-STOCK & INBOUND stock"
        if x == "offline":
            return "Offline — OFFLINE shop sales only (no stock / purchase)"
        return "Retail — store sales + mapped local / store warehouse stock"

    _grain_keys = list(GRAIN_LABELS.keys())
    _cur_shop = str(data.get("shop_group") or "online").lower().strip()
    _shop_opts = ["online", "retail"]
    if bool(st.session_state.get("sidebar_include_offline")):
        _shop_opts = ["online", "offline", "retail"]
    if _cur_shop not in _shop_opts:
        _cur_shop = "online"
    _shop_idx = _shop_opts.index(_cur_shop)
    _cur_grain = str(data.get("grain") or "daily").strip()
    if _cur_grain not in _grain_keys:
        _cur_grain = _grain_keys[0]
    _g_idx = _grain_keys.index(_cur_grain)
    _oc1, _oc2 = st.columns(2)
    with _oc1:
        st.selectbox(
            "Sales & stock channel",
            options=_shop_opts,
            format_func=_fmt_shop_sel,
            index=_shop_idx,
            key=f"ov_shop__{sku}",
        )
    with _oc2:
        st.selectbox(
            "Time grain",
            options=_grain_keys,
            format_func=lambda k: GRAIN_LABELS[k],
            index=_g_idx,
            key=f"ov_grain__{sku}",
        )


def _at_a_glance_period_caption(data: dict) -> str | None:
    """
    Line above the table: N days and effective range (inclusive), aligned with ``total_days`` in the API:
    start = max(date_from, first day on sale) when first is known; else date_from. End = date_to.
    """
    d_from = _coerce_date_val(data.get("date_from"))
    d_to = _coerce_date_val(data.get("date_to"))
    if d_from is None or d_to is None:
        return None
    if d_to < d_from:
        d_from, d_to = d_to, d_from
    first = _parse_first_day_attr(data.get("attribution") or {})
    start = d_from
    if first is not None:
        start = max(d_from, first)
    b = f"{d_to:%b} {d_to.day}, {d_to:%y}"
    if start > d_to:
        a0 = f"{d_from:%b} {d_from.day}, {d_from:%y}"
        return f"0 days - selected {a0} to {b}"
    n = (d_to - start).days + 1
    a = f"{start:%b} {start.day}, {start:%y}"
    return f"{n} days - from {a} to {b}"


def _at_a_glance_table_style(
    _df: pd.DataFrame, metric_bg: str = "#eef2ff", metric_total_bg: str = "#c8d4f8", total_row_bg: str = "#e8f4fc"
) -> pd.DataFrame:
    """Styler.apply(…, axis=None); highlights metric columns; bold + band on Total row."""
    metric_cols = {"Qty Buy", "Margin %", "T/O : T/P"}
    if "Channel" not in _df.columns:
        return pd.DataFrame("", index=_df.index, columns=_df.columns)
    out = pd.DataFrame("", index=_df.index, columns=_df.columns, dtype=object)
    for i, idx in enumerate(_df.index):
        is_total = str(_df.at[idx, "Channel"]).strip() == "Total"
        for col in _df.columns:
            parts: list[str] = []
            if is_total:
                parts.append("font-weight: 700")
                if col in metric_cols:
                    parts.append(f"background-color: {metric_total_bg}")
                else:
                    parts.append(f"background-color: {total_row_bg}")
                parts.append("border-top: 2px solid #1abc9c")
            else:
                if col in metric_cols:
                    parts.append(f"background-color: {metric_bg}")
            out.at[idx, col] = "; ".join(p for p in parts if p) if parts else ""
    return out


def _at_a_glance_qty_buy_size_pivot(
    data: dict,
    *,
    formula: QtyBuyFormulaConfig | None = None,
    growth_pct: float | None = None,
) -> pd.DataFrame:
    """
    Qty Buy pivot from ``variant_metrics`` and the interactive formula.
    """
    vm = list(data.get("variant_metrics") or [])
    if not vm:
        return pd.DataFrame()
    cfg = formula or _qty_buy_formula_from_session()
    _agp = float(
        growth_pct
        if growth_pct is not None
        else (data.get("artificial_growth_pct") or 0.0)
    )
    sizes = sorted(
        {
            str((r or {}).get("size_text") or "—").strip() or "—"
            for r in vm
        },
        key=_size_order_key,
    )
    if not sizes:
        return pd.DataFrame()
    on_acc, off_acc, re_acc = _vm_qty_buy_accs(vm, growth_pct=_agp, formula=cfg)
    sku = str((data.get("attribution") or {}).get("sku") or "—")
    on_total = int(sum(int(v) for v in on_acc.values()))
    re_total = int(sum(int(v) for v in re_acc.values()))
    off_total = int(sum(int(v) for v in off_acc.values()))
    rows: list[dict[str, object]] = []
    rows.append(
        {
            "SKU": sku,
            "Channel": "Online",
            "Growth %": round(_agp, 4),
            "Qty Buy (total)": on_total,
            **{s: int(on_acc.get(s, 0)) for s in sizes},
        }
    )
    if bool(data.get("include_offline")):
        rows.append(
            {
                "SKU": sku,
                "Channel": "Offline",
                "Growth %": round(_agp, 4),
                "Qty Buy (total)": off_total,
                **{s: int(off_acc.get(s, 0)) for s in sizes},
            }
        )
    rows.append(
        {
            "SKU": sku,
            "Channel": "Retail",
            "Growth %": round(_agp, 4),
            "Qty Buy (total)": re_total,
            **{s: int(re_acc.get(s, 0)) for s in sizes},
        }
    )
    return pd.DataFrame(rows, columns=["SKU", "Channel", "Growth %", "Qty Buy (total)", *sizes])


def _missed_chart_start(d_from: date, d_to: date, attr: dict) -> date:
    """X-axis origin: first_day_on_sale if valid and in [d_from, d_to], else period start."""
    fd = _parse_first_day_attr(attr)
    if fd is not None and d_from <= fd <= d_to:
        return fd
    return d_from


def _filter_missed_rows_from_date(rows: list[dict], start: date) -> list[dict]:
    out: list[dict] = []
    for r in rows:
        rd = _coerce_date_val(r.get("d"))
        if rd is not None and rd >= start:
            out.append(r)
    return out


def _filter_weekly_margin_after_first_sale(wmg: list[dict], attr: dict) -> list[dict]:
    """Keep rows whose ISO ``week_start`` (Monday) is on or after the week containing **first day on sale**."""
    if not wmg:
        return []
    first = _parse_first_day_attr(attr)
    if first is None:
        return list(wmg)
    floor_wk = week_key(first)
    out: list[dict] = []
    for r in wmg:
        ws = r.get("week_start")
        if ws is None:
            continue
        try:
            wk = date.fromisoformat(str(ws)[:10])
        except ValueError:
            continue
        if wk >= floor_wk:
            out.append(r)
    return out


def _hover_html_from_missed_daily_slice(sub: pd.DataFrame, missed_x: float, rolling_days: int) -> str:
    """Same rich hover as the **Missed sales (estimate)** chart (product total / all sizes)."""
    if sub is None or len(sub) == 0:
        return "—"
    sub = sub.sort_values("d") if "d" in sub.columns else sub
    m_est = float(pd.to_numeric(sub["missed_units_est"], errors="coerce").fillna(0).sum())
    if "missed_units_raw" in sub.columns:
        m_raw = float(pd.to_numeric(sub["missed_units_raw"], errors="coerce").fillna(0).sum())
    else:
        m_raw = m_est
    mb = _merge_missed_by_size_for_bucket(
        [x for x in sub["missed_by_size"].tolist()] if "missed_by_size" in sub.columns else []
    )
    msi = None
    if "missed_sales_included" in sub.columns:
        msi = bool(pd.Series(sub["missed_sales_included"]).fillna(False).astype(bool).max())
    wmp = None
    if "weekly_margin_pct" in sub.columns and sub["weekly_margin_pct"].notna().any():
        wser = pd.to_numeric(sub["weekly_margin_pct"], errors="coerce")
        if wser.notna().any():
            wmp = float(wser.mean())
    return _format_missed_hover_html(m_est, m_raw, mb, msi, wmp, missed_x, rolling_days, "all")


def _missed_est_hover_by_group(
    m: pd.DataFrame,
    group_col: str,
    missed_x: float,
    rolling_days: int,
) -> pd.DataFrame:
    """Per bucket: summed missed (est.) + hover HTML (aligned with ``rollup_missed`` weekly/monthly idea)."""
    rows: list[dict] = []
    for gval, sub in m.groupby(group_col, sort=True):
        me = float(pd.to_numeric(sub["missed_units_est"], errors="coerce").fillna(0).sum())
        mr = (
            float(pd.to_numeric(sub["missed_units_raw"], errors="coerce").fillna(0).sum())
            if "missed_units_raw" in sub.columns
            else me
        )
        mb = _merge_missed_by_size_for_bucket(
            [x for x in sub["missed_by_size"].tolist()] if "missed_by_size" in sub.columns else []
        )
        msi = None
        if "missed_sales_included" in sub.columns:
            msi = bool(pd.Series(sub["missed_sales_included"]).fillna(False).astype(bool).max())
        wmp = None
        if "weekly_margin_pct" in sub.columns and sub["weekly_margin_pct"].notna().any():
            wser = pd.to_numeric(sub["weekly_margin_pct"], errors="coerce")
            if wser.notna().any():
                wmp = float(wser.mean())
        hov = _format_missed_hover_html(me, mr, mb, msi, wmp, missed_x, rolling_days, "all")
        rows.append({group_col: gval, "missed_units_est": me, "hover_missed": hov})
    return pd.DataFrame(rows)


def attach_missed_to_overview(
    overview: pd.DataFrame,
    xf: str,
    missed_daily: list[dict],
    attr: dict,
    *,
    missed_x: float = 1.0,
    rolling_days: int = 28,
) -> pd.DataFrame:
    """Align daily missed (est.) to overview x-axis (calendar or since–first-sale buckets) + rich hover text."""
    if overview.empty or not missed_daily:
        out = overview.copy()
        if "missed_units_est" not in out.columns:
            out["missed_units_est"] = 0.0
        out["hover_missed"] = ""
        return out

    m = pd.DataFrame(missed_daily)
    m["d"] = pd.to_datetime(m["d"])
    o = overview.copy()

    if xf == "d":
        o["_jd"] = pd.to_datetime(o["d"]).dt.normalize()
        m["_jd"] = m["d"].dt.normalize()
        rows: list[dict] = []
        for jd, sub in m.groupby("_jd", sort=True):
            me = float(sub["missed_units_est"].sum())
            hv = _hover_html_from_missed_daily_slice(sub, missed_x, rolling_days)
            rows.append({"_jd": jd, "missed_units_est": me, "hover_missed": hv})
        mg = pd.DataFrame(rows)
        out = o.merge(mg, on="_jd", how="left").drop(columns=["_jd"])
        out["missed_units_est"] = pd.to_numeric(out["missed_units_est"], errors="coerce").fillna(0.0)
        out["hover_missed"] = out["hover_missed"].fillna("")
        return out

    fd = _parse_first_day_attr(attr)
    if fd is None:
        out = o.copy()
        out["missed_units_est"] = 0.0
        out["hover_missed"] = ""
        return out

    m["since_fs"] = m["d"].dt.date.map(lambda x: (x - fd).days)
    if xf == "since_fs":
        mg = _missed_est_hover_by_group(m, "since_fs", missed_x, rolling_days)
        out = o.merge(mg, on="since_fs", how="left")
        out["missed_units_est"] = pd.to_numeric(out["missed_units_est"], errors="coerce").fillna(0.0)
        out["hover_missed"] = out["hover_missed"].fillna("")
        return out
    if xf == "since_fs_week":
        m["since_fs_week"] = m["since_fs"] // 7
        mg = _missed_est_hover_by_group(m, "since_fs_week", missed_x, rolling_days)
        out = o.merge(mg, on="since_fs_week", how="left")
        out["missed_units_est"] = pd.to_numeric(out["missed_units_est"], errors="coerce").fillna(0.0)
        out["hover_missed"] = out["hover_missed"].fillna("")
        return out
    if xf == "since_fs_month":
        m["since_fs_month"] = m["since_fs"] // 30
        mg = _missed_est_hover_by_group(m, "since_fs_month", missed_x, rolling_days)
        out = o.merge(mg, on="since_fs_month", how="left")
        out["missed_units_est"] = pd.to_numeric(out["missed_units_est"], errors="coerce").fillna(0.0)
        out["hover_missed"] = out["hover_missed"].fillna("")
        return out

    out = o.copy()
    out["missed_units_est"] = 0.0
    out["hover_missed"] = ""
    return out


def _merge_missed_by_size_for_bucket(
    part_lists: list[object],
) -> list[dict[str, object]]:
    """Sum per simple_id across days in a bucket (for weekly / monthly rollups)."""
    acc: dict[int, dict[str, object]] = {}
    for lst in part_lists:
        if not isinstance(lst, list):
            continue
        for p in lst:
            if not isinstance(p, dict):
                continue
            try:
                sid = int(p.get("simp_id", -1))
            except (TypeError, ValueError):
                continue
            if sid < 0:
                continue
            raw = float(p.get("missed_raw", 0) or 0)
            est = float(p.get("missed_est", 0) or 0)
            if sid not in acc:
                acc[sid] = {
                    "simp_id": sid,
                    "size": str(p.get("size", "—")),
                    "missed_raw": 0.0,
                    "missed_est": 0.0,
                }
            a = acc[sid]
            a["missed_raw"] = float(a["missed_raw"]) + raw
            a["missed_est"] = float(a["missed_est"]) + est
    out = list(acc.values())
    out.sort(key=lambda x: -float(x.get("missed_est", 0) or 0))
    return out


def _sum_online_qty_by_sid_for_bucket(maps: list[object]) -> dict[str, float]:
    out: dict[str, float] = {}
    for m in maps:
        if not isinstance(m, dict):
            continue
        for k, v in m.items():
            ks = str(k)
            out[ks] = out.get(ks, 0.0) + float(v or 0.0)
    return out


def _format_missed_hover_html(
    missed_est: float,
    missed_raw: float,
    missed_by_size: list[object] | None,
    missed_sales_included: object,
    weekly_margin_pct: object,
    missed_x: float,
    rolling_days: int,
    focus_mode: str,
) -> str:
    """Plotly HTML hover: breakdown by size and context."""
    gtxt = "ON" if missed_sales_included is True else ("OFF" if missed_sales_included is False else "—")
    if weekly_margin_pct is not None and not (
        isinstance(weekly_margin_pct, float) and math.isnan(weekly_margin_pct)
    ) and not pd.isna(weekly_margin_pct):
        try:
            wms = f"{float(weekly_margin_pct):.2f}%"
        except (TypeError, ValueError):
            wms = "—"
    else:
        wms = "—"
    head = [
        f"<b>After gate (total)</b> {float(missed_est):.3f} &nbsp;|&nbsp; raw {float(missed_raw):.3f}",
        f"Week margin (online) {wms} &nbsp;|&nbsp; gate {gtxt}",
        f"Missed ×{float(missed_x):g} &nbsp;|&nbsp; rolling {int(rolling_days)}d",
    ]
    if focus_mode == "all":
        head.append("<b>By size (OOS → × roll avg, then week gate):</b>")
    else:
        head.append(f"<b>Size focus:</b> {focus_mode}")
    parts = [p for p in (missed_by_size or []) if isinstance(p, dict)]
    if not parts:
        head.append("  (no per-size rows — load data with a recent backend)")
    else:
        nmax = 30 if focus_mode == "all" else 5
        for p in parts[:nmax]:
            stx = str(p.get("size", "—"))
            est = float(p.get("missed_est", 0) or 0)
            raw = float(p.get("missed_raw", 0) or 0)
            head.append(f"  {stx}: est {est:.3f} (raw {raw:.3f})")
        if len(parts) > nmax:
            head.append(f"  … +{len(parts) - nmax} more")
    return "<br>".join(head)


def _missed_period_totals_by_simple_id(missed_rows: list[dict]) -> dict[int, float]:
    """Total missed (est., after week gate) per `simp_id` over the given daily rows."""
    from collections import defaultdict

    by_sid: dict[int, float] = defaultdict(float)
    for r in missed_rows or []:
        parts = r.get("missed_by_size")
        if not isinstance(parts, list):
            continue
        for p in parts:
            if not isinstance(p, dict):
                continue
            try:
                sid = int(p.get("simp_id", -1))
            except (TypeError, ValueError):
                continue
            if sid < 0:
                continue
            by_sid[sid] += float(p.get("missed_est", 0) or 0.0)
    return dict(by_sid)


def _default_missed_size_select_index(
    size_opts: list[tuple[str, str]],
    missed_rows: list[dict],
) -> int:
    """
    Preselect the one size (not "all") with the highest total missed (est. after week gate) in
    `missed_rows`. If all per-size totals are 0 (or there are no sizes), use index 0 = all sizes.
    """
    if not size_opts or len(size_opts) <= 1:
        return 0
    totals = _missed_period_totals_by_simple_id(missed_rows)
    best_idx = 0
    best_v = 0.0
    for i, (k, _lbl) in enumerate(size_opts):
        if k == "all" or not str(k).strip().isdigit():
            continue
        try:
            sid = int(k)
        except (TypeError, ValueError):
            continue
        v = float(totals.get(sid, 0.0))
        if v > best_v:
            best_v = v
            best_idx = i
    if best_v <= 0:
        return 0
    return best_idx


def _missed_sku_size_totals_pivot(
    data: dict,
    missed_rows: list[dict],
) -> pd.DataFrame:
    """
    One row: SKU. Columns: size labels. Values: total missed (est.) in period.
    Column order follows `data['variants']`; any extra sids in data append after.
    """
    sku = str(
        data.get("sku")
        or (data.get("attribution") or {}).get("sku")
        or "SKU"
    )
    totals = _missed_period_totals_by_simple_id(missed_rows)
    variants = list(data.get("variants") or [])
    cols: list[str] = []
    vals: list[float] = []
    seen: set[int] = set()
    used_labels: dict[str, int] = {}
    for e in variants:
        try:
            sid = int(e["simp_id"])
        except (TypeError, KeyError, ValueError):
            continue
        stx = str(e.get("size_text") or "—").strip() or "—"
        n = used_labels.get(stx, 0) + 1
        used_labels[stx] = n
        lab = f"{stx} ({sid})" if n > 1 else stx
        cols.append(lab)
        vals.append(round(totals.get(sid, 0.0), 4))
        seen.add(sid)
    for sid, v in sorted(totals.items(), key=lambda x: -abs(x[1])):
        if sid in seen:
            continue
        cols.append(f"sid {sid}")
        vals.append(round(v, 4))
    if not cols:
        return pd.DataFrame()
    # Single row with "SKU" as a column (not the index) — avoids a spare empty row in st.dataframe + Styler
    rdict = {"SKU": sku, **{c: float(v) for c, v in zip(cols, vals)}}
    return pd.DataFrame([rdict])


def _missed_chart_size_options(data: dict) -> list[tuple[str, str]]:
    """(internal_key, label) for missed-series focus; 'all' = product total over sizes."""
    variants = data.get("variants") or []
    sku = str(
        data.get("sku")
        or (data.get("attribution") or {}).get("sku")
        or "Product"
    )
    out: list[tuple[str, str]] = [("all", f"{sku} — all sizes (product total)")]
    for e in variants:
        try:
            sid = int(e["simp_id"])
        except (TypeError, KeyError, ValueError):
            continue
        stx = str(e.get("size_text") or "—").strip() or "—"
        out.append((str(sid), f"{sku} — {stx}"))
    return out


def _apply_missed_size_focus(
    rows: list[dict],
    focus_key: str,
) -> list[dict]:
    """
    focus_key: 'all' or simple_id as str.
    When not 'all', only that size’s missed, online qty, and WEB-STOCK stock for that size are shown.
    """
    if focus_key in ("all", "", None):
        return [dict(r) for r in rows]
    sk = str(focus_key)
    out: list[dict] = []
    for r in rows:
        r2 = dict(r)
        parts = r.get("missed_by_size")
        hit: dict | None = None
        if isinstance(parts, list):
            for p in parts:
                if not isinstance(p, dict):
                    continue
                if str(p.get("simp_id")) == sk or str(p.get("simp_id", "")) == sk:
                    hit = p
                    break
        qmap = r.get("online_qty_by_sid") or {}
        qv = float(qmap.get(sk, qmap.get(focus_key, 0)) or 0.0)
        r2["qty_sold"] = round(qv, 4)
        smap = r.get("stock_mw_by_sid") or {}
        r2["stock_qty_mw"] = round(float(smap.get(sk, smap.get(focus_key, 0)) or 0.0), 4)
        if hit:
            r2["missed_units_est"] = float(hit.get("missed_est", 0) or 0)
            r2["missed_units_raw"] = float(hit.get("missed_raw", 0) or 0)
            r2["missed_by_size"] = [dict(hit)]
        else:
            r2["missed_units_est"] = 0.0
            r2["missed_units_raw"] = 0.0
            r2["missed_by_size"] = []
        out.append(r2)
    return out


def rollup_missed(
    rows: list[dict],
    grain: str,
    *,
    missed_x: float = 1.0,
    rolling_days: int = 28,
    focus_key: str = "all",
) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["d"] = pd.to_datetime(df["d"])
    if grain == "daily":
        hml: list[str] = []
        for _, row in df.iterrows():
            hml.append(
                _format_missed_hover_html(
                    float(row.get("missed_units_est", 0) or 0),
                    float(row.get("missed_units_raw", 0) or 0),
                    row.get("missed_by_size"),
                    row.get("missed_sales_included"),
                    row.get("weekly_margin_pct"),
                    missed_x,
                    rolling_days,
                    focus_key if focus_key != "all" else "all",
                )
            )
        df = df.copy()
        df["hover_missed"] = hml
        return df
    if grain == "weekly":
        df["bucket"] = df["d"].dt.to_period("W-MON").dt.start_time
    else:
        df["bucket"] = df["d"].dt.to_period("M").dt.start_time

    out_rows: list[dict] = []
    for bucket, sub in df.groupby("bucket", sort=True):
        m_est = float(sub["missed_units_est"].sum()) if "missed_units_est" in sub else 0.0
        m_raw = float(sub["missed_units_raw"].sum()) if "missed_units_raw" in sub else 0.0
        qtot = float(sub["qty_sold"].sum()) if "qty_sold" in sub else 0.0
        wmp = None
        if "weekly_margin_pct" in sub.columns and not sub["weekly_margin_pct"].empty:
            wmp = sub["weekly_margin_pct"].mean()
        msi = bool(sub["missed_sales_included"].max()) if "missed_sales_included" in sub.columns else None
        mb = _merge_missed_by_size_for_bucket(
            [x for x in sub["missed_by_size"].tolist()] if "missed_by_size" in sub.columns else []
        )
        smw: float | None = None
        if "stock_qty_mw" in sub.columns and not sub.empty:
            ssub = sub.sort_values("d")
            smw = float(ssub["stock_qty_mw"].iloc[-1])
        bts = pd.to_datetime(bucket, errors="coerce")
        d_str = bts.strftime("%Y-%m-%d") if not pd.isna(bts) else str(bucket)
        hov = _format_missed_hover_html(
            m_est, m_raw, mb, msi, wmp, missed_x, rolling_days, focus_key if focus_key != "all" else "all"
        )
        row_out: dict[str, object] = {
            "d": d_str,
            "missed_units_est": round(m_est, 4),
            "missed_units_raw": round(m_raw, 4),
            "qty_sold": round(qtot, 4),
            "missed_by_size": mb,
            "missed_sales_included": msi,
            "weekly_margin_pct": wmp,
            "hover_missed": hov,
        }
        if smw is not None:
            row_out["stock_qty_mw"] = round(smw, 4)
        out_rows.append(row_out)
    return pd.DataFrame(out_rows)


def _min_x_in_series(rows: list[dict], xf: str):
    """Smallest x value in a series list (same `xf` as overview). None if empty."""
    if not rows:
        return None
    df = pd.DataFrame(rows)
    if xf not in df.columns:
        return None
    if xf == "d":
        t = pd.to_datetime(df[xf], errors="coerce").dropna()
        if t.empty:
            return None
        return t.min()
    v = pd.to_numeric(df[xf], errors="coerce").dropna()
    if v.empty:
        return None
    return v.min()


def _overview_chart_start_x(data: dict, xf: str):
    """Earliest x among sales, stock, and purchase (all within the loaded period)."""
    starts: list = []
    for key in ("sales", "stock"):
        m = _min_x_in_series(data.get(key) or [], xf)
        if m is not None:
            starts.append(m)
    m = _min_x_in_series(data.get("purchase_timeseries") or [], xf)
    if m is not None:
        starts.append(m)
    if not starts:
        return None
    return min(starts)


def _trim_overview_from_x(overview: pd.DataFrame, xf: str, chart_start) -> pd.DataFrame:
    """Drop leading rows before the first day/bucket where any series has data."""
    if overview.empty or chart_start is None:
        return overview
    if xf == "d":
        ox = pd.to_datetime(overview[xf], errors="coerce")
        cs = pd.Timestamp(chart_start)
        return overview.loc[ox >= cs].copy()
    ox = pd.to_numeric(overview[xf], errors="coerce")
    cs = float(chart_start) if not isinstance(chart_start, (int, float)) else chart_start
    return overview.loc[ox >= cs].copy()


def _sort_overview_df(df: pd.DataFrame, xf: str) -> pd.DataFrame:
    """Stable sort by overview x (dates or since–first-sale indices)."""
    if df.empty or xf not in df.columns:
        return df
    if xf == "d":
        _k = pd.to_datetime(df[xf], errors="coerce")
        return df.assign(_xsort=_k).sort_values("_xsort", na_position="last").drop(columns=["_xsort"])
    if xf in ("since_fs", "since_fs_week", "since_fs_month"):
        return df.assign(_xsort=pd.to_numeric(df[xf], errors="coerce")).sort_values(
            "_xsort", na_position="last"
        ).drop(columns=["_xsort"])
    return df.sort_values(xf)


def _bar_y_skip_zero(series: pd.Series) -> list[float | None]:
    """Plotly bars: omit zeros (no bar) for cleaner transparent overlays."""
    out: list[float | None] = []
    for x in series:
        if pd.isna(x):
            out.append(None)
            continue
        v = float(x)
        out.append(None if v == 0.0 else v)
    return out


def merge_overview(sales: list[dict], stock: list[dict], x_field: str) -> pd.DataFrame:
    s = pd.DataFrame(sales) if sales else pd.DataFrame()
    t = pd.DataFrame(stock) if stock else pd.DataFrame()
    if s.empty and t.empty:
        return pd.DataFrame()
    if not s.empty and x_field not in s.columns:
        return pd.DataFrame()
    if not t.empty and x_field not in t.columns:
        return pd.DataFrame()
    if s.empty:
        return t.sort_values(x_field)
    if t.empty:
        out = s.sort_values(x_field)
    else:
        out = pd.merge(s, t, on=x_field, how="outer").sort_values(x_field)
    if "margin_pct" not in out.columns and "margin" in out.columns and "turnover" in out.columns:
        tnr = pd.to_numeric(out["turnover"], errors="coerce").fillna(0)
        m = pd.to_numeric(out["margin"], errors="coerce").fillna(0)
        out["margin_pct"] = (100.0 * m / tnr.replace(0, float("nan"))).fillna(0)
    for col in (
        "qty_sold",
        "qty_sold_adjusted",
        "stock_qty",
        "margin_pct",
        "turnover",
        "margin",
        "stock_value",
    ):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0)
    return out


def _parse_batch_sku_text(text: str) -> list[tuple[str, int | None, str, date | None, date | None]]:
    """
    One entry per line (or per comma part for plain-SKU mode).

    (a) ``SKU`` or ``A, B, C`` — sidebar **date_from** / **date_to**.
    (b) ``SKU`` + tab/spaces + **days** — first day on sale → +days.
    (c) ``SKU YYYY-MM-DD YYYY-MM-DD`` — explicit date range (inclusive).
    (d) Excel paste: ``SKU<TAB>YYYY-MM-DD<TAB>YYYY-MM-DD`` (or more tab-separated columns; first three used).

    Returns ``(sku, days|None, entered_fragment, explicit_from|None, explicit_to|None)``.
    """
    out: list[tuple[str, int | None, str, date | None, date | None]] = []
    for line in (text or "").splitlines():
        t = re.sub(r"\s+#.*$", "", line).strip()
        if not t or t.startswith("#"):
            continue
        if "\t" in t:
            parts = [p.strip() for p in re.split(r"\t+", t) if p.strip()]
            if len(parts) >= 3:
                sp = parts[0]
                d1 = _coerce_date_val(parts[1])
                d2 = _coerce_date_val(parts[2])
                if sp and d1 is not None and d2 is not None:
                    out.append((sp, None, t, d1, d2))
                continue
            if len(parts) == 2:
                sp, rest = parts[0], parts[1]
                if not sp:
                    continue
                try:
                    d = int(rest)
                except ValueError:
                    continue
                if d < 0:
                    continue
                out.append((sp, d, f"{sp}\t{d}", None, None))
            continue
        m_rng = re.match(
            r"^(\S+)\s+(\d{4}-\d{2}-\d{2})\s+(\d{4}-\d{2}-\d{2})\s*$",
            t,
        )
        if m_rng:
            sp = m_rng.group(1)
            d1 = _coerce_date_val(m_rng.group(2))
            d2 = _coerce_date_val(m_rng.group(3))
            if d1 is not None and d2 is not None:
                out.append((sp, None, t, d1, d2))
            continue
        m = re.match(r"^(\S+)\s+(\d+)\s*$", t)
        if m:
            out.append((m.group(1), int(m.group(2)), t, None, None))
            continue
        for part in t.split(","):
            s = part.strip()
            if s and not s.startswith("#"):
                out.append((s, None, s, None, None))
    return out


def _cap_batch_window(
    d_from: date,
    d_to: date,
    today: date,
    r_rolling: int,
) -> tuple[date, date, str, bool]:
    """
    Cap batch end to today + rolling days when needed.
    Returns ``(d_from, d_to, warning, skip_load)``.
    """
    warn = ""
    max_data_end = today + timedelta(days=r_rolling)
    natural_end = d_to
    if d_to > today and natural_end > max_data_end:
        d_to = max_data_end
        warn = f"Desired end date is after today + {r_rolling} d (rolling)."
    if d_from > d_to:
        return (
            d_from,
            d_to,
            warn or f"No days in range after today + {r_rolling} d (rolling).",
            True,
        )
    return d_from, d_to, warn, False


def _plan_batch_sku_jobs(
    parsed: list[tuple[str, int | None, str, date | None, date | None]],
    sidebar_d_from: date,
    sidebar_d_to: date,
    rolling_days: int | None,
) -> list[dict]:
    """
    For each line: explicit date range, ``days`` from first sale, or sidebar dates.
    """
    today = AS_OF
    r_base = max(0, int(rolling_days) if rolling_days is not None else 28)
    jobs: list[dict] = []
    for sku, wdays, entered, ex_from, ex_to in parsed:
        sku = sku.strip()
        if not sku:
            continue
        if ex_from is not None and ex_to is not None:
            d_from = ex_from
            d_to = ex_to
            if d_from > d_to:
                d_from, d_to = d_to, d_from
            try:
                row_a, _e, _s = resolve_product(sku)
                name = str(row_a.get("name") or "—")
                pfd = parse_first_day_on_sale(row_a.get("first_day_on_sale"))
            except LookupError:
                span_nf = _total_days_metric(d_from, d_to, None)
                jobs.append(
                    {
                        "sku": sku,
                        "d_from": d_from,
                        "d_to": d_to,
                        "batch_warning": "SKU not found.",
                        "name": "—",
                        "skip_load": True,
                        "display_first_day": None,
                        "display_window_days": span_nf,
                        "entered_input": entered,
                    }
                )
                continue
            d_from, d_to, warn, skip = _cap_batch_window(d_from, d_to, today, r_base)
            span = _total_days_metric(d_from, d_to, pfd)
            jobs.append(
                {
                    "sku": sku,
                    "d_from": d_from,
                    "d_to": d_to,
                    "batch_warning": warn,
                    "name": name,
                    "skip_load": skip,
                    "display_first_day": pfd,
                    "display_window_days": span,
                    "entered_input": entered,
                }
            )
            continue
        if wdays is None:
            try:
                row_a, _e, _s = resolve_product(sku)
                pfd = parse_first_day_on_sale(row_a.get("first_day_on_sale"))
            except LookupError:
                span_nf = _total_days_metric(
                    sidebar_d_from, sidebar_d_to, None
                )
                jobs.append(
                    {
                        "sku": sku,
                        "d_from": sidebar_d_from,
                        "d_to": sidebar_d_to,
                        "batch_warning": "SKU not found.",
                        "name": "—",
                        "skip_load": True,
                        "display_first_day": None,
                        "display_window_days": span_nf,
                        "entered_input": entered,
                    }
                )
                continue
            # Same **N days** as *At a glance* / `build_series` scorecards: inclusive from
            # max(date_from, first day on sale) through date_to (`_total_days_metric`).
            span = _total_days_metric(sidebar_d_from, sidebar_d_to, pfd)
            jobs.append(
                {
                    "sku": sku,
                    "d_from": sidebar_d_from,
                    "d_to": sidebar_d_to,
                    "batch_warning": "",
                    "name": "",
                    "skip_load": False,
                    "display_first_day": pfd,
                    "display_window_days": span,
                    "entered_input": entered,
                }
            )
            continue
        try:
            row, _eans, _sids = resolve_product(sku)
        except LookupError:
            jobs.append(
                {
                    "sku": sku,
                    "d_from": sidebar_d_from,
                    "d_to": sidebar_d_to,
                    "batch_warning": "SKU not found.",
                    "name": "—",
                    "skip_load": True,
                    "display_first_day": None,
                    "display_window_days": wdays,
                    "entered_input": entered,
                }
            )
            continue
        name = str(row.get("name") or "—")
        first = parse_first_day_on_sale(row.get("first_day_on_sale"))
        if first is None:
            jobs.append(
                {
                    "sku": sku,
                    "d_from": sidebar_d_from,
                    "d_to": sidebar_d_to,
                    "batch_warning": "No first day on sale — use sidebar dates instead.",
                    "name": name,
                    "skip_load": True,
                    "display_first_day": None,
                    "display_window_days": wdays,
                    "entered_input": entered,
                }
            )
            continue
        d_from = first
        d_to = first + timedelta(days=int(wdays))
        if d_from > today:
            jobs.append(
                {
                    "sku": sku,
                    "d_from": sidebar_d_from,
                    "d_to": sidebar_d_to,
                    "batch_warning": "First day on sale is in the future.",
                    "name": name,
                    "skip_load": True,
                    "display_first_day": first,
                    "display_window_days": wdays,
                    "entered_input": entered,
                }
            )
            continue
        d_from, d_to, warn, skip = _cap_batch_window(d_from, d_to, today, r_base)
        if skip:
            jobs.append(
                {
                    "sku": sku,
                    "d_from": sidebar_d_from,
                    "d_to": sidebar_d_to,
                    "batch_warning": warn,
                    "name": name,
                    "skip_load": True,
                    "display_first_day": first,
                    "display_window_days": wdays,
                    "entered_input": entered,
                }
            )
            continue
        jobs.append(
            {
                "sku": sku,
                "d_from": d_from,
                "d_to": d_to,
                "batch_warning": warn,
                "name": name,
                "skip_load": False,
                "display_first_day": first,
                "display_window_days": _total_days_metric(d_from, d_to, first),
                "entered_input": entered,
            }
        )
    return jobs


def _fmt_margin_pct_display(val: object) -> str:
    if val is None or val is pd.NA:
        return "—"
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return "—"
    try:
        return f"{float(val):.1f}%"
    except (TypeError, ValueError):
        return "—"


def _qty_buy_pivot_display_format(df: pd.DataFrame) -> pd.DataFrame:
    """Format pivot for display (Growth % / Margin % like At a glance)."""
    if df.empty:
        return df
    out = df.copy()
    if QTY_BUY_PIVOT_GROWTH in out.columns:
        out[QTY_BUY_PIVOT_GROWTH] = out[QTY_BUY_PIVOT_GROWTH].map(_fmt_growth_pct_display)
    if QTY_BUY_PIVOT_MARGIN_PCT in out.columns:
        out[QTY_BUY_PIVOT_MARGIN_PCT] = out[QTY_BUY_PIVOT_MARGIN_PCT].map(_fmt_margin_pct_display)
    return out


def _append_qty_buy_total_row(
    df: pd.DataFrame,
    s_cols: list[str],
    *,
    include_source: bool,
) -> pd.DataFrame:
    """Append a reconciled Total row to a Multi-SKU Qty Buy table."""
    if df.empty:
        return df
    sum_cols = [
        QTY_BUY_PIVOT_STOCK_QTY,
        QTY_BUY_PIVOT_STOCK_VALUE,
        QTY_BUY_PIVOT_QTY_SOLD,
        QTY_BUY_PIVOT_QTY_IN_BUNDLE,
        QTY_BUY_PIVOT_QTY_SOLD_ADJ,
        QTY_BUY_PIVOT_QTY_MISSED,
        QTY_BUY_PIVOT_TOTAL,
        *s_cols,
    ]
    overrides = {QTY_BUY_PIVOT_NAME: "—"}
    if include_source:
        overrides[QTY_BUY_PIVOT_SOURCE] = "—"
    return append_total_row(
        df,
        label_col=QTY_BUY_PIVOT_SKU,
        sum_cols=sum_cols,
        ratio_specs={
            QTY_BUY_PIVOT_MARGIN_PCT: (_QTY_BUY_MARGIN_NUM, _QTY_BUY_MARGIN_DEN),
        },
        preserve_if_uniform_cols=[QTY_BUY_PIVOT_GROWTH],
        overrides=overrides,
    )


def _qty_buy_pivot_table_style(_df: pd.DataFrame, highlight: list[bool]) -> pd.DataFrame:
    """Highlight Margin % and Qty total buy; soft yellow on warning rows elsewhere."""
    metric_cols = {QTY_BUY_PIVOT_MARGIN_PCT, QTY_BUY_PIVOT_TOTAL}
    out = pd.DataFrame("", index=_df.index, columns=_df.columns, dtype=object)
    use_warn = bool(highlight) and len(highlight) == len(_df)
    for i, idx in enumerate(_df.index):
        row_warn = use_warn and highlight[i]
        is_total = str(_df.at[idx, QTY_BUY_PIVOT_SKU]).strip() == "Total" if QTY_BUY_PIVOT_SKU in _df.columns else False
        for col in _df.columns:
            parts: list[str] = []
            if is_total:
                parts.append("font-weight: 700")
                parts.append("border-top: 2px solid #1abc9c")
                if col in metric_cols:
                    parts.append(f"background-color: {_QTY_BUY_METRIC_BG}")
            elif col in metric_cols:
                parts.append(f"background-color: {_QTY_BUY_METRIC_BG}")
                parts.append("font-weight: 700")
            elif row_warn:
                parts.append(f"background-color: {_QTY_BUY_WARN_BG}")
            out.at[idx, col] = "; ".join(parts) if parts else ""
    return out


def _st_qty_buy_dataframe(
    df: pd.DataFrame,
    highlight: list[bool],
) -> object:
    """Pandas Styler: metric column bands + optional soft yellow warning rows."""
    if df.empty:
        return df
    hi = highlight if highlight and len(highlight) == len(df) else [False] * len(df)

    def _apply_style(data: pd.DataFrame) -> pd.DataFrame:
        return _qty_buy_pivot_table_style(data, hi)

    return df.style.apply(_apply_style, axis=None)


def _render_qty_buy_pivot_with_total_footer(
    df: pd.DataFrame,
    highlight: list[bool],
    *,
    s_cols: list[str],
    include_source: bool,
    include_warning: bool,
    include_size_mapping: bool,
    size_column_mode: str,
    table_key: str,
) -> None:
    """Render a scrollable body with a visually attached fixed Total footer.

    The source dataframe is never changed: it still contains its generated Total
    row. Only the screen rendering is split. A dedicated CSV export is built from
    the *full* dataframe so the Total row is always included in that download.
    """
    if df.empty:
        return

    body, footer = split_trailing_total_row(
        df, label_col=QTY_BUY_PIVOT_SKU, label="Total"
    )
    body_hi = (
        list(highlight[: len(body)])
        if highlight and len(highlight) == len(df)
        else [False] * len(body)
    )
    cfg = _qty_buy_pivot_st_column_config(
        s_cols,
        include_source=include_source,
        include_warning=include_warning,
        include_size_mapping=include_size_mapping,
        size_column_mode=size_column_mode,
    )
    footer_cfg = _qty_buy_pivot_st_column_config(
        s_cols,
        include_source=include_source,
        include_warning=include_warning,
        include_size_mapping=include_size_mapping,
        size_column_mode=size_column_mode,
        show_header_labels=False,
    )

    # One bordered, zero-gap shell makes the independent Streamlit grids read as
    # one table. The body remains independently scrollable; the Total footer stays
    # immediately underneath the viewport. Blank footer labels avoid a second
    # visible header while retaining the exact same column widths and formatting.
    with st.container(border=True, gap=None):
        if not body.empty:
            st.dataframe(
                _st_qty_buy_dataframe(_qty_buy_pivot_display_format(body), body_hi),
                hide_index=True,
                height=min(420, 56 + max(1, len(body)) * 40),
                column_config=cfg,
                **_L_STRETCH_DATAFRAME,
            )
        if not footer.empty:
            st.dataframe(
                _st_qty_buy_dataframe(_qty_buy_pivot_display_format(footer), [False]),
                hide_index=True,
                height=76,
                column_config=footer_cfg,
                **_L_STRETCH_DATAFRAME,
            )

    # The native dataframe export belongs to whichever rendered grid it is opened
    # from. Since the UI is intentionally split, provide one unambiguous full-table
    # export here; this CSV always contains the generated Total row. UTF-8 BOM keeps
    # names such as “Retail — …” friendly in Windows Excel.
    _export_name = (
        f"multi_sku_qty_buy_{re.sub(r'[^a-z0-9_-]+', '_', table_key.lower()).strip('_') or 'table'}"
        f"_{_download_timestamp_amsterdam()}.csv"
    )
    st.download_button(
        "Download CSV · includes Total",
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name=_export_name,
        mime="text/csv",
        key=f"qty_buy_export_{table_key}",
        help="Full numeric export of this table, including the Total row.",
    )


def _build_qty_buy_pivots(
    batch_rows: list[dict],
    *,
    size_column_mode: str = "mapping",
) -> tuple[list[dict], pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], list[str], list[bool], list[bool], list[bool], bool]:
    """
    Qty buy tables: Combined seeds + Online + Offline + Retail (per shop).
    """
    any_warn = any(
        str((b or {}).get("batch_warning") or "").strip() or (b or {}).get("error")
        for b in (batch_rows or [])
    )
    use_mapping_cols = str(size_column_mode or "mapping").strip().lower() != "sizes"
    n_max = 0
    all_sizes: set[str] = set()
    for br in batch_rows:
        if br.get("error"):
            continue
        vms = br.get("variant_metrics") or []
        all_sizes.update(_sizes_for_product_vms(vms))
        n_max = max(n_max, len(_sizes_for_product_vms(vms)))
    s_cols = [f"S{i + 1}" for i in range(n_max)] if use_mapping_cols else sorted(all_sizes, key=_size_order_key)
    tail_mid = ([QTY_BUY_PIVOT_SIZE_MAP] if use_mapping_cols else []) + (
        [QTY_BUY_PIVOT_WARN] if any_warn else []
    )
    _prefix = [
        QTY_BUY_PIVOT_SKU,
        QTY_BUY_PIVOT_NAME,
        QTY_BUY_PIVOT_FIRST,
        QTY_BUY_PIVOT_STOCK_QTY,
        QTY_BUY_PIVOT_STOCK_VALUE,
        QTY_BUY_PIVOT_WIND,
    ]
    _info_cols = [
        QTY_BUY_PIVOT_QTY_SOLD,
        QTY_BUY_PIVOT_QTY_IN_BUNDLE,
        QTY_BUY_PIVOT_QTY_SOLD_ADJ,
        QTY_BUY_PIVOT_QTY_MISSED,
        QTY_BUY_PIVOT_MARGIN_PCT,
    ]
    order_on = [
        *_prefix,
        QTY_BUY_PIVOT_GROWTH,
        *_info_cols,
        QTY_BUY_PIVOT_TOTAL,
        *s_cols,
        *tail_mid,
        QTY_BUY_PIVOT_ENTERED,
        QTY_BUY_PIVOT_CALC_WIN,
    ]
    order_re = [
        *_prefix,
        QTY_BUY_PIVOT_SOURCE,
        QTY_BUY_PIVOT_GROWTH,
        *_info_cols,
        QTY_BUY_PIVOT_TOTAL,
        *s_cols,
        *tail_mid,
        QTY_BUY_PIVOT_ENTERED,
        QTY_BUY_PIVOT_CALC_WIN,
    ]
    online_rows: list[dict] = []
    offline_rows: list[dict] = []
    retail_rows: list[dict] = []
    combined_seeds: list[dict] = []
    hi_on: list[bool] = []
    hi_off: list[bool] = []
    hi_re: list[bool] = []
    _qbf = _qty_buy_formula_from_session()
    for br in batch_rows:
        sku = str((br or {}).get("sku") or "—")
        name = str((br or {}).get("name") or "—")
        ei = str((br or {}).get("batch_entered_input") or "").strip()
        warn = str((br or {}).get("batch_warning") or "").strip()
        _err = str((br or {}).get("error") or "").strip()
        if br.get("error") and _err:
            warn = (warn + " — " if warn else "") + f"Load error: {_err}"
        warn_flag = bool(str((br or {}).get("batch_warning") or "").strip()) or bool(_err)
        fd = _fmt_batch_first_day((br or {}).get("batch_display_first"))
        wd = _batch_row_window_days_display(br)
        cw = _batch_row_calc_window_display(br)
        _ag_row = float((br or {}).get("artificial_growth_pct") or 0.0)
        _stock_summary = dict((br or {}).get("stock_summary") or {})
        _on_stock = dict(_stock_summary.get("online_mainwarehouse") or {})
        _re_stock_total = dict(_stock_summary.get("retail_mapped_shops_total") or {})
        _retail_stock_by_code: dict[str, tuple[float, float]] = {}
        _retail_stock_by_name: dict[str, tuple[float, float]] = {}
        for _rs in list(_stock_summary.get("retail_by_shop") or []):
            _sq = float((_rs or {}).get("stock_qty") or 0.0)
            _sv = float((_rs or {}).get("stock_value") or 0.0)
            _sc = str((_rs or {}).get("shop_code") or "").strip()
            _sn = str((_rs or {}).get("shop_name") or "").strip()
            if _sc:
                _retail_stock_by_code[_sc.upper()] = (_sq, _sv)
            if _sn:
                _retail_stock_by_name[_sn.casefold()] = (_sq, _sv)

        # Store-specific sales/adjusted-sales/margin metrics. Previously every Retail row
        # reused the SKU-level Retail summary, which made Qty Sold / Qty Adj repeat.
        _retail_metrics_by_code: dict[str, dict[str, object]] = {}
        _retail_metrics_by_name: dict[str, dict[str, object]] = {}
        for _shop_row in list((br or {}).get("retail_shops") or []):
            _sc = str((_shop_row or {}).get("shop_code") or "").strip()
            _sn = str((_shop_row or {}).get("shop_name") or "").strip()
            _summary = _retail_shop_pivot_summary(_shop_row)
            if _sc:
                _retail_metrics_by_code[_sc.upper()] = _summary
            if _sn:
                _retail_metrics_by_name[_sn.casefold()] = _summary
        _empty_summary = _empty_sku_pivot_summary()
        if br.get("error"):
            e_row: dict = {
                QTY_BUY_PIVOT_SKU: sku,
                QTY_BUY_PIVOT_NAME: name,
                QTY_BUY_PIVOT_FIRST: fd,
                QTY_BUY_PIVOT_STOCK_QTY: pd.NA,
                QTY_BUY_PIVOT_STOCK_VALUE: pd.NA,
                QTY_BUY_PIVOT_WIND: wd,
                QTY_BUY_PIVOT_GROWTH: round(_ag_row, 4),
                **_empty_summary,
                QTY_BUY_PIVOT_TOTAL: 0,
                QTY_BUY_PIVOT_ENTERED: ei,
                QTY_BUY_PIVOT_CALC_WIN: cw,
            }
            if use_mapping_cols:
                e_row[QTY_BUY_PIVOT_SIZE_MAP] = "—"
            for sc in s_cols:
                e_row[sc] = pd.NA
            if any_warn:
                e_row[QTY_BUY_PIVOT_WARN] = warn
            online_rows.append(e_row)
            hi_on.append(warn_flag)
            e_off = dict(e_row)
            offline_rows.append(e_off)
            hi_off.append(warn_flag)
            combined_seeds.append(
                {
                    "sku": sku,
                    "name": name,
                    "entered": ei,
                    "first": fd,
                    "wind": wd,
                    "calc_win": cw,
                    "warn": warn,
                    "warn_flag": warn_flag,
                    "ag_row": _ag_row,
                    "error": True,
                    "skip_load": False,
                    "vms": [],
                    "sorted_sizes": [],
                    "on_acc": {},
                    "off_acc": {},
                    "re_acc": {},
                    "stock_online_qty": pd.NA,
                    "stock_online_value": pd.NA,
                    "stock_retail_qty": pd.NA,
                    "stock_retail_value": pd.NA,
                }
            )
            continue
        if br.get("skip_load"):
            e_row2 = _pivot_row_qty_channel(
                sku,
                name,
                ei,
                fd,
                wd,
                cw,
                "Online",
                [],
                s_cols,
                {},
                product_summary=_empty_summary,
                artificial_growth_pct=_ag_row,
                include_source=False,
                warning=warn,
                include_warning_col=any_warn,
                use_size_mapping_cols=use_mapping_cols,
                include_size_mapping_col=use_mapping_cols,
            )
            if use_mapping_cols:
                e_row2[QTY_BUY_PIVOT_SIZE_MAP] = "—"
            online_rows.append(e_row2)
            hi_on.append(warn_flag)
            e_off2 = dict(e_row2)
            offline_rows.append(e_off2)
            hi_off.append(warn_flag)
            combined_seeds.append(
                {
                    "sku": sku,
                    "name": name,
                    "entered": ei,
                    "first": fd,
                    "wind": wd,
                    "calc_win": cw,
                    "warn": warn,
                    "warn_flag": warn_flag,
                    "ag_row": _ag_row,
                    "error": False,
                    "skip_load": True,
                    "vms": [],
                    "sorted_sizes": [],
                    "on_acc": {},
                    "off_acc": {},
                    "re_acc": {},
                    "stock_online_qty": pd.NA,
                    "stock_online_value": pd.NA,
                    "stock_retail_qty": pd.NA,
                    "stock_retail_value": pd.NA,
                }
            )
            continue
        vms = br.get("variant_metrics") or []
        _on_summary = _vm_sku_online_summary(vms)
        _off_summary = _vm_sku_offline_summary(vms)
        _re_summary = _vm_sku_retail_summary(vms)
        sorted_sizes = _sizes_for_product_vms(vms)
        on_acc, off_acc, re_acc = _vm_qty_buy_accs(
            vms, growth_pct=_ag_row, formula=_qbf
        )
        shop_map = retail_qty_by_shop_size_map(
            vms,
            br.get("flow_retail_m12_by_shop") or [],
            _qbf,
            growth_pct=_ag_row,
        )
        online_rows.append(
            _pivot_row_qty_channel(
                sku,
                name,
                ei,
                fd,
                wd,
                cw,
                "Online",
                sorted_sizes,
                s_cols,
                on_acc,
                product_summary=_on_summary,
                stock_qty=float(_on_stock.get("stock_qty") or 0.0),
                stock_value=float(_on_stock.get("stock_value") or 0.0),
                artificial_growth_pct=_ag_row,
                include_source=False,
                warning=warn,
                include_warning_col=any_warn,
                use_size_mapping_cols=use_mapping_cols,
                include_size_mapping_col=use_mapping_cols,
            )
        )
        hi_on.append(warn_flag)
        offline_rows.append(
            _pivot_row_qty_channel(
                sku,
                name,
                ei,
                fd,
                wd,
                cw,
                "Offline",
                sorted_sizes,
                s_cols,
                off_acc,
                product_summary=_off_summary,
                artificial_growth_pct=_ag_row,
                include_source=False,
                warning=warn,
                include_warning_col=any_warn,
                use_size_mapping_cols=use_mapping_cols,
                include_size_mapping_col=use_mapping_cols,
            )
        )
        hi_off.append(warn_flag)
        combined_seeds.append(
            {
                "sku": sku,
                "name": name,
                "entered": ei,
                "first": fd,
                "wind": wd,
                "calc_win": cw,
                "warn": warn,
                "warn_flag": warn_flag,
                "ag_row": _ag_row,
                "error": False,
                "skip_load": False,
                "vms": vms,
                "sorted_sizes": sorted_sizes,
                "on_acc": on_acc,
                "off_acc": off_acc,
                "re_acc": re_acc,
                "stock_online_qty": float(_on_stock.get("stock_qty") or 0.0),
                "stock_online_value": float(_on_stock.get("stock_value") or 0.0),
                "stock_retail_qty": float(_re_stock_total.get("stock_qty") or 0.0),
                "stock_retail_value": float(_re_stock_total.get("stock_value") or 0.0),
            }
        )
        for (sc, sn) in sorted(shop_map.keys(), key=lambda k: (k[0] or "~~~", k[1])):
            sacc = shop_map[(sc, sn)]
            if not sacc or int(sum(sacc.values())) == 0:
                continue
            sn_disp = f"Retail — {sn}" + (f" ({sc})" if sc else "")
            _shop_stock = (
                _retail_stock_by_code.get(str(sc).strip().upper())
                or _retail_stock_by_name.get(str(sn).strip().casefold())
                or (0.0, 0.0)
            )
            _shop_summary = (
                _retail_metrics_by_code.get(str(sc).strip().upper())
                or _retail_metrics_by_name.get(str(sn).strip().casefold())
                or _retail_shop_pivot_summary(None)
            )
            retail_rows.append(
                _pivot_row_qty_channel(
                    sku,
                    name,
                    ei,
                    fd,
                    wd,
                    cw,
                    sn_disp,
                    sorted_sizes,
                    s_cols,
                    sacc,
                    product_summary=_shop_summary,
                    stock_qty=float(_shop_stock[0]),
                    stock_value=float(_shop_stock[1]),
                    artificial_growth_pct=_ag_row,
                    include_source=True,
                    warning=warn,
                    include_warning_col=any_warn,
                    use_size_mapping_cols=use_mapping_cols,
                    include_size_mapping_col=use_mapping_cols,
                )
            )
            hi_re.append(warn_flag)
    df_on = pd.DataFrame(online_rows)
    df_off = pd.DataFrame(offline_rows) if offline_rows else pd.DataFrame(columns=order_on)
    df_re = pd.DataFrame(retail_rows) if retail_rows else pd.DataFrame(columns=order_re)
    if not df_on.empty:
        df_on = _append_qty_buy_total_row(df_on, s_cols, include_source=False)
        hi_on.append(False)
    if not df_off.empty:
        df_off = _append_qty_buy_total_row(df_off, s_cols, include_source=False)
        hi_off.append(False)
    if not df_re.empty:
        df_re = _append_qty_buy_total_row(df_re, s_cols, include_source=True)
        hi_re.append(False)
    if not df_on.empty:
        for sc in s_cols:
            if sc in df_on.columns:
                df_on[sc] = df_on[sc].astype("Int64")
        df_on = df_on[order_on]
    if not df_off.empty:
        for sc in s_cols:
            if sc in df_off.columns:
                df_off[sc] = df_off[sc].astype("Int64")
        df_off = df_off[order_on]
    if retail_rows:
        for sc in s_cols:
            if sc in df_re.columns:
                df_re[sc] = df_re[sc].astype("Int64")
        df_re = df_re[order_re]
    return combined_seeds, df_on, df_off, df_re, order_on, s_cols, hi_on, hi_off, hi_re, any_warn


def _build_combined_qty_buy_pivot(
    combined_seeds: list[dict],
    channels: list[str],
    s_cols: list[str],
    *,
    any_warn: bool,
    use_mapping_cols: bool,
) -> tuple[pd.DataFrame, list[bool]]:
    rows: list[dict] = []
    hi: list[bool] = []
    ch_label = " + ".join(channels) if channels else "—"
    _empty_summary = _empty_sku_pivot_summary()
    for seed in combined_seeds or []:
        sku = str(seed.get("sku") or "—")
        name = str(seed.get("name") or "—")
        ei = str(seed.get("entered") or "").strip()
        fd = str(seed.get("first") or "—")
        wd = str(seed.get("wind") or "—")
        cw = str(seed.get("calc_win") or "—")
        warn = str(seed.get("warn") or "").strip()
        warn_flag = bool(seed.get("warn_flag"))
        _ag_row = float(seed.get("ag_row") or 0.0)
        sorted_sizes = list(seed.get("sorted_sizes") or [])
        vms = list(seed.get("vms") or [])
        if seed.get("error") or seed.get("skip_load"):
            acc = {}
            summary = _empty_summary
        else:
            acc = _merge_qty_buy_accs(
                channels,
                dict(seed.get("on_acc") or {}),
                dict(seed.get("off_acc") or {}),
                dict(seed.get("re_acc") or {}),
            )
            summary = _vm_pivot_summary_for_channels(vms, channels)
        _stock_qty = 0.0
        _stock_value = 0.0
        _has_stock_channel = False
        if not (seed.get("error") or seed.get("skip_load")):
            if _COMBINED_CHANNEL_ONLINE in channels:
                _stock_qty += float(seed.get("stock_online_qty") or 0.0)
                _stock_value += float(seed.get("stock_online_value") or 0.0)
                _has_stock_channel = True
            if _COMBINED_CHANNEL_RETAIL in channels:
                _stock_qty += float(seed.get("stock_retail_qty") or 0.0)
                _stock_value += float(seed.get("stock_retail_value") or 0.0)
                _has_stock_channel = True
        rows.append(
            _pivot_row_qty_channel(
                sku,
                name,
                ei,
                fd,
                wd,
                cw,
                ch_label,
                sorted_sizes,
                s_cols,
                acc,
                product_summary=summary,
                stock_qty=_stock_qty if _has_stock_channel else pd.NA,
                stock_value=_stock_value if _has_stock_channel else pd.NA,
                artificial_growth_pct=_ag_row,
                include_source=False,
                warning=warn,
                include_warning_col=any_warn,
                use_size_mapping_cols=use_mapping_cols,
                include_size_mapping_col=use_mapping_cols,
            )
        )
        hi.append(warn_flag)
    if not rows:
        return pd.DataFrame(), []
    order = [
        QTY_BUY_PIVOT_SKU,
        QTY_BUY_PIVOT_NAME,
        QTY_BUY_PIVOT_FIRST,
        QTY_BUY_PIVOT_STOCK_QTY,
        QTY_BUY_PIVOT_STOCK_VALUE,
        QTY_BUY_PIVOT_WIND,
        QTY_BUY_PIVOT_GROWTH,
        QTY_BUY_PIVOT_QTY_SOLD,
        QTY_BUY_PIVOT_QTY_IN_BUNDLE,
        QTY_BUY_PIVOT_QTY_SOLD_ADJ,
        QTY_BUY_PIVOT_QTY_MISSED,
        QTY_BUY_PIVOT_MARGIN_PCT,
        QTY_BUY_PIVOT_TOTAL,
        *s_cols,
        *([QTY_BUY_PIVOT_SIZE_MAP] if use_mapping_cols else []),
        *([QTY_BUY_PIVOT_WARN] if any_warn else []),
        QTY_BUY_PIVOT_ENTERED,
        QTY_BUY_PIVOT_CALC_WIN,
    ]
    df = pd.DataFrame(rows)
    df = _append_qty_buy_total_row(df, s_cols, include_source=False)
    hi.append(False)
    for sc in s_cols:
        if sc in df.columns:
            df[sc] = df[sc].astype("Int64")
    return df[order], hi


def _qty_buy_pivot_st_column_config(
    s_cols: list[str],
    *,
    include_source: bool,
    include_warning: bool = True,
    include_size_mapping: bool = True,
    size_column_mode: str = "mapping",
    show_header_labels: bool = True,
) -> dict | None:
    # The fixed Total footer uses the same column types/widths as the body but
    # suppresses repeated labels so both grids read visually as one table.
    _label = (lambda name: name) if show_header_labels else (lambda _name: " ")
    out: dict = {
        QTY_BUY_PIVOT_SKU: st.column_config.TextColumn(_label(QTY_BUY_PIVOT_SKU), width="small"),
        QTY_BUY_PIVOT_NAME: st.column_config.TextColumn(_label(QTY_BUY_PIVOT_NAME), width="medium"),
    }
    out[QTY_BUY_PIVOT_FIRST] = st.column_config.TextColumn(
        _label(QTY_BUY_PIVOT_FIRST),
        width="small",
        help="PIM first day on sale (or **—** if unknown for this run).",
    )
    out[QTY_BUY_PIVOT_STOCK_QTY] = st.column_config.NumberColumn(
        _label(QTY_BUY_PIVOT_STOCK_QTY),
        format="%.0f",
        width="small",
        help="Latest stock snapshot in this row's calculation range. Online = WEB-STOCK only; Offline = blank; Retail = this store's mapped RTL-/RETAIL- warehouse(s).",
    )
    out[QTY_BUY_PIVOT_STOCK_VALUE] = st.column_config.NumberColumn(
        _label(QTY_BUY_PIVOT_STOCK_VALUE),
        format="€ %.2f",
        width="small",
        help="Latest stock value for the same warehouse scope as Stock Qty (available × average purchase price).",
    )
    out[QTY_BUY_PIVOT_WIND] = st.column_config.TextColumn(
        _label(QTY_BUY_PIVOT_WIND),
        width="small",
        help="Inclusive day count for the **Calculation window** (see that column). "
        "Uses **date_from** as lower bound when sales predate PIM first day on sale.",
    )
    if include_source:
        out[QTY_BUY_PIVOT_SOURCE] = st.column_config.TextColumn(
            _label(QTY_BUY_PIVOT_SOURCE), width="medium", help="Retail: shop line (**Retail — …**)."
        )
    out[QTY_BUY_PIVOT_GROWTH] = st.column_config.TextColumn(
        _label(QTY_BUY_PIVOT_GROWTH),
        width="small",
        help="Sidebar **Artificial growth %** for this batch row (e.g. **+0.00%**); applied to **qty buy** size cells.",
    )
    out[QTY_BUY_PIVOT_QTY_SOLD] = st.column_config.NumberColumn(
        _label(QTY_BUY_PIVOT_QTY_SOLD),
        format="%d",
        width="small",
        help="**Online:** sum of online qty sold. **Retail row:** sum of retail qty sold (SKU total).",
    )
    out[QTY_BUY_PIVOT_QTY_IN_BUNDLE] = st.column_config.NumberColumn(
        _label(QTY_BUY_PIVOT_QTY_IN_BUNDLE),
        format="%d",
        width="small",
        help="Units sold as part of a **bundle** (`bundle_product_id` set). Subset of **Qty sold**.",
    )
    out[QTY_BUY_PIVOT_QTY_SOLD_ADJ] = st.column_config.NumberColumn(
        _label(QTY_BUY_PIVOT_QTY_SOLD_ADJ),
        format="%d",
        width="small",
        help="**Online:** sum of online qty sold (adj.). **Retail row:** sum of retail qty sold (adj.).",
    )
    out[QTY_BUY_PIVOT_QTY_MISSED] = st.column_config.NumberColumn(
        _label(QTY_BUY_PIVOT_QTY_MISSED),
        format="%d",
        width="small",
        help="**Online:** sum of missed qty (est.). **Retail:** always 0.",
    )
    out[QTY_BUY_PIVOT_MARGIN_PCT] = st.column_config.TextColumn(
        _label(QTY_BUY_PIVOT_MARGIN_PCT),
        width="small",
        help="Product margin % = 100 × sum(margin) / sum(turnover) across sizes (e.g. **44.0%**).",
    )
    out[QTY_BUY_PIVOT_TOTAL] = st.column_config.NumberColumn(
        _label(QTY_BUY_PIVOT_TOTAL),
        format="%d",
        width="small",
        help=(
            "**Online:** **Qty sold (adj.)** + **Qty missed** + **retail M3+ (adj.)** share (sum of size columns). "
            "**Retail:** sum of this shop’s size columns (M1–2 retail share)."
            if not include_source
            else "**Qty total buy** = sum of this shop’s size columns (retail M1–2 share)."
        ),
    )
    _size_cell_help = (
        "**Online:** **qty_buy_online** + M3+ retail buy share. **Retail:** that shop’s **qty_buy_retail** (M1–2 part)."
    )
    for sc in s_cols:
        out[sc] = st.column_config.NumberColumn(
            _label(sc),
            format="%d",
            help=(
                f"{_size_cell_help} "
                + (
                    "i-th size in order (see **Size mapping**)."
                    if str(size_column_mode or "mapping").strip().lower() != "sizes"
                    else "This exact size label."
                )
            ),
        )
    if include_size_mapping:
        out[QTY_BUY_PIVOT_SIZE_MAP] = st.column_config.TextColumn(
            _label(QTY_BUY_PIVOT_SIZE_MAP),
            width="large",
            help="S1, S2, … → `size_text` (see **S#** columns before this).",
        )
    if include_warning:
        out[QTY_BUY_PIVOT_WARN] = st.column_config.TextColumn(
            _label(QTY_BUY_PIVOT_WARN),
            width="large",
            help="Batch note (e.g. unknown SKU, missing first day on sale, or end date up to the catalogue date + rolling days).",
        )
    out[QTY_BUY_PIVOT_ENTERED] = st.column_config.TextColumn(
        _label(QTY_BUY_PIVOT_ENTERED),
        width="medium",
        help="Fragment from the batch text box for this job (SKU-only or SKU + days).",
    )
    out[QTY_BUY_PIVOT_CALC_WIN] = st.column_config.TextColumn(
        _label(QTY_BUY_PIVOT_CALC_WIN),
        width="medium",
        help="Inclusive analysis window shown in the table: normally **max(date_from, first day on sale)** "
        "through **date_to**; if sales occurred before PIM first day on sale, **date_from** is kept as the lower bound.",
    )
    return out


def _debug_variant_metrics_online_by_sku(batch_rows: list[dict]) -> pd.DataFrame:
    acc: list[dict] = []
    for br in batch_rows:
        psku = str((br or {}).get("sku") or "")
        pnm = str((br or {}).get("name") or "")
        w = str((br or {}).get("batch_warning") or "").strip()
        if br.get("error"):
            acc.append(
                {
                    "source": "Online",
                    "product_sku": psku,
                    "product_name": pnm,
                    "batch_warning": w,
                    "_load_error": br.get("error"),
                }
            )
            continue
        vms = list(br.get("variant_metrics") or [])
        if not vms:
            acc.append(
                {
                    "source": "Online",
                    "product_sku": psku,
                    "product_name": pnm,
                    "batch_warning": w,
                }
            )
            continue
        for vm in vms:
            acc.append(
                {
                    **dict(vm),
                    "source": "Online",
                    "product_sku": psku,
                    "product_name": pnm,
                    "batch_warning": w,
                }
            )
    return pd.DataFrame(acc) if acc else pd.DataFrame()


def _debug_retail_shop_metrics_by_sku(batch_rows: list[dict]) -> pd.DataFrame:
    """Formula-aware Retail debug rows that reconcile with the visible per-shop table."""
    rows: list[dict] = []
    cfg = _qty_buy_formula_from_session()
    for br in batch_rows:
        w = str((br or {}).get("batch_warning") or "").strip()
        if br.get("error"):
            continue
        psku = str((br or {}).get("sku") or "")
        pnm = str((br or {}).get("name") or "")
        vms = list((br or {}).get("variant_metrics") or [])
        fl = list((br or {}).get("flow_retail_m12_by_shop") or [])
        growth_pct = float((br or {}).get("artificial_growth_pct") or 0.0)
        shop_map = retail_qty_by_shop_size_map(
            vms, fl, cfg, growth_pct=growth_pct
        )

        # Aggregate diagnostics by the same dimensions as the visible Retail table:
        # SKU + shop + size. This avoids duplicate debug quantities if a size label
        # happens to be represented by more than one simple_id.
        by_k: dict[tuple[str, str, str], dict] = {}
        meta: dict[tuple[str, str, str], dict[str, set]] = {}
        for r in fl:
            sc = str((r or {}).get("shop_code") or "")
            sn = str((r or {}).get("shop_name") or "—")
            stx = str((r or {}).get("size_text") or "—").strip() or "—"
            k = (sc, sn, stx)
            bucket = by_k.setdefault(
                k,
                {
                    "source": f"Retail — {sn}" + (f" ({sc})" if sc else ""),
                    "product_sku": psku,
                    "product_name": pnm,
                    "batch_warning": w,
                    "shop_code": sc,
                    "shop_name": sn,
                    "simp_id": None,
                    "size_text": stx,
                    "ean": None,
                    "flow_retail_m12_adj": 0.0,
                    "qty_buy_retail": 0,
                },
            )
            bucket["flow_retail_m12_adj"] += float(
                (r or {}).get("flow_retail_m12_adj") or 0.0
            )
            mm = meta.setdefault(k, {"simp_ids": set(), "eans": set()})
            try:
                mm["simp_ids"].add(int(r["simp_id"]))
            except (TypeError, KeyError, ValueError):
                pass
            if r.get("ean"):
                mm["eans"].add(str(r.get("ean")))

        for (sc, sn), size_acc in shop_map.items():
            for stx, qty in size_acc.items():
                k = (str(sc or ""), str(sn or "—"), str(stx or "—"))
                if k not in by_k:
                    by_k[k] = {
                        "source": f"Retail — {k[1]}" + (f" ({k[0]})" if k[0] else ""),
                        "product_sku": psku,
                        "product_name": pnm,
                        "batch_warning": w,
                        "shop_code": k[0],
                        "shop_name": k[1],
                        "simp_id": None,
                        "size_text": k[2],
                        "ean": None,
                        "flow_retail_m12_adj": 0.0,
                        "qty_buy_retail": 0,
                    }
                by_k[k]["qty_buy_retail"] = int(qty)

        for k, bucket in by_k.items():
            mm = meta.get(k) or {"simp_ids": set(), "eans": set()}
            if len(mm["simp_ids"]) == 1:
                bucket["simp_id"] = next(iter(mm["simp_ids"]))
            if len(mm["eans"]) == 1:
                bucket["ean"] = next(iter(mm["eans"]))
            rows.append(bucket)

    _ord = [
        "source",
        "product_sku",
        "product_name",
        "batch_warning",
        "shop_code",
        "shop_name",
        "simp_id",
        "size_text",
        "ean",
        "flow_retail_m12_adj",
        "qty_buy_retail",
    ]
    if not rows:
        return pd.DataFrame(columns=_ord)
    return pd.DataFrame(rows)[_ord]


def _format_debug_vm_like_product_table(d: pd.DataFrame) -> pd.DataFrame:
    if d.empty:
        return d
    out = d.copy()
    for _c in out.columns:
        c = str(_c)
        if c in VM_METRIC_COL_ROUND2:
            out[_c] = pd.to_numeric(out[_c], errors="coerce").round(2)
        elif c in VM_METRIC_COL_INT:
            out[_c] = (
                pd.to_numeric(out[_c], errors="coerce")
                .fillna(0)
                .round()
                .astype(int)
            )
    return out


def _execute_batch_sku_loads(
    grain: Grain,
    d_from: date,
    d_to: date,
    missed_x: float,
    rolling_days: int,
    margin_missed_threshold_pct: float,
    shop_group: str,
    artificial_growth_pct: float,
    num_flows: int,
    batch_text: str,
) -> None:
    """Load all SKUs from the batch text area (same engine as **Load product**)."""
    parsed = _parse_batch_sku_text(batch_text)
    jobs = _plan_batch_sku_jobs(parsed, d_from, d_to, rolling_days)
    if not jobs:
        st.warning("Add at least one product (SKU) code in the list on the Multi-SKU tab.")
        return
    pbar = st.progress(0)
    pcap = st.empty()
    n = len(jobs)
    n_workers = max(1, min(_BATCH_MAX_WORKERS, n))
    rows: list[dict] = [None] * n  # type: ignore[assignment]
    pcap.caption(f"0/{n} SKUs — starting (workers={n_workers})…")
    _t0 = time.perf_counter()
    _dash_log(f"batch start n_skus={n} workers={n_workers}")
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        pending: dict[object, int] = {
            ex.submit(
                _load_one_sku_for_batch,
                str(jobs[i]["sku"]),
                grain,
                jobs[i]["d_from"],
                jobs[i]["d_to"],
                float(missed_x),
                int(rolling_days or 28),
                shop_group,
                margin_missed_threshold_pct,
                artificial_growth_pct=float(artificial_growth_pct or 0.0),
                num_flows=clamp_num_flows(num_flows),
                batch_warning=str(jobs[i].get("batch_warning") or ""),
                skip_load=bool(jobs[i].get("skip_load")),
                pref_name=str(jobs[i].get("name") or ""),
                batch_display_first=jobs[i].get("display_first_day"),
                batch_display_window=jobs[i].get("display_window_days"),
                batch_entered_input=str(jobs[i].get("entered_input") or ""),
                batch_calc_d_from=jobs[i].get("d_from"),
                batch_calc_d_to=jobs[i].get("d_to"),
            ): i
            for i in range(n)
        }
        done = 0
        for fut in as_completed(pending):
            i = int(pending[fut])
            r = fut.result()
            rows[i] = r
            done += 1
            pbar.progress(0.0 if n == 0 else done / n)
            pcap.caption(f"{done}/{n}  —  {str((rows[i] or {}).get('sku', ''))!r}")
            _row = rows[i] or {}
            if os.environ.get("FUTURE_BUYING_LOG_EACH_SKU"):
                _dash_log(
                    f"batch sku done sku={_row.get('sku')!r} error={_row.get('error')!r}"
                )
            elif _row.get("error"):
                _dash_log(f"batch sku done sku={_row.get('sku')!r} error={_row.get('error')!r}")
    st.session_state["batch_variant_rows"] = list(rows)
    _elapsed_s = time.perf_counter() - _t0
    st.session_state["batch_last_elapsed_sec"] = float(_elapsed_s)
    st.session_state["batch_last_n_skus"] = n
    _dash_log(f"batch done n_skus={n} elapsed_s={_elapsed_s:.2f}")
    pcap.caption(f"**Done** {n}/{n} SKUs. — **{_elapsed_s:.1f} s**")


@st.cache_data(show_spinner=False)
def _load_product_pairs_df(_cache_mtime: float) -> pd.DataFrame | None:
    return load_products_cache()


def _pair_cell_display(val: object) -> object:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return pd.NA
    if isinstance(val, tuple):
        return ", ".join(str(x) for x in val)
    if hasattr(val, "strftime"):
        try:
            return val.strftime("%Y-%m-%d")
        except (TypeError, ValueError):
            pass
    return val


def _download_timestamp_amsterdam() -> str:
    """Timestamp suffix for downloadable files, using the dashboard's local timezone."""
    return datetime.now(ZoneInfo("Europe/Amsterdam")).strftime("%Y%m%d_%H%M%S")


_PAIR_MAIN_SKU_BG = "#e8f4fd"


def _pairs_autoscale_col_width(col: str, series: pd.Series) -> str | None:
    """Pick Streamlit column width from the displayed values (None = fit contents)."""
    if col == "image_url":
        return "small"
    texts = series.dropna().astype(str).str.strip()
    texts = texts[~texts.isin(("", "—", "none", "nan"))]
    if texts.empty:
        return "small"
    max_len = int(texts.str.len().max())
    if max_len <= 10:
        return "small"
    if max_len <= 28:
        return "medium"
    return None


def _filter_pairs_table(df: pd.DataFrame, query: str, columns: list[str]) -> pd.DataFrame:
    q = str(query or "").strip().casefold()
    if not q or df.empty:
        return df
    text_cols = [c for c in columns if c in df.columns and c != "image_url"]
    if not text_cols:
        return df
    mask = pd.Series(False, index=df.index)
    for c in text_cols:
        mask = mask | df[c].map(_pair_cell_display).astype(str).str.casefold().str.contains(q, regex=False, na=False)
    return df.loc[mask]


def _pairs_table_for_display(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=columns)
    rows: list[dict[str, object]] = []
    for _, row in df[columns].iterrows():
        rec: dict[str, object] = {}
        for c in columns:
            if c == "image_url":
                raw = row.get(c)
                url = (
                    str(raw).strip()
                    if raw is not None and not (isinstance(raw, float) and pd.isna(raw))
                    else ""
                )
                rec[c] = url if url and url.lower() not in ("none", "nan") else None
                continue
            disp = _pair_cell_display(row.get(c))
            rec[c] = "—" if disp is pd.NA else disp
        rows.append(rec)
    return pd.DataFrame(rows, columns=columns)


def _pairs_dataframe_column_config(columns: list[str], df: pd.DataFrame) -> dict[str, object]:
    cfg: dict[str, object] = {}
    for c in columns:
        label = _PAIR_COL_LABELS.get(c, c.replace("_", " ").title())
        width = _pairs_autoscale_col_width(c, df[c] if c in df.columns else pd.Series(dtype=object))
        if c == "image_url":
            cfg[c] = st.column_config.ImageColumn(
                label,
                width=width,
                help="Click to open the full image.",
            )
        else:
            cfg[c] = st.column_config.TextColumn(label, width=width)
    return cfg


def _st_pairs_dataframe(df: pd.DataFrame, sku_highlight: str) -> object:
    """Pandas Styler highlighting the looked-up SKU row."""
    if df.empty:
        return df
    sku_u = str(sku_highlight or "").strip().upper()
    if not sku_u or "sku" not in df.columns:
        return df

    def _row_bg(row) -> list[str]:  # noqa: ANN001
        is_main = str(row.get("sku") or "").strip().upper() == sku_u
        bg = f"background-color: {_PAIR_MAIN_SKU_BG}" if is_main else ""
        return [bg] * len(row)

    return df.style.apply(_row_bg, axis=1)


def _render_pairs_dataframe_table(
    df: pd.DataFrame,
    columns: list[str],
    *,
    sku_highlight: str,
) -> None:
    """Interactive Streamlit table; column widths scale to the result set."""
    if df.empty:
        st.caption("No pairs to show.")
        return
    display = _pairs_table_for_display(df, columns)
    st.dataframe(
        _st_pairs_dataframe(display, sku_highlight),
        hide_index=True,
        column_order=columns,
        column_config=_pairs_dataframe_column_config(columns, display),
        **_L_STRETCH_DATAFRAME,
    )
    st.caption(
        "Column widths auto-scale to this result. Sort via column headers; drag borders to resize. "
        "Light blue row = looked-up SKU. Click an image to open it."
    )


def _pairs_cache_row_to_attr(row: pd.Series) -> dict[str, object]:
    skip = _PAIR_ALWAYS_HIDDEN | {"image_url"}
    out: dict[str, object] = {}
    for k, v in row.items():
        if k in skip:
            continue
        if isinstance(v, tuple):
            out[k] = ", ".join(str(x) for x in v)
        elif hasattr(v, "item"):
            try:
                out[k] = v.item()
            except (ValueError, AttributeError):
                out[k] = v
        else:
            out[k] = v
    if "conf_id" not in out and "product_id" in row.index:
        out["conf_id"] = row.get("product_id")
    return out


def _render_pairs_main_product_card(
    sku: str,
    pairs_df: pd.DataFrame,
    loaded_data: dict | None,
) -> None:
    sku_upper = str(sku or "").strip().upper()
    pc: dict | None = None
    attr: dict[str, object] = {}

    loaded = loaded_data if isinstance(loaded_data, dict) else None
    if loaded and str(loaded.get("sku") or "").strip().upper() == sku_upper:
        pc = loaded.get("product_card")
        attr = dict(loaded.get("attribution") or {})
    else:
        pc, attr_db = product_shop_card_for_sku(sku)
        if attr_db:
            attr = dict(attr_db)

    if not attr and not pairs_df.empty:
        hit = pairs_df[pairs_df["sku"].astype(str).str.upper() == sku_upper]
        src = hit.iloc[0] if not hit.empty else pairs_df.iloc[0]
        attr = _pairs_cache_row_to_attr(src)
        if not pc:
            pc = {"image_id": src.get("image_id")}

    if not attr:
        return

    st.markdown("#### Main product")
    _render_product_section_streamlit(pc if isinstance(pc, dict) else None, attr)
    st.divider()


def _render_product_pairs_tab(loaded_sku: str, loaded_data: dict | None = None) -> None:
    st.subheader(
        "Product Pairs",
        help="Colorway / variant siblings from normalized product names (**pair_group**). "
        "Colour variants share a normalised name."
    )
    mtime = 1
    products_df = _load_product_pairs_df(mtime or 0.0)
    if products_df is None or products_df.empty:
        st.warning("Cache file exists but could not be loaded.")
        return

    _loaded = str(loaded_sku or st.session_state.get("sku") or "").strip()
    if _loaded and st.session_state.get("_pairs_synced_from") != _loaded:
        st.session_state["product_pairs_sku"] = _loaded
        st.session_state["_pairs_synced_from"] = _loaded

    sku = str(
        st.text_input(
            "SKU for pairs lookup",
            key="product_pairs_sku",
            help="Prefilled from **Load product**, or enter any SKU.",
        )
        or ""
    ).strip()
    if not sku:
        st.info("Enter a SKU above (or load a product in the sidebar) to see its pairs.")
        return

    pairs_df, err = pairs_for_sku(products_df, sku)
    if err:
        st.warning(err)
        return

    _render_pairs_main_product_card(sku, pairs_df, loaded_data)

    pair_group = str(pairs_df.iloc[0].get("pair_group") or "").strip()
    total_pairs = len(pairs_df)
    st.markdown(f"**Pairs for** `{sku}` · **{total_pairs}** row(s)")
    if pair_group:
        st.caption(f"**Pair group:** {pair_group}")

    all_cols = [c for c in products_df.columns if c not in _PAIR_ALWAYS_HIDDEN]
    optional_cols = [c for c in all_cols if c not in _PAIR_DEFAULT_COLS]
    extra = st.multiselect(
        "Extra attribute columns",
        options=optional_cols,
        default=[],
        key="product_pairs_extra_cols",
        help="Optional PIM attributes (brand, color, gender, …).",
    )
    show_cols = [c for c in _PAIR_DEFAULT_COLS if c in pairs_df.columns] + [
        c for c in extra if c in pairs_df.columns
    ]
    filter_q = st.text_input(
        "Filter rows",
        key="product_pairs_filter",
        placeholder="Search SKU, name, or any visible column…",
        help="Case-insensitive text search across all visible columns (except Image).",
    )
    pairs_filtered = _filter_pairs_table(pairs_df, filter_q, show_cols)
    if filter_q.strip() and pairs_filtered.empty:
        st.info("No rows match the filter.")
    elif filter_q.strip():
        st.caption(f"Showing **{len(pairs_filtered)}** of **{total_pairs}** row(s) after filter.")
    _render_pairs_dataframe_table(
        pairs_filtered,
        show_cols,
        sku_highlight=sku,
    )


def _render_multi_sku_batch_tab(
    grain: Grain,
    d_from: date,
    d_to: date,
    missed_x: float,
    rolling_days: int,
    margin_missed_threshold_pct: float,
    shop_group: str,
    artificial_growth_pct: float,
    num_flows: int,
) -> None:
    """Render the Multi-SKU buying workspace without changing engine calculations."""
    st.markdown(
        """
<style>
/* Multi-SKU workspace: presentation only. No calculation logic lives here. */
div.st-key-batch_sku_run button {
    font-size: 1.08rem !important;
    font-weight: 700 !important;
    padding: 0.72rem 1.25rem !important;
    min-height: 3.05rem !important;
}
.fb-multi-hero {
    padding: 1rem 1.1rem;
    margin: 0 0 0.85rem 0;
    border: 1px solid #e5e7eb;
    border-radius: 0.75rem;
    background: linear-gradient(135deg, #f8fafc 0%, #ffffff 70%);
}
.fb-multi-hero h3 {
    margin: 0 0 0.25rem 0;
    font-size: 1.25rem;
}
.fb-multi-hero p {
    margin: 0;
    color: #667085;
    line-height: 1.45;
}
.fb-step-kicker {
    font-size: 0.77rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #667085;
    margin-bottom: 0.15rem;
}
.fb-guide-neutral,
.fb-guide-warning {
    padding: 0.72rem 0.85rem;
    border-radius: 0.55rem;
    font-size: 0.93rem;
    line-height: 1.45;
    margin-bottom: 0.55rem;
}
.fb-guide-neutral {
    background: #f8fafc;
    border-left: 4px solid #cbd5e1;
}
.fb-guide-warning {
    background: #fffbeb;
    border-left: 4px solid #f0c36d;
}
</style>
<div class="fb-multi-hero">
  <div class="fb-step-kicker">Multi-SKU workspace</div>
  <h3>Build quantity-buy recommendations across multiple products</h3>
  <p>Paste your SKU list, run the batch once, then review Combined, Online, Offline and Retail results in separate tabs.</p>
</div>
""",
        unsafe_allow_html=True,
    )

    # ── 1. Input ──────────────────────────────────────────────────────────────
    st.markdown('<div class="fb-step-kicker">1 · Input</div>', unsafe_allow_html=True)
    st.subheader(
        "Products to analyse",
        help="Calls the same **build_series** as **Load product** (no separate engine). The pivot "
        "uses each row’s **qty_buy_total** from **variant_metrics** (identical to **Sizes / EANs** for the same "
        "SKU, dates, and Parameters). Flow weights in the UI do not change **qty buy** in the payload.",
    )

    _input_col, _help_col = st.columns([2.15, 1], gap="large")
    with _input_col:
        ta = st.text_area(
            "Product codes",
            height=208,
            key="batch_sku_text", value="ARC01\nARC02\nARC03\nARC04",
            help=(
                "**(a)** One SKU per line, or **SKU, SKU, SKU** — uses the **sidebar date range**. "
                "**(b)** `SKU` + tab + **days** e.g. `ARC01\\t62`. "
                "**(c)** `SKU YYYY-MM-DD YYYY-MM-DD` (spaces or tabs) — explicit range. "
                "**Excel:** copy three columns (SKU, From, To); tabs between cells are recognized."
            ),
            placeholder=(
                "Paste from Excel (SKU, From, To):\n"
                "ARC01\t2026-01-15\t2026-04-15\n"
                "ARC02\t2026-01-15\t2026-04-15\n\n"
                "Also accepted:\n"
                "ARC03 60\n"
                "ARC01 2026-04-01 2026-06-01\n"
                "ARC01, ARC02, ARC03"
            ),
        )
        _parsed_preview = _parse_batch_sku_text(ta)
        if str(ta or "").strip():
            st.caption(f"Recognized **{len(_parsed_preview)}** input row(s).")
        else:
            st.caption("Paste one or many SKUs. Excel rows with SKU / From / To can be pasted directly.")

    with _help_col:
        with st.container(border=True):
            st.markdown("**Accepted input formats**")
            st.markdown(
                "• **SKU only** → sidebar date range  \n"
                "• **SKU + days** → first sale + days  \n"
                "• **SKU + From + To** → explicit range  \n"
                "• **Excel 3 columns** → paste directly"
            )
            st.caption(
                "Batch always loads Offline independently of the Product-detail Offline toggle. "
                "Per-line date windows override the sidebar range."
            )

    _run_col, _run_info_col = st.columns([1.45, 2.55], gap="medium")
    with _run_col:
        _run_batch = st.button(
            "Run Multi-SKU analysis",
            type="primary",
            key="batch_sku_run",
            help="Loads every SKU in the list using the current sidebar parameters.",
            **_L_STRETCH_BUTTON,
        )
    with _run_info_col:
        st.caption(
            "Uses the current **sidebar parameters**. Warnings are retained for missing PIM dates, "
            "unknown SKUs, or ranges up to the catalogue date. "
            f"Up to **{_BATCH_MAX_WORKERS}** products are processed in parallel."
        )

    if _run_batch:
        # Do not set st.session_state["main_view_tab"] here — the view radio is already drawn.
        with _loading_overlay():
            _execute_batch_sku_loads(
                grain,
                d_from,
                d_to,
                missed_x,
                rolling_days,
                margin_missed_threshold_pct,
                shop_group,
                artificial_growth_pct,
                num_flows,
                ta,
            )

    batch_rows: list[dict] | None = st.session_state.get("batch_variant_rows")
    if batch_rows is None:
        st.info(
            "Add your products above and click **Run Multi-SKU analysis**. "
            "The Qty Buy tables will appear here without changing the underlying calculation logic."
        )
        return

    # ── 2. Results setup ──────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown('<div class="fb-step-kicker">2 · Results</div>', unsafe_allow_html=True)
    st.subheader("Buying recommendations")

    _elapsed = st.session_state.get("batch_last_elapsed_sec")
    _n_skus = int(st.session_state.get("batch_last_n_skus", len(batch_rows) if batch_rows else 0) or 0)
    _warn_count = sum(
        1
        for _br in (batch_rows or [])
        if str((_br or {}).get("batch_warning") or "").strip() or (_br or {}).get("error")
    )
    _ok_count = max(0, _n_skus - _warn_count)
    _m1, _m2, _m3 = st.columns(3)
    _m1.metric("Products processed", f"{_n_skus:,}")
    _m2.metric("Without warnings", f"{_ok_count:,}")
    _m3.metric("Warnings", f"{_warn_count:,}")
    if _elapsed is not None:
        st.caption(f"Last batch completed in **{float(_elapsed):.1f} s**.")

    _view_col, _combined_col = st.columns([1.2, 1.8], gap="large")
    with _view_col:
        _col_mode = st.radio(
            "Size columns",
            options=["sizes", "mapping"],
            format_func=lambda v: (
                "Actual sizes" if v == "sizes" else "S1 / S2 / … + size mapping"
            ),
            horizontal=False,
            key="batch_qty_buy_col_mode",
            help="Changes only how size columns are displayed; Qty Buy values are unchanged.",
        )
    with _combined_col:
        _combined_opts = list(_COMBINED_CHANNEL_OPTIONS)
        _combined_channels = st.multiselect(
            "Channels included in Combined",
            options=_combined_opts,
            default=[_COMBINED_CHANNEL_ONLINE],
            key="batch_combined_channels",
            help="Pick one or more channels. Only the Combined table changes.",
        )
        st.caption(
            "Use **Combined** for the working view; the channel tabs below remain available for reconciliation."
        )

    # Keep the exact existing builders and their call path. Only presentation is reorganized.
    combined_seeds, pvt_on, pvt_off, pvt_re, _order_on_batch, s_cols_batch, hi_on, hi_off, hi_re, any_warn = (
        _build_qty_buy_pivots(
            batch_rows,
            size_column_mode=_col_mode,
        )
    )
    _use_mapping_cols = _col_mode != "sizes"

    with st.expander("Qty Buy formula & table guide", expanded=True):
        st.markdown(
            """
<div class="fb-guide-neutral">
  <strong>Quantity Buy Total</strong> mainly takes into account <strong>Qty Sold Adjusted</strong>
  and <strong>Qty Missed</strong> per size. Hover over table columns for field-level explanations.
</div>
<div class="fb-guide-warning">
  <strong>Soft yellow rows</strong> contain a warning. Review the <strong>Warning</strong> column before using that row.
</div>
""",
            unsafe_allow_html=True,
        )
        if _use_mapping_cols:
            st.caption("**Size mapping** shows the actual size behind each `S1`, `S2`, … column.")
        else:
            st.caption("Size columns show the actual size labels directly; Size mapping is hidden.")
        _render_qty_buy_formula_bar()

    pvt_combined, hi_combined = _build_combined_qty_buy_pivot(
        combined_seeds,
        _combined_channels,
        s_cols_batch,
        any_warn=any_warn,
        use_mapping_cols=_use_mapping_cols,
    )

    # One visible channel at a time removes the previous long vertical stack while
    # preserving the same four table renderers and CSV exports.
    _tab_combined, _tab_online, _tab_offline, _tab_retail = st.tabs(
        ["Combined", "Online", "Offline", "Retail per shop"]
    )

    with _tab_combined:
        st.caption("Selected channels rolled into one SKU-level Qty Buy view.")
        _render_qty_buy_pivot_with_total_footer(
            pvt_combined,
            hi_combined,
            s_cols=s_cols_batch,
            include_source=False,
            include_warning=any_warn,
            include_size_mapping=_use_mapping_cols,
            size_column_mode=_col_mode,
            table_key="combined",
        )

    with _tab_online:
        st.caption("Online Qty Buy by SKU and size.")
        _render_qty_buy_pivot_with_total_footer(
            pvt_on,
            hi_on,
            s_cols=s_cols_batch,
            include_source=False,
            include_warning=any_warn,
            include_size_mapping=_use_mapping_cols,
            size_column_mode=_col_mode,
            table_key="online",
        )

    with _tab_offline:
        if pvt_off.empty:
            st.info("No Offline Qty Buy in this batch (all zero or no OFFLINE sales in range).")
        else:
            st.caption("Offline Qty Buy by SKU and size.")
            _render_qty_buy_pivot_with_total_footer(
                pvt_off,
                hi_off,
                s_cols=s_cols_batch,
                include_source=False,
                include_warning=any_warn,
                include_size_mapping=_use_mapping_cols,
                size_column_mode=_col_mode,
                table_key="offline",
            )

    with _tab_retail:
        if pvt_re.empty:
            st.info("No Retail shop rows in this batch (nothing to split to stores, or all shop totals are zero).")
        else:
            st.caption("Retail allocation split by shop, SKU and size.")
            _render_qty_buy_pivot_with_total_footer(
                pvt_re,
                hi_re,
                s_cols=s_cols_batch,
                include_source=True,
                include_warning=any_warn,
                include_size_mapping=_use_mapping_cols,
                size_column_mode=_col_mode,
                table_key="retail_per_shop",
            )

    # ── 3. Technical details ──────────────────────────────────────────────────
    st.markdown("---")
    with st.expander("Technical details · raw variant metrics", expanded=False):
        st.caption(
            "For reconciliation/debugging only. **Online** is `variant_metrics` as shown in Product detail. "
            "**Retail per shop** combines `flow_retail_m12_by_shop` with the current formula-aware shop allocation. "
            "Re-run the batch to refresh source data."
        )
        dbg_on = _debug_variant_metrics_online_by_sku(batch_rows)
        dbg_re = _debug_retail_shop_metrics_by_sku(batch_rows)
        if not dbg_on.empty:
            dbg_on = _format_debug_vm_like_product_table(dbg_on)
        if not dbg_re.empty:
            drr = dbg_re.copy()
            if "flow_retail_m12_adj" in drr.columns:
                drr["flow_retail_m12_adj"] = pd.to_numeric(
                    drr["flow_retail_m12_adj"], errors="coerce"
                ).round(2)
            if "qty_buy_retail" in drr.columns:
                drr["qty_buy_retail"] = pd.to_numeric(
                    drr["qty_buy_retail"], errors="coerce"
                ).round()
            dbg_re = drr

        _dbg_tab_on, _dbg_tab_re = st.tabs(["Online raw metrics", "Retail per-shop raw metrics"])
        with _dbg_tab_on:
            _dbg_on_cfg: dict = {}
            for _c in dbg_on.columns:
                c = str(_c)
                if c in VM_METRIC_COL_INT:
                    _dbg_on_cfg[c] = st.column_config.NumberColumn(c, format="%d")
                elif c in VM_METRIC_COL_ROUND2:
                    _dbg_on_cfg[c] = st.column_config.NumberColumn(c, format="%.2f")
                elif c in (
                    "source",
                    "sku_size",
                    "sku",
                    "size_text",
                    "ean",
                    "product_sku",
                    "product_name",
                    "batch_warning",
                    "_load_error",
                ):
                    _dbg_on_cfg[c] = st.column_config.TextColumn(c, width="medium")
            st.dataframe(
                dbg_on,
                hide_index=True,
                height=min(420, 60 + min(max(len(dbg_on), 1), 20) * 34),
                column_config=_dbg_on_cfg or None,
                **_L_STRETCH_DATAFRAME,
            )

        with _dbg_tab_re:
            st.caption(
                "`flow_retail_m12_adj` = Flow Retail; `qty_buy_retail` = M1–2 in-store part per shop, "
                "merged on product + shop + size."
            )
            _dbg_re_cfg: dict = {}
            for _c in dbg_re.columns:
                c = str(_c)
                if c in (
                    "source",
                    "product_sku",
                    "product_name",
                    "batch_warning",
                    "shop_code",
                    "shop_name",
                    "size_text",
                    "ean",
                ):
                    _dbg_re_cfg[c] = st.column_config.TextColumn(c, width="medium")
                elif c == "flow_retail_m12_adj":
                    _dbg_re_cfg[c] = st.column_config.NumberColumn(c, format="%.2f")
                elif c in ("simp_id", "qty_buy_retail"):
                    _dbg_re_cfg[c] = st.column_config.NumberColumn(c, format="%d")
            st.dataframe(
                dbg_re,
                hide_index=True,
                height=min(420, 60 + min(max(len(dbg_re), 1), 25) * 34),
                column_config=_dbg_re_cfg or None,
                **_L_STRETCH_DATAFRAME,
            )

def render_product_tab(data: dict) -> None:
    st.subheader("Product")
    _render_product_section_streamlit(data.get("product_card"), data.get("attribution") or {})

    st.markdown("---")
    data = _preflight_refetch_overview_channel_grain(data)

    attr = data["attribution"]
    xf = data.get("overview_x_field", "d")

    overview = merge_overview(data["sales"], data["stock"], xf)
    _pur_ts = data.get("purchase_timeseries") or []
    if _pur_ts:
        _p_df = pd.DataFrame(_pur_ts)
        if xf == "d":
            if not overview.empty:
                overview = overview.copy()
                overview[xf] = pd.to_datetime(overview[xf], errors="coerce").dt.strftime("%Y-%m-%d")
            _p_df = _p_df.copy()
            _p_df[xf] = pd.to_datetime(_p_df[xf], errors="coerce").dt.strftime("%Y-%m-%d")
        if overview.empty:
            overview = _p_df
        else:
            overview = overview.merge(_p_df, on=xf, how="outer")
        overview = _sort_overview_df(overview, xf)
        overview["received_qty"] = pd.to_numeric(overview.get("received_qty"), errors="coerce").fillna(0.0)
        overview["qty_to_receive"] = pd.to_numeric(overview.get("qty_to_receive"), errors="coerce").fillna(0.0)
        for _rc, _z in (("received_qty_retail", 0.0), ("qty_to_receive_retail", 0.0)):
            if _rc in overview.columns:
                overview[_rc] = pd.to_numeric(overview[_rc], errors="coerce").fillna(_z)
            else:
                overview[_rc] = _z
    elif not overview.empty:
        overview = overview.copy()
        overview["received_qty"] = 0.0
        overview["qty_to_receive"] = 0.0
        overview["received_qty_retail"] = 0.0
        overview["qty_to_receive_retail"] = 0.0
    
    _chart_start = _overview_chart_start_x(data, xf)
    if _chart_start is not None and not overview.empty:
        overview = _trim_overview_from_x(overview, xf, _chart_start)
    
    if not overview.empty:
        for _c, _z in (
            ("qty_sold", 0.0),
            ("qty_sold_adjusted", 0.0),
            ("stock_qty", 0.0),
            ("turnover", 0.0),
            ("margin", 0.0),
            ("stock_value", 0.0),
        ):
            if _c not in overview.columns:
                overview[_c] = _z
            else:
                overview[_c] = pd.to_numeric(overview[_c], errors="coerce").fillna(0.0)
    
    missed_rows = data.get("missed_sales_daily") or []
    m_df = pd.DataFrame(missed_rows) if missed_rows else pd.DataFrame()

    if data.get("variant_metrics") or data.get("at_a_glance"):
        _qbf_gl = _render_qty_buy_formula_bar()
        if _qbf_gl != default_qty_buy_formula():
            st.caption(
                "Custom formula active — round **per size**, then sum; **Artificial growth %** scales totals. "
                "Flow F1..Fn % weights still follow the data-driven online timing model."
            )
    else:
        _qbf_gl = _qty_buy_formula_from_session()

    _ag = data.get("at_a_glance")
    if _ag and _ag.get("online"):
        _on = _ag.get("online") or {}
        _re = _ag.get("retail") or {}
        _off = _ag.get("offline")
        _agp_load = float(data.get("artificial_growth_pct") or 0.0)
        _vm_for_buy = list(data.get("variant_metrics") or [])
        _ch_buys = (
            sku_channel_qty_buy_totals(_vm_for_buy, _qbf_gl, growth_pct=_agp_load)
            if _vm_for_buy
            else {}
        )
        _formula_comps = (
            sku_formula_component_totals(_vm_for_buy, _qbf_gl) if _vm_for_buy else {}
        )
        _gl_rows: list[dict[str, object]] = []
        _channel_pairs: list[tuple[str, dict]] = [("online", _on), ("retail", _re)]
        if _off:
            _channel_pairs.insert(1, ("offline", _off))
        for _ch, _r in _channel_pairs:
            _qb_raw = _r.get("qty_buy")
            _qbuy = (
                float(_qb_raw)
                if _qb_raw is not None
                else (float(_r.get("qty_sold") or 0) + float(_r.get("missed_est") or 0))
            )
            if _ch_buys:
                _qbuy = float(_ch_buys.get(_ch, int(round(_qbuy))))
            # Informational channel metrics use the exact same canonical aggregation
            # and rounding path as Multi-SKU. Qty Buy remains formula-driven and
            # intentionally rounds per size before summing.
            if _vm_for_buy:
                _shared_metrics = channel_metric_display_summary(_vm_for_buy, _ch)
                _qty_sold_disp = int(_shared_metrics.get("qty_sold") or 0)
                _qty_bundle_disp = int(_shared_metrics.get("qty_in_bundle") or 0)
                _qsa_raw = _shared_metrics.get("qty_sold_adjusted")
                _qm_raw = _shared_metrics.get("qty_missed")
                _qsa_disp: object = pd.NA if _qsa_raw is None else int(_qsa_raw)
                _qm_disp: object = pd.NA if _qm_raw is None else int(_qm_raw)
                _turn = float(_shared_metrics.get("turnover") or 0.0)
                _margin_eur = float(_shared_metrics.get("margin") or 0.0)
                _margin_pct = float(_shared_metrics.get("margin_pct") or 0.0)
            else:
                _qty_sold_disp = int(round(float(_r.get("qty_sold") or 0)))
                _qty_bundle_disp = int(round(float(_r.get("qty_sold_in_bundle") or 0)))
                if _ch == "offline":
                    _qsa_disp = pd.NA
                    _qm_disp = pd.NA
                else:
                    _qsa_disp = int(round(float(_r.get("qty_sold_adjusted") or 0)))
                    _qm_disp = int(round(float(_r.get("missed_est") or 0)))
                _turn = float(_r.get("turnover") or 0)
                _margin_eur = float(_r.get("margin") or 0)
                _margin_pct = float(_r.get("margin_pct") or 0)

            _tprc = float(_r.get("total_purchased_fair", _r.get("total_purchased") or 0) or 0)
            _rto = (_turn / _tprc) if _tprc > 0 else float("nan")
            _gl_rows.append(
                {
                    "Channel": str(_r.get("channel", _ch.title())),
                    "Qty sold": _qty_sold_disp,
                    "Qty sold (adj.)": _qsa_disp,
                    "Qty Missed (est.)": _qm_disp,
                    "Growth %": round(_agp_load, 4),
                    "Qty Buy": int(round(_qbuy)),
                    "Qty in bundle": _qty_bundle_disp,
                    "Turnover": _turn,
                    "Margin (€)": _margin_eur,
                    "Margin %": _margin_pct,
                    "Received Qty": int(round(float(_r.get("qty_received_total") or 0))),
                    "Total Purchased (Fair) (€)": _tprc,
                    "T/O : T/P": _rto,
                    "Qty to Receive (Total)": int(round(float(_r.get("qty_to_receive_total") or 0))),
                    "Avg PH (€)": float(_r.get("avg_ph_price") or 0),
                    "Stock qty": int(round(float(_r.get("stock_qty_last") or 0))),
                    "Stock value (€)": float(_r.get("stock_value_last") or 0),
                }
            )
        # Build Total from the exact channel-row values above. Integer quantity
        # fields are already rounded for display/formula reconciliation, so summing
        # those values prevents hidden pre-rounding values from disagreeing with Total.
        _gl_rows.append(build_at_a_glance_total_row(_gl_rows))
        _gl_df = pd.DataFrame(_gl_rows)
        _gl_csv = io.StringIO()
        _gl_df.to_csv(_gl_csv, index=False)

        _gl_view = _at_a_glance_display_format(_gl_df)
        _gl_sty = _gl_view.style.apply(_at_a_glance_table_style, axis=None)
        _gl_rows_h = min(320, 44 + len(_gl_view) * 32)

        st.divider()
        _h1, _h2 = st.columns([4, 1])
        with _h1:
            st.subheader("At a glance", help=_at_a_glance_subheader_help(data))
        with _h2:
            st.download_button(
                "CSV",
                data=_gl_csv.getvalue(),
                file_name=f"at_a_glance_{_download_timestamp_amsterdam()}.csv",
                mime="text/csv",
                help="Unformatted numeric export (same as underlying data).",
                **_L_STRETCH_DOWNLOAD,
            )

        _ghelp = {
            "Channel": "Online, Retail, or Total (combined where applicable).",
            "Qty sold": (
                "When **variant_metrics** are present, **sum of the same per-size** online or retail `qty_sold` columns as in "
                "*Sizes / EANs*; otherwise a single product roll-up for the period."
            ),
            "Qty sold (adj.)": (
                "Canonical informational metric shared with **Multi-SKU**: sum the raw per-size/EAN adjusted values "
                "for the channel first, then round the channel total once. It does **not** change with Qty Buy formula selections."
            ),
            "Qty Missed (est.)": (
                "Canonical informational metric shared with **Multi-SKU**: sum raw per-size `missed_qty_est` first, "
                "then round the Online channel total once. Retail is 0; Offline is not applicable."
            ),
            "Growth %": (
                "Sidebar **Artificial growth %** applied to **qty buy** for this load (displayed as **+0.00%**; "
                "same value on Online and Retail rows; **Total** row shows **—**)."
            ),
            "Qty Buy": (
                "From **Qty Buy formula**: int(round) **per size**, then sum per channel. "
                "**Online** can include Retail M3+ (adj.) — not shown in the adj./missed columns."
            ),
            "Qty in bundle": (
                "Units sold as part of a **bundle** (`bundle_product_id` set on the order line). "
                "Subset of **Qty sold** for that channel."
            ),
            "Turnover (€)": "Sum of per-size **turnover_online** or **turnover_retail** when variant data is present; else product channel total.",
            "Margin (€)": "Sum of per-size **margin_online** or **margin_retail** when variant data is present; else product channel total.",
            "Margin %": "Recomputed as margin ÷ turnover for that channel (from summed €). **Total** row: combined margin ÷ combined turnover.",
            "Received Qty": (
                "**Online:** central receipts received in the period (received date in range). "
                "**Retail:** store receipts received in the same sense."
            ),
            "Total Purchased (Fair) (€)": (
                "Sum of (received qty×unit PH) time-weighted to **period end** for that channel’s inbound scope: each line accrues "
                "min(days from **received date** to **date_to**, 30) / 30 of its nominal value. "
                "Online = central receipts; Retail = store receipts. See *purchase_fair_rule*."
            ),
            "T/O : T/P": "Turnover ÷ total purchased (fair) for the channel. Total row: combined turnover ÷ combined fair purchase.",
            "Qty to Receive (Total)": (
                "Sum of qty_to_receive on all lines for that channel’s inbound purchase scope (not limited to the selected date range). "
                "Online = central receipts; Retail = store receipts."
            ),
            "Avg PH (€)": "Average purchase unit price, weighted by received quantity in the period.",
            "Stock qty": "Latest stock quantity snapshot for this channel’s warehouses.",
            "Stock value (€)": "Latest stock value snapshot for this channel.",
        }
        _gcfg = {k: st.column_config.TextColumn(k, help=_ghelp[k]) for k in _ghelp}

        _ag_period = _at_a_glance_period_caption(data)
        if _ag_period:
            st.caption(_ag_period)
        st.dataframe(
            _gl_sty,
            hide_index=True,
            height=_gl_rows_h,
            column_config=_gcfg,
            **_L_STRETCH_DATAFRAME,
        )
        if _vm_for_buy and _formula_comps and _ch_buys:
            _on_buy = int(_ch_buys.get("online", 0))
            st.caption(
                online_buy_breakdown_text(
                    _formula_comps, _qbf_gl, total=_on_buy, growth_pct=_agp_load
                )
            )
        _qb_sz = _at_a_glance_qty_buy_size_pivot(
            data, formula=_qbf_gl, growth_pct=_agp_load
        )
        if not _qb_sz.empty:
            _qb_ch = "Online / Offline / Retail" if data.get("include_offline") else "Online / Retail"
            st.caption(
                f"Qty Buy by size — channel split from the **Qty Buy formula** (rows: {_qb_ch})."
            )
            _qb_sz_view = _qb_sz.copy()
            if "Growth %" in _qb_sz_view.columns:
                _qb_sz_view["Growth %"] = _qb_sz_view["Growth %"].map(_fmt_growth_pct_display)
            _qb_cols: dict[str, object] = {
                "SKU": st.column_config.TextColumn(
                    "SKU",
                    help="Current product SKU.",
                    width="small",
                ),
                "Channel": st.column_config.TextColumn(
                    "Channel",
                    help="Channel split (Online, Offline when loaded, Retail).",
                    width="small",
                ),
                "Growth %": st.column_config.TextColumn(
                    "Growth %",
                    help="Sidebar **Artificial growth %** for this load (e.g. **+0.00%**).",
                ),
                "Qty Buy (total)": st.column_config.NumberColumn(
                    "Qty Buy (total)",
                    format="%d",
                    help="**Qty buy (total)** = **Qty sold (adj.)** + **Qty missed** for this channel row.",
                )
            }
            for _c in _qb_sz.columns:
                if _c not in ("SKU", "Channel", "Growth %", "Qty Buy (total)"):
                    _qb_cols[_c] = st.column_config.NumberColumn(
                        _c,
                        format="%d",
                        help="Qty Buy for this size and channel.",
                    )
            st.dataframe(
                _qb_sz_view,
                hide_index=True,
                height=min(180, 54 + len(_qb_sz) * 36),
                column_config=_qb_cols,
                **_L_STRETCH_DATAFRAME,
            )
        _retail_glimpse_notes(data)
    else:
        st.subheader("At a glance", help=_at_a_glance_subheader_help(data))
        tot_qty = (
            float(overview["qty_sold"].sum())
            if not overview.empty and "qty_sold" in overview.columns
            else 0.0
        )
        tot_missed = (
            float(m_df["missed_units_est"].sum())
            if not m_df.empty and "missed_units_est" in m_df.columns
            else 0.0
        )
        if not overview.empty and "margin" in overview.columns and "turnover" in overview.columns:
            sm = pd.to_numeric(overview["margin"], errors="coerce").fillna(0).sum()
            stv = pd.to_numeric(overview["turnover"], errors="coerce").fillna(0).sum()
            blend_margin_pct = (100.0 * sm / stv) if stv else 0.0
        elif not overview.empty and "margin_pct" in overview.columns:
            blend_margin_pct = float(overview["margin_pct"].mean())
        else:
            blend_margin_pct = 0.0
        last_stock = (
            float(overview["stock_qty"].iloc[-1])
            if not overview.empty and "stock_qty" in overview.columns
            else 0.0
        )
        _c1, _c2, _c3, _c4 = st.columns(4)
        _c1.metric("Total qty sold (period)", f"{tot_qty:,.2f}")
        _c2.metric("Total missed (est.)", f"{tot_missed:,.2f}")
        _c3.metric("Blended margin %", f"{blend_margin_pct:.2f}%")
        _c4.metric("Stock qty (last point)", f"{last_stock:,.2f}")
        _retail_glimpse_notes(data)

    with st.expander("Retail shops (period activity) — full table", expanded=False):
        st.caption(
            "Retail shops with sales or closing stock. Stock uses the last available snapshot for each mapped warehouse. "
            "**Sold sizes** = period units by size (EAN) per shop. Shops with no sales and no mapped stock are omitted."
        )
        _rs = data.get("retail_shops") or []
        if _rs:
            st.dataframe(
                pd.DataFrame(_rs).rename(
                    columns={
                        "shop_code": "Shop code",
                        "shop_name": "Shop name",
                        "main_warehouse_codes": "Main warehouse(s)",
                        "period_qty_sold": "Period qty sold",
                        "period_turnover": "Period turnover",
                        "period_margin": "Period margin",
                        "stock_qty_last": "Stock qty (last day, mapped WH)",
                        "sold_sizes": "Sold sizes (period)",
                    }
                ),
                hide_index=True,
                **_L_STRETCH_DATAFRAME,
            )
        else:
            st.caption("No retail shops with period sales or stock in mapped warehouses for this product.")

    st.markdown("---")
    st.subheader("Overview: sales, stock, margin %, missed sales")
    st.caption(
        "**Sales & stock channel** and **Time grain** control this chart; the series reloads when either changes."
    )
    _render_overview_channel_grain_selectors(data)

    if not overview.empty:
        if "margin_pct" not in overview.columns:
            tnr = pd.to_numeric(overview.get("turnover", 0), errors="coerce").fillna(0)
            m = pd.to_numeric(overview.get("margin", 0), errors="coerce").fillna(0)
            overview["margin_pct"] = (100.0 * m / tnr.replace(0, float("nan"))).fillna(0)
    
        ov2 = attach_missed_to_overview(
            overview,
            xf,
            missed_rows,
            attr,
            missed_x=float(data.get("missed_x", 1.0) or 1.0),
            rolling_days=int(data.get("rolling_days", 28) or 28),
        )
        ov2["missed_units_est"] = pd.to_numeric(ov2["missed_units_est"], errors="coerce").fillna(0.0)
    
        x_title = {
            "d": "Date",
            "since_fs": "Days since first sale",
            "since_fs_week": "Week index since first sale (7-day blocks)",
            "since_fs_month": "Month index since first sale (30-day blocks)",
        }.get(xf, xf)
    
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.12,
            row_heights=[0.58, 0.42],
            specs=[[{"secondary_y": True}], [{"secondary_y": True}]],
            subplot_titles=(
                "Qty sold, stock & inbound (received / to receive)",
                "Margin % & missed sales (est.)",
            ),
        )
        xv = ov2[xf]
        if "qty_sold_adjusted" not in ov2.columns:
            ov2 = ov2.copy()
            ov2["qty_sold_adjusted"] = 0.0
        fig.add_trace(
            go.Bar(
                x=xv,
                y=ov2["qty_sold"],
                name="Qty sold",
                marker_color="#2ecc71",
                offsetgroup=1,
            ),
            row=1,
            col=1,
            secondary_y=False,
        )
        fig.add_trace(
            go.Bar(
                x=xv,
                y=ov2["qty_sold_adjusted"],
                name="Qty sold (adj.)",
                marker_color="#1b7f4a",
                offsetgroup=2,
            ),
            row=1,
            col=1,
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=xv,
                y=ov2["stock_qty"],
                name="Stock qty",
                mode="lines",
                line=dict(color="#9b59b6", width=2),
            ),
            row=1,
            col=1,
            secondary_y=True,
        )
        if "received_qty" in ov2.columns:
            fig.add_trace(
                go.Bar(
                    x=xv,
                    y=_bar_y_skip_zero(pd.to_numeric(ov2["received_qty"], errors="coerce")),
                    name="Received qty (central receipts)",
                    marker=dict(color="rgba(26, 188, 156, 0.42)", line=dict(width=0)),
                    offsetgroup=2,
                ),
                row=1,
                col=1,
                secondary_y=True,
            )
        if "qty_to_receive" in ov2.columns:
            fig.add_trace(
                go.Bar(
                    x=xv,
                    y=_bar_y_skip_zero(pd.to_numeric(ov2["qty_to_receive"], errors="coerce")),
                    name="Qty to receive — expected (CENTRAL)",
                    marker=dict(color="rgba(230, 126, 34, 0.42)", line=dict(width=0)),
                    offsetgroup=3,
                ),
                row=1,
                col=1,
                secondary_y=True,
            )
        fig.add_trace(
            go.Scatter(
                x=xv,
                y=ov2["margin_pct"],
                name="Margin %",
                mode="lines",
                line=dict(color="#f39c12", width=2),
                hovertemplate="%{y:.2f}%<extra></extra>",
            ),
            row=2,
            col=1,
            secondary_y=False,
        )
        _miss_y = pd.to_numeric(ov2["missed_units_est"], errors="coerce").fillna(0.0)
        _hov_col = ov2["hover_missed"] if "hover_missed" in ov2.columns else None
        _miss_hover: list[str] = []
        for i in range(len(ov2)):
            raw_h = ""
            if _hov_col is not None and i < len(_hov_col):
                cell = _hov_col.iloc[i]
                raw_h = str(cell) if pd.notna(cell) else ""
            if not str(raw_h).strip():
                raw_h = f"<b>After gate (total)</b> {float(_miss_y.iloc[i]):.3f}"
            _miss_hover.append(raw_h)
        fig.add_trace(
            go.Scatter(
                x=xv,
                y=ov2["missed_units_est"],
                name="Missed sales (est.)",
                mode="lines+markers",
                line=dict(color="#e74c3c", width=2),
                marker=dict(size=5),
                hoverinfo="text",
                hovertext=_miss_hover,
            ),
            row=2,
            col=1,
            secondary_y=True,
        )
        fig.update_xaxes(title_text=x_title, row=2, col=1)
        fig.update_yaxes(
            title_text="Qty sold",
            row=1,
            col=1,
            secondary_y=False,
            showgrid=True,
            tickformat=",.0f",
        )
        fig.update_yaxes(
            title_text="Stock / inbound qty",
            row=1,
            col=1,
            secondary_y=True,
            showgrid=False,
            tickformat=",.0f",
        )
        fig.update_yaxes(
            title_text="Margin %",
            row=2,
            col=1,
            secondary_y=False,
            showgrid=True,
            tickformat=".2f",
        )
        fig.update_yaxes(
            title_text="Missed units (est.)",
            row=2,
            col=1,
            secondary_y=True,
            showgrid=False,
            tickformat=".2f",
        )
        fig.update_layout(
            height=560,
            legend=dict(orientation="h", yanchor="bottom", y=1.06),
            barmode="group",
        )
        st.plotly_chart(fig, **_L_STRETCH_PLOTLY)
    else:
        ov2 = overview.copy()
        st.warning("No sales/stock rows in this date range.")

    _d_from_chart = _coerce_date_val(data.get("date_from"))
    _d_to_chart = _coerce_date_val(data.get("date_to"))
    _missed_start = (
        _missed_chart_start(_d_from_chart, _d_to_chart, attr)
        if _d_from_chart is not None and _d_to_chart is not None
        else None
    )
    _missed_rows_plot = data.get("missed_sales_daily") or []
    if _missed_start is not None:
        _missed_rows_plot = _filter_missed_rows_from_date(list(_missed_rows_plot), _missed_start)
    
    _m_focus = "all"
    missed_df = pd.DataFrame()
    if _missed_rows_plot:
        with st.expander("Missed sales (estimate)", expanded=False):
            _missed_size_opts = _missed_chart_size_options(data)
            _missed_labels = [l for _, l in _missed_size_opts]
            _missed_key_by_label = {l: k for k, l in _missed_size_opts}
            _missed_idx = _default_missed_size_select_index(_missed_size_opts, _missed_rows_plot)
            _m_scope = f"{data.get('sku')}_{data.get('date_from')}_{data.get('date_to')}"
            _pick_lbl = st.selectbox(
                "Size focus (SKU—size)",
                _missed_labels,
                index=_missed_idx,
                key=f"missed_series_size_select__{_m_scope}",
                help="Defaults to the size with the **highest** total missed (est. after gate) in the chart range; "
                "or **all sizes** if every per-size total is 0. Pick a size to see only that size’s series.",
            )
            _m_focus = _missed_key_by_label.get(_pick_lbl, "all")
            _m_rows_f = _apply_missed_size_focus(_missed_rows_plot, _m_focus)
            _m_mx = float(data.get("missed_x", 1.0) or 1.0)
            _m_roll = int(data.get("rolling_days", 28) or 28)
            missed_df = rollup_missed(
                _m_rows_f,
                str(data.get("missed_rollup_grain", "daily")),
                missed_x=_m_mx,
                rolling_days=_m_roll,
                focus_key=_m_focus,
            )

            if not missed_df.empty:
                if _missed_start is not None and _d_from_chart is not None and _missed_start > _d_from_chart:
                    st.caption(
                        f"Series starts at **first day on sale** ({_missed_start.isoformat()}) "
                        f"(within your selected period). "
                        f"Earlier dates in the range are omitted from this chart."
                    )
                st.caption(
                    "**Online only** — missed sales ignore retail; velocity and OOS use **online** sales and "
                    "**online** warehouse stock (WEB-STOCK + INBOUND). **Per size:** if that size’s stock is 0, "
                    "missed ≈ x × rolling average of **that size’s** daily **online** qty; then **sum sizes** per day. "
                    "**Weekly gate:** weeks **with** online sales use margin ÷ turnover vs the **entered** floor; "
                    "weeks **with no** sales **inherit** the gate from the **last week that had** sales. **Hover** the red "
                    "bars for a **size breakdown**; the **green** line is **online** qty; the **purple** line is "
                    "**WEB-STOCK** stock only (all sizes or the selected size), for context with OOS/missed."
                )
                _qty_legend = (
                    "Online qty (selected size)" if str(_m_focus) != "all" else "Online qty sold (all sizes)"
                )
                _mw_legend = (
                    "Stock Qty (MW) — selected size" if str(_m_focus) != "all" else "Stock Qty (MW) — all sizes"
                )
                _hover_m = None
                if "hover_missed" in missed_df.columns:
                    _hover_m = missed_df["hover_missed"].where(missed_df["hover_missed"].notna(), None)
                if _hover_m is None or _hover_m.isna().all():
                    _ht_list = [f"After gate: {v:.2f}" for v in missed_df["missed_units_est"].astype(float)]
                else:
                    _ht_list = [str(x) for x in _hover_m.tolist()]

                fig2 = make_subplots(specs=[[{"secondary_y": True}]])
                xcol = "d" if "d" in missed_df.columns else missed_df.columns[0]
                fig2.add_trace(
                    go.Bar(
                        x=missed_df[xcol],
                        y=missed_df["missed_units_est"],
                        name="Missed units (after gate)",
                        marker_color="#e74c3c",
                        hoverinfo="text",
                        hovertext=_ht_list,
                    ),
                    secondary_y=False,
                )
                fig2.add_trace(
                    go.Scatter(
                        x=missed_df[xcol],
                        y=missed_df["qty_sold"],
                        name=_qty_legend,
                        mode="lines+markers",
                        line=dict(color="#2ecc71"),
                        hovertemplate="%{x}<br>" + _qty_legend + ": %{y:.0f}<extra></extra>",
                    ),
                    secondary_y=True,
                )
                if "stock_qty_mw" in missed_df.columns and missed_df["stock_qty_mw"].notna().any():
                    fig2.add_trace(
                        go.Scatter(
                            x=missed_df[xcol],
                            y=missed_df["stock_qty_mw"],
                            name=_mw_legend,
                            mode="lines+markers",
                            line=dict(color="#8e44ad", dash="dot"),
                            marker=dict(size=4),
                            hovertemplate="%{x}<br>" + _mw_legend + ": %{y:,.0f}<extra></extra>",
                        ),
                        secondary_y=True,
                    )
                fig2.update_yaxes(
                    title_text="Missed units", secondary_y=False, showgrid=True, tickformat=".2f"
                )
                fig2.update_yaxes(
                    title_text="Online qty + WEB-STOCK stock (context)",
                    secondary_y=True,
                    showgrid=False,
                    tickformat=",.0f",
                )
                fig2.update_layout(height=400, legend=dict(orientation="h", yanchor="bottom", y=1.02))
                st.plotly_chart(fig2, **_L_STRETCH_PLOTLY)

                _miss_piv = _missed_sku_size_totals_pivot(data, _missed_rows_plot)
                if not _miss_piv.empty:
                    st.caption(
                        "**Total missed (est., after weekly gate) in the chart range** — one value per size; "
                        "same dates as the series above (independent of the size focus dropdown). "
                        "Darker = larger share in this period (relative to other sizes)."
                    )
                    _num_subset = [c for c in _miss_piv.columns if c != "SKU"]
                    _msty = _miss_piv.style.format(
                        "{:,.2f}",
                        na_rep="—",
                        subset=_num_subset,
                    ).background_gradient(
                        cmap="YlOrRd",
                        axis=1,
                        low=0.2,
                        high=0.85,
                        subset=_num_subset,
                    )
                    st.dataframe(
                        _msty,
                        hide_index=True,
                        **_L_STRETCH_DATAFRAME,
                    )
                elif _missed_rows_plot:
                    st.caption(
                        "Per-size missed breakdown is not in the loaded payload; reload the product to fill this summary."
                    )

                wmg = _filter_weekly_margin_after_first_sale(
                    list(data.get("missed_sales_weekly_margin") or []),
                    data.get("attribution") or {},
                )
                if wmg:
                    st.markdown("##### Weekly margin % (calendar weeks) & gate")
                    _fd_wm = _parse_first_day_attr(data.get("attribution") or {})
                    if _fd_wm is not None:
                        st.caption(
                            f"ISO weeks with **week start** ≥ **{week_key(_fd_wm).isoformat()}** "
                            f"(week of **first day on sale** {_fd_wm.isoformat()}); earlier weeks omitted."
                        )
                    st.dataframe(
                        pd.DataFrame(wmg),
                        hide_index=True,
                        **_L_STRETCH_DATAFRAME,
                    )
            else:
                st.caption("No missed-estimate points for this size focus in the chart range.")

    def _normalize_flow_weights_list(weights: list[float]) -> list[float]:
        """Scale non-negative weights so effective percentages sum to 100 (for allocation)."""
        vals = [max(0.0, float(w)) for w in weights]
        s = sum(vals)
        n = len(vals)
        if n <= 0:
            return []
        if s <= 0:
            share = 100.0 / n
            return [share] * n
        return [100.0 * v / s for v in vals]

    def _suggested_flow_pct_for_display(_f: dict, num_flows: int) -> list[float]:
        nf = clamp_num_flows(num_flows)
        share = 100.0 / nf
        pcts = [float((_f or {}).get(flow_pct_key(i)) or share) for i in range(1, nf + 1)]
        return _normalize_flow_weights_list(pcts)
    
    
    def _style_variant_metrics_df(
        df: pd.DataFrame,
        qty_col: str | None,
        renames: dict[str, str],
        *,
        has_index: bool = False,
        transposed: bool = False,
        qty_row: str | None = None,
        index_to_internal: dict[str, str] | None = None,
        sku_col: str | None = None,
        header_groups: dict[str, str] | None = None,
    ):
        """Header colors (online vs retail) + highlight Qty buy total + bold TOTAL row/column."""
        _hdr_groups = header_groups or VARIANT_METRIC_HEADER_GROUP
        if transposed:
            inv = index_to_internal or {}
            sku_label = sku_col or "SKU"
            header_styles: list[dict[str, object]] = []
            header_styles.append(
                {
                    "selector": "thead tr th:nth-of-type(1)",
                    "props": [
                        ("background-color", VARIANT_HEADER_BG["neutral"]),
                        ("color", "#111111"),
                        ("font-weight", "600"),
                    ],
                }
            )
            header_styles.append(
                {
                    "selector": "thead tr th:nth-of-type(2)",
                    "props": [
                        ("background-color", VARIANT_HEADER_BG["neutral"]),
                        ("color", "#111111"),
                        ("font-weight", "600"),
                    ],
                }
            )
            for j in range(max(0, len(df.columns) - 1)):
                header_styles.append(
                    {
                        "selector": f"thead tr th:nth-of-type({3 + j})",
                        "props": [
                            ("background-color", VARIANT_HEADER_BG["neutral"]),
                            ("color", "#111111"),
                            ("font-weight", "600"),
                        ],
                    }
                )
            header_styles.append(
                {
                    "selector": f"thead tr th:nth-of-type({2 + len(df.columns)})",
                    "props": [
                        ("background-color", VARIANT_HEADER_BG["total"]),
                        ("color", "#111111"),
                        ("font-weight", "600"),
                    ],
                }
            )

            def _index_style(label: object) -> str:
                if qty_row and str(label) == str(qty_row):
                    return "background-color: #E3F2FD; color: #0D47A1; font-weight: 700"
                ik = str(inv.get(str(label), ""))
                g = _hdr_groups.get(ik, "neutral")
                bg = VARIANT_HEADER_BG.get(g, VARIANT_HEADER_BG["neutral"])
                return f"background-color: {bg}; color: #111111; font-weight: 600"

            def _row_styles_transposed(row: pd.Series) -> list[str]:
                is_qty = bool(qty_row) and str(row.name) == str(qty_row)
                out: list[str] = []
                for col in row.index:
                    parts: list[str] = []
                    if is_qty:
                        parts.append("background-color: #E3F2FD; color: #0D47A1; font-weight: 700")
                    elif str(col) == "Total":
                        parts.append("font-weight: 700")
                        parts.append("background-color: #F5F5F5")
                    out.append("; ".join(parts) if parts else "")
                return out

            return (
                df.style.set_table_styles(header_styles, overwrite=False)
                .map_index(_index_style, axis=0)
                .apply(_row_styles_transposed, axis=1)
            )

        inv = {str(v): k for k, v in renames.items()}
        header_styles: list[dict[str, object]] = []
        th_pos = 2 if has_index else 1
        for j, dname in enumerate(df.columns, start=0):
            ik = str(inv.get(str(dname), ""))
            g = _hdr_groups.get(ik, "neutral")
            bg = VARIANT_HEADER_BG.get(g, VARIANT_HEADER_BG["neutral"])
            n = th_pos + j
            header_styles.append(
                {
                    "selector": f"thead tr th:nth-of-type({n})",
                    "props": [
                        ("background-color", bg),
                        ("color", "#111111"),
                        ("font-weight", "600"),
                    ],
                }
            )

        def _row_styles(row: pd.Series) -> list[str]:
            idx = row.name
            is_total = str(idx if idx is not None else "").strip().upper() == "TOTAL"
            out: list[str] = []
            for col in row.index:
                parts: list[str] = []
                if qty_col and str(col) == str(qty_col):
                    parts.append("background-color: #E3F2FD; color: #0D47A1")
                if is_total:
                    parts.append("font-weight: 700")
                    if not qty_col or str(col) != str(qty_col):
                        parts.append("background-color: #F5F5F5")
                out.append("; ".join(parts) if parts else "")
            return out

        sty = (
            df.style.set_table_styles(header_styles, overwrite=False)
            .apply(_row_styles, axis=1)
        )
        if not has_index:
            sty = sty.hide(axis="index")
        return sty
    
    
    st.divider()
    st.markdown("### Flows by Size")
    vm = data.get("variant_metrics") or []
    if vm:
        _num_flows = clamp_num_flows(
            int(data.get("num_flows") or st.session_state.get("sidebar_num_flows") or FLOW_COUNT_DEFAULT)
        )
        _fs = data.get("flow_suggestion") or {}
        _vdf = pd.DataFrame(vm)
        _vdf["sku_size"] = (
            _vdf["sku"].astype(str) + " — " + _vdf["size_text"].fillna("—").astype(str)
        )
        _tot = _fs.get("totals") or {}
        _variant_cols = _build_variant_col_def(_num_flows)
        _metric_header_groups = _variant_metric_header_groups(_num_flows)
        _metric_col_help = _variant_metric_col_help(_num_flows)

        _sig = (
            f"{data.get('sku')}_{data.get('date_from')}_{data.get('date_to')}_fwv2_{_num_flows}"
        )
        if st.session_state.get("flow_pct_sig") != _sig:
            st.session_state["flow_pct_sig"] = _sig
            for i, pct in enumerate(_suggested_flow_pct_for_display(_fs, _num_flows), start=1):
                st.session_state[_flow_w_key(i)] = pct

        _flow_range = "–".join(f"F{i}" for i in range(1, _num_flows + 1))
        st.markdown(f"#### Flows — {_flow_range} weights")

        if _fs.get("first_day_on_sale"):
            st.caption(f"First day on sale: `{_fs.get('first_day_on_sale')}`")

        _ivn = str(_fs.get("flow_f123_interval_note") or "").strip()
        if _ivn:
            st.caption(_ivn)

        _disp_pcts = _suggested_flow_pct_for_display(_fs, _num_flows)

        st.markdown("#### Set weights")
        _weight_cols = st.columns([1] * _num_flows + [2])
        for i in range(1, _num_flows + 1):
            _weight_cols[i - 1].number_input(
                f"F{i}",
                min_value=0.0,
                max_value=100.0,
                key=_flow_w_key(i),
                step=0.5,
            )
        _qbf_flow = _qty_buy_formula_from_session()
        _agp_flow = float(data.get("artificial_growth_pct") or 0.0)
        _flow_cap_lines = flow_caption_lines(_qbf_flow, _num_flows)
        _weight_cols[_num_flows].caption("  \n".join(_flow_cap_lines))
        if _qbf_flow != default_qty_buy_formula():
            st.caption(
                "Flow % weights use the data-driven online timing model; quantities use your **Qty Buy formula**."
            )

        _weights = [float(st.session_state.get(_flow_w_key(i)) or 0) for i in range(1, _num_flows + 1)]
        _raw_sum = sum(_weights)
        if _raw_sum > 100.0001:
            _head_sum = sum(_weights[:-1]) if _num_flows > 1 else 0.0
            _last_i = _num_flows
            if _num_flows > 1 and _head_sum > 100.0001:
                st.warning(
                    f"Total = {_raw_sum:.1f}% → F1..F{_num_flows - 1} exceed 100%. Reduce them first."
                )
            else:
                _last_cap = max(0.0, 100.0 - _head_sum)
                st.warning(
                    f"Total = {_raw_sum:.1f}% → Set F{_last_i} ≈ {_last_cap:.1f}% "
                    f"(current: {_weights[-1]:.1f}%)."
                )
            st.toast("Weights exceed 100%", icon="⚠️")

        _p_list = _normalize_flow_weights_list(_weights)
        _last_flow_cap = None if st.session_state.get("f3_cap_on", True) is False else float(
            st.session_state.get("f3_max_pct", 25.0)
        )
        _p_list = apply_last_flow_share_cap(_p_list, _last_flow_cap)

        _flow_parts: list[list[int]] = []
        _flow_retails: list[int] = []
        for _r in _vdf.to_dict("records"):
            fp, fr = split_flows_for_size(
                _r, _qbf_flow, _p_list, growth_pct=_agp_flow
            )
            _flow_parts.append(fp)
            _flow_retails.append(fr)
        for i in range(1, _num_flows + 1):
            _vdf[flow_qty_key(i)] = [
                int(p[i - 1]) if len(p) >= i else 0 for p in _flow_parts
            ]
        _vdf["flow_retail"] = _flow_retails

        _vdf["qty_buy_online"] = [
            compute_size_buys(r, _qbf_flow, growth_pct=_agp_flow)["online"]
            for r in _vdf.to_dict("records")
        ]
        _vdf["qty_buy_retail"] = [
            compute_size_buys(r, _qbf_flow, growth_pct=_agp_flow)["retail"]
            for r in _vdf.to_dict("records")
        ]
        _vdf["qty_buy_offline"] = [
            compute_size_buys(r, _qbf_flow, growth_pct=_agp_flow)["offline"]
            for r in _vdf.to_dict("records")
        ]
        _qbt = pd.to_numeric(_vdf["qty_buy_online"], errors="coerce").fillna(0) + pd.to_numeric(
            _vdf["qty_buy_retail"], errors="coerce"
        ).fillna(0)

        _vdf["qty_buy_total"] = _qbt.round().astype(int)

        _online_total = float(
            sku_channel_qty_buy_totals(vm, _qbf_flow, growth_pct=_agp_flow)["online"]
        )
        _suggested_qty = [int(round(_online_total * p / 100)) for p in _disp_pcts]
        _effective_qty = [int(_vdf[flow_qty_key(i)].sum()) for i in range(1, _num_flows + 1)]

        _split_cols = [2] + [1] * (_num_flows * 2)
        _h = st.columns(_split_cols)
        _h[0].markdown("**Split Type**")
        for i in range(1, _num_flows + 1):
            _h[i].markdown(f"**F{i} %**")
        for i in range(1, _num_flows + 1):
            _h[_num_flows + i].markdown(f"**F{i} Qty**")

        _r1 = st.columns(_split_cols)
        _r1[0].markdown(f"Data-driven *(online: {int(_online_total):,})*")
        for i in range(1, _num_flows + 1):
            _r1[i].markdown(f"{_disp_pcts[i - 1]:.1f}%")
        for i in range(1, _num_flows + 1):
            _r1[_num_flows + i].markdown(f"{_suggested_qty[i - 1]:,}")

        _r2 = st.columns(_split_cols)
        _r2[0].markdown("**Effective**")
        for i in range(1, _num_flows + 1):
            _r2[i].markdown(f"**{_p_list[i - 1]:.1f}%**")
        for i in range(1, _num_flows + 1):
            _r2[_num_flows + i].markdown(f"**{_effective_qty[i - 1]:,}**")

        st.markdown("#### Overview")
        _sum_buy = int(_vdf["qty_buy_total"].sum())
        _sum_buy_on = int(
            pd.to_numeric(_vdf.get("qty_buy_online", 0), errors="coerce").fillna(0).round().sum()
        )
        _sum_buy_re = int(
            pd.to_numeric(_vdf.get("qty_buy_retail", 0), errors="coerce").fillna(0).round().sum()
        )
        _sum_flow_retail = int(
            pd.to_numeric(_vdf.get("flow_retail", 0), errors="coerce").fillna(0).round().sum()
        )
        _inc_off_flow = bool(data.get("include_offline"))
        _sum_buy_off = (
            int(pd.to_numeric(_vdf.get("qty_buy_offline", 0), errors="coerce").fillna(0).round().sum())
            if _inc_off_flow
            else 0
        )

        _cols = st.columns((5 if _inc_off_flow else 4) + _num_flows)
        _cols[0].metric("Total buy", f"{_sum_buy:,}")
        _cols[1].metric("Qty Buy (Online)", f"{_sum_buy_on:,}")
        if _inc_off_flow:
            _cols[2].metric("Qty Buy (Offline)", f"{_sum_buy_off:,}")
            _cols[3].metric("Qty Buy (Retail)", f"{_sum_buy_re:,}")
            _cols[4].metric("Flow Retail", f"{_sum_flow_retail:,}")
            for i in range(1, _num_flows + 1):
                _cols[4 + i].metric(f"Flow {i}", f"{_effective_qty[i - 1]:,}")
        else:
            _cols[2].metric("Qty Buy (Retail)", f"{_sum_buy_re:,}")
            _cols[3].metric("Flow Retail", f"{_sum_flow_retail:,}")
            for i in range(1, _num_flows + 1):
                _cols[3 + i].metric(f"Flow {i}", f"{_effective_qty[i - 1]:,}")

        _variant_labels = dict(_variant_cols)
        for i in range(1, _num_flows + 1):
            _variant_labels[flow_qty_key(i)] = f"F{i}"

        _transpose_skip = frozenset({"sku_size", "sku", "size_text"})
        _sizes_on_cols = st.checkbox(
            "Sizes on columns",
            value=True,
            key="variant_sizes_on_columns",
            help=(
                "When on, **SKU** is the first column and each **size** is its own column (plus **Total**); "
                "metrics are rows. When off, each **SKU — Size** is a row and metrics are columns."
            ),
        )

        _all_cols = [
            c for c, _ in _variant_cols
            if c in _vdf.columns and c not in (_transpose_skip if _sizes_on_cols else frozenset({"sku_size"}))
        ]

        _default_cols = [
            c for c in _default_flows_table_cols(_num_flows, include_offline=_inc_off_flow)
            if c in _vdf.columns
        ]

        if _sizes_on_cols:
            st.caption("Index: Metric (fixed) · Rows configurable below")
            _pick_label = "Rows to show"
        else:
            st.caption(
                f"Index: {_variant_labels.get('sku_size', 'SKU — Size')} (fixed) · Columns configurable below"
            )
            _pick_label = "Columns to show"

        _pick = st.multiselect(
            _pick_label,
            options=_all_cols,
            default=_default_cols,
            format_func=lambda k: _variant_labels.get(k, k),
            key=f"variant_metric_cols__{_num_flows}",
        )
        _show = [c for c in _pick if c in _vdf.columns and c != "sku_size"]

        if _show:
            if _sizes_on_cols:
                _display_df, _ren, _qty_row, _idx_internal, _size_cols = _build_variant_metrics_transposed_df(
                    _vdf,
                    _show,
                    str(data.get("sku") or "—"),
                    _variant_labels,
                )
                _sku_lbl = _variant_labels.get("sku", "SKU")
                _cfg: dict[str, object] = {
                    _sku_lbl: st.column_config.TextColumn(
                        _sku_lbl,
                        help=_metric_col_help.get("sku"),
                        width="small",
                    ),
                    "Total": st.column_config.TextColumn(
                        "Total",
                        help="Sum across sizes for numeric metrics.",
                        width="small",
                    ),
                }
                for _sz in _size_cols:
                    _cfg[_sz] = st.column_config.TextColumn(_sz, width="small")
                _styled = _style_variant_metrics_df(
                    _display_df,
                    None,
                    _ren,
                    has_index=True,
                    transposed=True,
                    qty_row=_qty_row,
                    index_to_internal=_idx_internal,
                    sku_col=_sku_lbl,
                    header_groups=_metric_header_groups,
                )
            else:
                _disp = _vdf[_show].copy()
                for _c in _disp.columns:
                    if _c in VM_METRIC_COL_ROUND2:
                        _disp[_c] = pd.to_numeric(_disp[_c], errors="coerce").round(2)
                    elif _c in VM_METRIC_COL_INT:
                        _disp[_c] = (
                            pd.to_numeric(_disp[_c], errors="coerce")
                            .fillna(0)
                            .round()
                            .astype(int)
                        )

                _total_row: dict[str, object] = {}
                for _c in _show:
                    if _c in ("sku", "size_text", "ean"):
                        _total_row[_c] = "—"
                    elif _c in VM_METRIC_COL_INT:
                        _total_row[_c] = int(
                            pd.to_numeric(_disp[_c], errors="coerce")
                            .fillna(0)
                            .round()
                            .sum()
                        )
                    elif _c in VM_METRIC_COL_ROUND2:
                        _total_row[_c] = round(float(pd.to_numeric(_disp[_c], errors="coerce").fillna(0).sum()), 2)
                    else:
                        _total_row[_c] = "—"

                _ix = _vdf["sku_size"].fillna("—").astype(str)
                _disp.index = _ix
                _out = pd.concat(
                    [_disp, pd.DataFrame([_total_row], index=["TOTAL"])],
                    axis=0,
                )
                _out.index.name = _variant_labels.get("sku_size", "SKU — Size")
                _ren = {c: _variant_labels.get(c, c) for c in _show}
                _display_df = _out.rename(columns=_ren)
                _qty_hdr = (
                    str(_ren["qty_buy_total"]) if "qty_buy_total" in _show else None
                )
                _cfg = {}
                for _c in _show:
                    _lab = str(_ren.get(_c, _c))
                    _col_name = str(_ren[_c])
                    _h = _metric_col_help.get(_c)
                    if _c in VM_METRIC_COL_INT:
                        _cfg[_col_name] = st.column_config.NumberColumn(_lab, format="%d", help=_h)
                    elif _c in VM_METRIC_COL_ROUND2:
                        _cfg[_col_name] = st.column_config.NumberColumn(_lab, format="%.2f", help=_h)
                    elif _c in ("sku", "size_text", "ean"):
                        _cfg[_col_name] = st.column_config.TextColumn(_lab, help=_h)
                _styled = _style_variant_metrics_df(
                    _display_df, _qty_hdr, _ren, has_index=True, header_groups=_metric_header_groups
                )
            with st.container(border=True):
                st.dataframe(
                    _styled,
                    height=min(580, 88 + len(_display_df) * 38),
                    column_config=_cfg or None,
                    **_L_STRETCH_DATAFRAME,
                )
        else:
            st.caption(
                "Select at least one row." if _sizes_on_cols else "Select at least one column."
            )
        st.divider()
        with st.expander("**Formulas & key notes**", expanded=False):
            _st_bulleted_engine_formulas("Qty buy (from API / engine)", data.get("buy_formula"))
            if data.get("margin_floor_qty_sold_rule"):
                _st_bulleted_engine_formulas(
                    "Margin floor (adjusted quantities sold)", data["margin_floor_qty_sold_rule"]
                )
            st.markdown(f"**F1–F{_num_flows} — time buckets & model (from API / engine)**")
            st.markdown("*Time bucket rule*")
            _st_bulleted_engine_list_html(_fs.get("bucket_rule"))
            st.markdown(f"*F1–F{_num_flows} model & suggested %*")
            _st_bulleted_engine_list_html(_fs.get("formula"))
            st.markdown(
                f"""
**Table**
- One line per **size**: **total buy** = **online** + **retail**; **F1–F{_num_flows}** split **online** only; **F1** + **M3+ retail (adj.)**; **flow retail** = M1–2 (adj.); use **Qty buy total** for all-channel sum (when the column is on).

**Weights & cap**
- We **rescale** F1..F{_num_flows} to **100%**, then apply **Limit Last Flow** / **by %** from **Parameters** in the sidebar. Excess on the last flow (after the cap) goes to earlier flows **in proportion** to their shares. Counts are **integers**; a **later-flow → F1** nudge keeps F1 from being zero. Up to **1** **M3+ (adj.)** unit per size can move to **M1–2 (flow retail)**; remaining M3+ (adj.) stays in **F1**.

**Retail windows (calendar days)**
- **M1–2** = first **60** from launch; **M3+** = after. **Launch** = data **first on-sale** day, or **range start** if missing — only days **in your range** count.

**Colours (header / body styling)**
- **Blue** ≈ online & flows, **green** ≈ retail, **grey** ≈ totals. **Qty buy total** and the **TOTAL** row are highlighted for the eye.
                """.strip()
            )
    else:
        st.caption("No variant metrics returned.")
    
    _fr12 = data.get("flow_retail_m12_by_shop") or []
    if _fr12:
        st.divider()
        st.markdown("#### Flow retail by shop")
        st.caption(
            "**M1–2 (adj.)** units by **shop** and size — same window and margin rule as the **Flow retail** column. "
            "F1–F3 above are for **online** buy only; this is **retail** spread."
        )
        st.dataframe(
            pd.DataFrame(_fr12),
            hide_index=True,
            **_L_STRETCH_DATAFRAME,
        )
    
    with st.expander("Raw tables (debug)"):
        st.write("Sales", pd.DataFrame(data["sales"]))
        st.write("Stock", pd.DataFrame(data["stock"]))
        st.write("Purchase lines (INBOUND raw)", pd.DataFrame(data.get("purchase_lines_raw") or []))
        st.write("Purchase timeseries (aligned to overview x)", pd.DataFrame(data.get("purchase_timeseries") or []))
        st.write("Retail shops (per shop / mapped warehouses)", pd.DataFrame(data.get("retail_shops") or []))
with st.sidebar:
    st.header("Parameters")
    if "sidebar_sku" not in st.session_state:
        st.session_state["sidebar_sku"] = "ARC01"
    sku = str(st.text_input("SKU", key="sidebar_sku") or "").strip()
    today = AS_OF
    col_a, col_b = st.columns(2)
    with col_a:
        d_from = st.date_input("From", value=today - timedelta(days=364))
    with col_b:
        d_to = st.date_input("To", value=today)
    include_offline = st.checkbox(
        "Include OFFLINE Sales",
        value=False,
        key="sidebar_include_offline",
        help="Add the OFFLINE shop channel (Channel = 'OFFLINE'). No intercompany sales "
        "No stock, purchase, missed sales, or qty sold (adj.) for offline.",
    )
    missed_x = st.slider("Missed sales × (x)", 0.0, 5.0, 1.0, 0.05)
    st.number_input(
        "Artificial growth %",
        min_value=-100.0,
        max_value=1000.0,
        value=0.0,
        step=0.1,
        key="sidebar_artificial_growth_pct",
        help="Uniform %% applied to **qty buy** (per size; retail shop lines follow Flow Retail weights). Integers after rounding. 0 = off.",
    )
    col_roll, col_mrg = st.columns(2)
    with col_roll:
        rolling_days = st.number_input(
            "Rolling days",
            1,
            365,
            28,
            help="Rolling window (days) for missed-sales velocity.",
        )
    with col_mrg:
        margin_missed_threshold_pct = st.number_input(
            "Margin floor %",
            min_value=0.0,
            max_value=100.0,
            value=40.0,
            step=0.5,
            help="Weekly margin % floor for missed sales: per-size missed counts only in weeks at or above this level; "
            "no-sales weeks inherit the last week that had sales (if that week was above the floor).",
        )
    if "sidebar_num_flows" not in st.session_state:
        st.session_state["sidebar_num_flows"] = FLOW_COUNT_DEFAULT
    st.slider(
        "Number of flows",
        min_value=FLOW_COUNT_MIN,
        max_value=FLOW_COUNT_MAX,
        step=1,
        key="sidebar_num_flows",
        on_change=_request_flows_reload,
        help=(
            f"Online receiving flows F1..F{FLOW_COUNT_MAX} (time buckets + split). "
            f"Changing this reloads the product automatically when a SKU is set."
        ),
    )
    _nf_sidebar = clamp_num_flows(int(st.session_state.get("sidebar_num_flows") or FLOW_COUNT_DEFAULT))
    col_f3_on, col_f3_max = st.columns(2)
    with col_f3_on:
        st.checkbox(
            "Limit Last Flow",
            value=True,
            key="f3_cap_on",
            help=(
                "If the effective **last flow** share exceeds **by %**, excess moves to "
                "earlier flows in proportion. Uncheck to disable."
            ),
        )
    with col_f3_max:
        st.number_input(
            "by %",
            min_value=0.0,
            max_value=100.0,
            value=25.0,
            step=0.5,
            key="f3_max_pct",
            help="Cap applies to the last flow after F1..Fn weights are scaled to 100% (Flows by Size split).",
            disabled=not bool(st.session_state.get("f3_cap_on", True)),
        )
    load_product = st.button("Load product", type="primary", **_L_STRETCH_BUTTON)

_reload_flows = bool(st.session_state.pop("_reload_flows_pending", False))
_loading_product = bool((load_product and sku) or (_reload_flows and sku))

if load_product and not sku:
    st.warning("Enter a SKU in the sidebar, then click **Load product**.")

if _loading_product:
    _grain_opts = list(GRAIN_LABELS.keys())
    grain_key_load = st.session_state.get(f"ov_grain__{sku}", _grain_opts[0])
    if grain_key_load not in GRAIN_LABELS:
        grain_key_load = _grain_opts[0]
    shop_load = st.session_state.get(f"ov_shop__{sku}", "online")
    _shop_load_opts = ("online", "retail", "offline") if include_offline else ("online", "retail")
    if shop_load not in _shop_load_opts:
        shop_load = "online"
    try:
        with _loading_overlay():
            _dash_log(
                f"load start sku={sku!r} grain={grain_key_load!r} shop={shop_load!r} "
                f"flows={_nf_sidebar} range={d_from}->{d_to} auto={_reload_flows}"
            )
            data = build_series(
                sku,
                Grain(grain_key_load),
                d_from,
                d_to,
                missed_x,
                int(rolling_days),
                shop_group=shop_load,
                margin_missed_threshold_pct=margin_missed_threshold_pct,
                artificial_growth_pct=float(st.session_state.get("sidebar_artificial_growth_pct") or 0.0),
                num_flows=_nf_sidebar,
                include_offline=bool(include_offline),
                json_safe=True,
            )
            st.session_state["data"] = data
            st.session_state["sku"] = sku
            _dash_log(
                f"load ok sku={str(data.get('sku') or sku)!r} variant_rows={len(data.get('variant_metrics') or [])}"
            )
    except LookupError as e:
        _dash_log(f"load fail sku={sku!r} err={e!r}")
        st.error(str(e))
        st.session_state.pop("data", None)
    except ValueError as e:
        _dash_log(f"load fail sku={sku!r} err={e!r}")
        st.error(str(e))
    except Exception as e:  # noqa: BLE001
        _dash_log(f"load fail sku={sku!r} err={e!r}")
        st.error(str(e))
        st.session_state.pop("data", None)

data = st.session_state.get("data")
_batch_ref = data
if _batch_ref:
    _grain_batch = Grain(str(_batch_ref.get("grain") or "daily"))
    _shop_batch = str(_batch_ref.get("shop_group") or "online").lower().strip()
    if _shop_batch not in ("online", "retail", "offline"):
        _shop_batch = "online"
else:
    _grain_batch = Grain.daily
    _shop_batch = "online"

if "main_view_tab" not in st.session_state:
    st.session_state["main_view_tab"] = _MAIN_TAB_PRODUCT

_main_view = st.radio(
    "View",
    [_MAIN_TAB_PRODUCT, _MAIN_TAB_MULTI, _MAIN_TAB_PAIRS],
    horizontal=True,
    key="main_view_tab",
    label_visibility="collapsed",
)

if _main_view == _MAIN_TAB_PRODUCT:
    if not data:
        st.info(
            "Enter a SKU in the sidebar and click **Load product** to see charts, metrics, "
            "and the product block here."
        )
    else:
        render_product_tab(data)
elif _main_view == _MAIN_TAB_MULTI:
    _render_multi_sku_batch_tab(
        _grain_batch,
        d_from,
        d_to,
        missed_x,
        int(rolling_days),
        margin_missed_threshold_pct,
        _shop_batch,
        float(st.session_state.get("sidebar_artificial_growth_pct") or 0.0),
        _nf_sidebar,
    )
else:
    _loaded_sku = str((data or {}).get("sku") or st.session_state.get("sku") or "").strip()
    _render_product_pairs_tab(_loaded_sku, data)
