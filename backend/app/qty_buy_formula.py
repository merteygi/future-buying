"""Configurable Qty Buy formulas (client-side from ``variant_metrics``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.analytics import split_flow_qty_for_variant_n
from app.service import _int_largest_remainder_alloc


@dataclass
class QtyBuyFormulaConfig:
    online_sold: bool = False
    online_adj: bool = True
    online_missed: bool = True
    online_m3: bool = True
    retail_sold: bool = False
    retail_adj: bool = False
    retail_m12: bool = True
    retail_m3: bool = False
    offline_sold: bool = True

    def to_dict(self) -> dict[str, bool]:
        return {
            "online_sold": self.online_sold,
            "online_adj": self.online_adj,
            "online_missed": self.online_missed,
            "online_m3": self.online_m3,
            "retail_sold": self.retail_sold,
            "retail_adj": self.retail_adj,
            "retail_m12": self.retail_m12,
            "retail_m3": self.retail_m3,
            "offline_sold": self.offline_sold,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> QtyBuyFormulaConfig:
        if not d:
            return default_qty_buy_formula()
        base = default_qty_buy_formula()
        kw = {k: bool(d.get(k, getattr(base, k))) for k in base.to_dict()}
        return normalize_qty_buy_formula(QtyBuyFormulaConfig(**kw))


def default_qty_buy_formula() -> QtyBuyFormulaConfig:
    return QtyBuyFormulaConfig()


def normalize_qty_buy_formula(cfg: QtyBuyFormulaConfig) -> QtyBuyFormulaConfig:
    """Enforce mutual exclusivity: online sold xor adj; retail aggregate xor split."""
    c = QtyBuyFormulaConfig(**cfg.to_dict())
    if c.online_sold and c.online_adj:
        c.online_adj = False
    if not c.online_sold and not c.online_adj:
        c.online_adj = True

    retail_agg = c.retail_sold or c.retail_adj
    retail_split = c.retail_m12 or c.retail_m3
    if retail_agg and retail_split:
        if c.retail_sold or c.retail_adj:
            c.retail_m12 = False
            c.retail_m3 = False
        else:
            c.retail_sold = False
            c.retail_adj = False
    if c.retail_sold and c.retail_adj:
        c.retail_adj = False
    if not retail_agg and not retail_split:
        c.retail_m12 = True
    return c


def formula_overlap_warnings(cfg: QtyBuyFormulaConfig) -> list[str]:
    warnings: list[str] = []
    if cfg.online_m3 and cfg.retail_m3:
        warnings.append(
            "Retail M3+ (adj.) is enabled on **both** Online and Retail split — totals may double-count."
        )
    if cfg.retail_adj and cfg.retail_m3:
        warnings.append(
            "Full **Retail Adj.** with **Retail M3+ (adj.)** in split may overlap — check totals."
        )
    if not cfg.online_adj and not cfg.online_sold and (cfg.online_missed or cfg.online_m3):
        warnings.append("Online formula has Missed and/or Retail M3+ but no Online Sold/Adj. quantity term.")
    return warnings


def formula_preview_parts(cfg: QtyBuyFormulaConfig) -> tuple[str, str, str]:
    on: list[str] = []
    if cfg.online_sold:
        on.append("Exact qty")
    elif cfg.online_adj:
        on.append("Adj. qty")
    if cfg.online_missed:
        on.append("Missed")
    if cfg.online_m3:
        on.append("Retail M3+")
    re: list[str] = []
    if cfg.retail_sold:
        re.append("Exact qty")
    elif cfg.retail_adj:
        re.append("Adj. qty")
    if cfg.retail_m12:
        re.append("Retail M1–2")
    if cfg.retail_m3:
        re.append("Retail M3+")
    off = ["Exact qty"] if cfg.offline_sold else ["—"]
    return (
        " + ".join(on) if on else "—",
        " + ".join(re) if re else "—",
        " + ".join(off) if cfg.offline_sold else "—",
    )


_PRE_GROWTH_KEYS = {
    "qty_retail_sold_m1_2_adj",
    "qty_retail_sold_m3_plus_adj",
}


def _vm_int(vm: dict[str, Any] | None, key: str) -> int:
    row = vm or {}
    # build_series historically mutates the two Retail split metrics when artificial
    # growth is requested.  New payloads keep an explicit pre-growth copy so formula
    # calculations can apply growth exactly once while preserving backwards compatibility.
    source_key = (
        f"{key}_pre_growth"
        if key in _PRE_GROWTH_KEYS and f"{key}_pre_growth" in row
        else key
    )
    return int(round(float(row.get(source_key) or 0.0)))


def _grow_qty(q: int, growth_pct: float) -> int:
    g = float(growth_pct or 0.0)
    if abs(g) < 1e-12 or q <= 0:
        return max(0, int(q))
    return max(0, int(round(q * (1.0 + g / 100.0))))


def compute_size_buys_raw(
    vm: dict[str, Any] | None, cfg: QtyBuyFormulaConfig
) -> dict[str, int]:
    """Per-size channel buys before artificial growth (integers per metric)."""
    c = normalize_qty_buy_formula(cfg)
    online = 0
    if c.online_sold:
        online += _vm_int(vm, "qty_sold_online")
    elif c.online_adj:
        online += _vm_int(vm, "qty_sold_online_adjusted")
    if c.online_missed:
        online += _vm_int(vm, "missed_qty_est")
    m3_f1 = _vm_int(vm, "qty_retail_sold_m3_plus_adj") if c.online_m3 else 0
    if c.online_m3:
        online += m3_f1

    retail = 0
    if c.retail_sold:
        retail += _vm_int(vm, "qty_sold_retail")
    elif c.retail_adj:
        retail += _vm_int(vm, "qty_sold_retail_adjusted")
    if c.retail_m12:
        retail += _vm_int(vm, "qty_retail_sold_m1_2_adj")
    if c.retail_m3:
        retail += _vm_int(vm, "qty_retail_sold_m3_plus_adj")

    offline = _vm_int(vm, "qty_sold_offline") if c.offline_sold else 0

    online_core = online - m3_f1 if c.online_m3 else online

    return {
        "online": max(0, online),
        "retail": max(0, retail),
        "offline": max(0, offline),
        "online_core": max(0, online_core),
        "m3_f1": max(0, m3_f1),
        "flow_retail": max(0, retail),
    }


def compute_size_buys(
    vm: dict[str, Any] | None,
    cfg: QtyBuyFormulaConfig,
    *,
    growth_pct: float = 0.0,
) -> dict[str, int]:
    raw = compute_size_buys_raw(vm, cfg)
    online = _grow_qty(raw["online"], growth_pct)
    retail = _grow_qty(raw["retail"], growth_pct)
    offline = _grow_qty(raw["offline"], growth_pct)

    # Grow the Online target once, then split that *integer target* back between
    # online-core and Retail M3+ using their pre-growth proportions.  Growing the
    # two components independently can round both upward (e.g. 1+1 at +50% -> 2+2)
    # even though the grown Online target is 3.  Largest remainder guarantees:
    # online_core + m3_f1 == online for every size.
    online_core, m3_f1 = _int_largest_remainder_alloc(
        online, [raw["online_core"], raw["m3_f1"]]
    )

    return {
        "online": online,
        "retail": retail,
        "offline": offline,
        "online_core": int(online_core),
        "m3_f1": int(m3_f1),
        "flow_retail": retail,
    }


def compute_channel_accs(
    vms: list[dict[str, Any]] | None,
    cfg: QtyBuyFormulaConfig,
    *,
    growth_pct: float = 0.0,
) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    """Per-size_text accumulators for Online / Offline / Retail channel rows."""
    on_acc: dict[str, int] = {}
    off_acc: dict[str, int] = {}
    re_acc: dict[str, int] = {}
    for vm in vms or []:
        sz = str((vm or {}).get("size_text") or "—").strip() or "—"
        buys = compute_size_buys(vm, cfg, growth_pct=growth_pct)
        if buys["online"]:
            on_acc[sz] = on_acc.get(sz, 0) + buys["online"]
        if buys["offline"]:
            off_acc[sz] = off_acc.get(sz, 0) + buys["offline"]
        if buys["retail"]:
            re_acc[sz] = re_acc.get(sz, 0) + buys["retail"]
    return on_acc, off_acc, re_acc


def sku_formula_component_totals(
    vms: list[dict[str, Any]] | None,
    cfg: QtyBuyFormulaConfig,
) -> dict[str, int]:
    """Sum of per-size ``int(round(...))`` for each formula term (pre-growth)."""
    c = normalize_qty_buy_formula(cfg)
    out = {
        "online_adj": 0,
        "online_sold": 0,
        "online_missed": 0,
        "online_m3": 0,
        "retail_sold": 0,
        "retail_adj": 0,
        "retail_m12": 0,
        "retail_m3": 0,
        "offline_sold": 0,
    }
    for vm in vms or []:
        if c.online_adj:
            out["online_adj"] += _vm_int(vm, "qty_sold_online_adjusted")
        if c.online_sold:
            out["online_sold"] += _vm_int(vm, "qty_sold_online")
        if c.online_missed:
            out["online_missed"] += _vm_int(vm, "missed_qty_est")
        if c.online_m3:
            out["online_m3"] += _vm_int(vm, "qty_retail_sold_m3_plus_adj")
        if c.retail_sold:
            out["retail_sold"] += _vm_int(vm, "qty_sold_retail")
        if c.retail_adj:
            out["retail_adj"] += _vm_int(vm, "qty_sold_retail_adjusted")
        if c.retail_m12:
            out["retail_m12"] += _vm_int(vm, "qty_retail_sold_m1_2_adj")
        if c.retail_m3:
            out["retail_m3"] += _vm_int(vm, "qty_retail_sold_m3_plus_adj")
        if c.offline_sold:
            out["offline_sold"] += _vm_int(vm, "qty_sold_offline")
    return out


def online_buy_breakdown_text(
    comps: dict[str, int],
    cfg: QtyBuyFormulaConfig,
    *,
    total: int,
    growth_pct: float = 0.0,
) -> str:
    """Human-readable Online Qty Buy formula without implying false growth arithmetic."""
    c = normalize_qty_buy_formula(cfg)
    parts: list[str] = []
    if c.online_adj:
        parts.append(f"Online adj. {comps.get('online_adj', 0):,}")
    elif c.online_sold:
        parts.append(f"Online sold {comps.get('online_sold', 0):,}")
    if c.online_missed:
        parts.append(f"Missed {comps.get('online_missed', 0):,}")
    if c.online_m3:
        parts.append(f"Retail M3+ adj. {comps.get('online_m3', 0):,}")
    if not parts:
        return f"Qty Buy {total:,}"
    g = float(growth_pct or 0.0)
    if abs(g) > 1e-12:
        return (
            f"Qty Buy {total:,} after {g:+.2f}% growth applied per size · "
            "pre-growth formula components: " + " + ".join(parts)
        )
    return f"Qty Buy {total:,} = " + " + ".join(parts)


def sku_channel_qty_buy_totals(
    vms: list[dict[str, Any]] | None,
    cfg: QtyBuyFormulaConfig,
    *,
    growth_pct: float = 0.0,
) -> dict[str, int]:
    on = off = re = 0
    for vm in vms or []:
        b = compute_size_buys(vm, cfg, growth_pct=growth_pct)
        on += b["online"]
        off += b["offline"]
        re += b["retail"]
    return {"online": on, "retail": re, "offline": off, "total": on + re + off}


def split_flows_for_size(
    vm: dict[str, Any] | None,
    cfg: QtyBuyFormulaConfig,
    flow_pcts: list[float],
    *,
    growth_pct: float = 0.0,
) -> tuple[list[int], int]:
    """F1..Fn integer list and Flow retail for one size."""
    buys = compute_size_buys(vm, cfg, growth_pct=growth_pct)
    nf = len(flow_pcts)
    if nf <= 0:
        return [], buys["flow_retail"]
    parts = split_flow_qty_for_variant_n(
        float(buys["online_core"]),
        float(buys["m3_f1"]),
        flow_pcts,
    )
    while len(parts) < nf:
        parts.append(0)
    return [int(parts[i]) for i in range(nf)], int(buys["flow_retail"])


def retail_qty_by_shop_size_map(
    vms: list[dict[str, Any]] | None,
    flow_retail_m12_by_shop: list[dict[str, Any]] | None,
    cfg: QtyBuyFormulaConfig,
    *,
    growth_pct: float = 0.0,
) -> dict[tuple[str, str], dict[str, int]]:
    """
    Allocate each size's Retail buy to real shops using formula-matching weights.

    * Retail Exact -> each shop's exact Retail sales for the size.
    * Retail Adjusted -> each shop's adjusted Retail sales for the size.
    * Split M1-2 -> M1-2 Flow Retail; when that flow is absent (for example a
      M3+ -> M1-2 reallocated unit), fall back to the stores' M3+ adjusted sales.
    * Split M3+ -> stores' M3+ adjusted sales.

    The allocation always reconciles to ``compute_size_buys(...)["retail"]``.
    If a positive target has no usable real-shop weights, it is kept in an explicit
    **Unallocated (no shop weights)** bucket rather than silently disappearing or
    being assigned to a fabricated store.
    """
    c = normalize_qty_buy_formula(cfg)

    # Per-size, per-shop weights returned by analytics.  New fields are optional
    # so older cached rows still work for M1-2 allocations.
    weights: dict[str, dict[tuple[int, str, str], float]] = {
        "m12": {},
        "m3": {},
        "exact": {},
        "adjusted": {},
    }
    for r in flow_retail_m12_by_shop or []:
        try:
            sid = int(r["simp_id"])
        except (TypeError, KeyError, ValueError):
            continue
        sc = str(r.get("shop_code") or "")
        sn = str(r.get("shop_name") or "—")
        k = (sid, sc, sn)
        vals = {
            "m12": r.get("flow_retail_m12_adj"),
            "m3": r.get("retail_m3_plus_adj"),
            "exact": r.get("retail_qty_sold"),
            "adjusted": r.get("retail_qty_sold_adjusted"),
        }
        for kind, val in vals.items():
            weights[kind][k] = weights[kind].get(k, 0.0) + max(0.0, float(val or 0.0))

    def _pairs_for_sid(sid: int, kind: str) -> list[tuple[str, str, float]]:
        return [
            (sc, sn, wv)
            for (sidd, sc, sn), wv in weights[kind].items()
            if sidd == sid and wv > 1e-12
        ]

    def _allocate_component(
        out: dict[tuple[str, str], dict[str, int]],
        *,
        sid: int,
        size_text: str,
        qty: int,
        primary_kind: str,
        fallback_kind: str | None = None,
    ) -> None:
        if qty <= 0:
            return
        pairs = _pairs_for_sid(sid, primary_kind)
        if not pairs and fallback_kind:
            pairs = _pairs_for_sid(sid, fallback_kind)
        if not pairs:
            # Keep table/channel totals reconciled without pretending this belongs
            # to a real shop.  The UI labels this bucket explicitly as unallocated.
            k = ("", "Unallocated (no shop weights)")
            out.setdefault(k, {})
            out[k][size_text] = out[k].get(size_text, 0) + int(qty)
            return
        alloc = _int_largest_remainder_alloc(qty, [p[2] for p in pairs])
        for (sc, sn, _w), ai in zip(pairs, alloc):
            if int(ai) <= 0:
                continue
            k = (sc, sn)
            out.setdefault(k, {})
            out[k][size_text] = out[k].get(size_text, 0) + int(ai)

    out: dict[tuple[str, str], dict[str, int]] = {}
    for vm in vms or []:
        try:
            sid = int(vm.get("simp_id"))  # type: ignore[arg-type]
        except (TypeError, KeyError, ValueError):
            continue
        stx = str((vm or {}).get("size_text") or "—").strip() or "—"
        target = compute_size_buys(vm, c, growth_pct=growth_pct)["retail"]
        if target <= 0:
            continue

        if c.retail_sold:
            _allocate_component(
                out, sid=sid, size_text=stx, qty=target, primary_kind="exact", fallback_kind="m3"
            )
            continue
        if c.retail_adj:
            _allocate_component(
                out, sid=sid, size_text=stx, qty=target, primary_kind="adjusted", fallback_kind="m3"
            )
            continue

        # Split mode.  Preserve the existing per-size grown Retail total, then
        # divide that total between enabled M1-2 / M3+ terms by their raw integer
        # contributions so rounding/growth cannot change the SKU/size total.
        m12_raw = _vm_int(vm, "qty_retail_sold_m1_2_adj") if c.retail_m12 else 0
        m3_raw = _vm_int(vm, "qty_retail_sold_m3_plus_adj") if c.retail_m3 else 0
        if c.retail_m12 and c.retail_m3:
            m12_q, m3_q = _int_largest_remainder_alloc(target, [m12_raw, m3_raw])
        elif c.retail_m12:
            m12_q, m3_q = target, 0
        elif c.retail_m3:
            m12_q, m3_q = 0, target
        else:
            m12_q = m3_q = 0

        _allocate_component(
            out,
            sid=sid,
            size_text=stx,
            qty=int(m12_q),
            primary_kind="m12",
            fallback_kind="m3",
        )
        _allocate_component(
            out,
            sid=sid,
            size_text=stx,
            qty=int(m3_q),
            primary_kind="m3",
            fallback_kind="m12",
        )
    return out


def flow_caption_lines(cfg: QtyBuyFormulaConfig, num_flows: int) -> list[str]:
    """Dynamic Flow-by-size caption lines from the active formula."""
    c = normalize_qty_buy_formula(cfg)
    on_core: list[str] = []
    if c.online_sold:
        on_core.append("Online Sold")
    elif c.online_adj:
        on_core.append("Online Adj.")
    if c.online_missed:
        on_core.append("Missed")
    core_s = " + ".join(on_core) if on_core else "—"
    m3_s = "Retail M3+ (Adj.)" if c.online_m3 else None
    lines = [
        f"Flow 1 (F1) = split({core_s}) + {m3_s}" if m3_s else f"Flow 1 (F1) = split({core_s})",
    ]
    for i in range(2, num_flows + 1):
        lines.append(f"Flow {i} (F{i}) = split({core_s})")
    re_parts: list[str] = []
    if c.retail_sold:
        re_parts.append("Retail Sold")
    elif c.retail_adj:
        re_parts.append("Retail Adj.")
    if c.retail_m12:
        re_parts.append("Retail M1–2 (Adj.)")
    if c.retail_m3:
        re_parts.append("Retail M3+ (Adj.)")
    lines.append(f"Flow Retail = {' + '.join(re_parts) if re_parts else '—'}")
    return lines
