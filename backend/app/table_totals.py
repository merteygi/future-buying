"""Small dataframe total-row helpers shared by dashboard tables."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import pandas as pd


def append_total_row(
    df: pd.DataFrame,
    *,
    label_col: str,
    sum_cols: Iterable[str],
    ratio_specs: Mapping[str, tuple[str, str]] | None = None,
    preserve_if_uniform_cols: Iterable[str] = (),
    overrides: Mapping[str, Any] | None = None,
    label: str = "Total",
) -> pd.DataFrame:
    """
    Append one total row without averaging ratio columns.

    ``ratio_specs`` maps a displayed ratio column to hidden numerator/denominator
    columns. The total ratio is ``100 * sum(numerator) / sum(denominator)``.
    Columns in ``preserve_if_uniform_cols`` keep their value only when all
    non-null rows agree; otherwise the total cell is left blank.
    """
    if df.empty:
        return df.copy()

    total: dict[str, Any] = {str(c): None for c in df.columns}
    if label_col in total:
        total[label_col] = label

    for col in sum_cols:
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        if values.notna().any():
            total[col] = values.sum()

    for out_col, (num_col, den_col) in (ratio_specs or {}).items():
        if out_col not in df.columns or num_col not in df.columns or den_col not in df.columns:
            continue
        nums = pd.to_numeric(df[num_col], errors="coerce")
        dens = pd.to_numeric(df[den_col], errors="coerce")
        num = float(nums.sum()) if nums.notna().any() else 0.0
        den = float(dens.sum()) if dens.notna().any() else 0.0
        total[out_col] = round(100.0 * num / den, 2) if abs(den) > 1e-12 else None

    for col in preserve_if_uniform_cols:
        if col not in df.columns:
            continue
        vals = [v for v in df[col].tolist() if not pd.isna(v)]
        if vals and all(v == vals[0] for v in vals[1:]):
            total[col] = vals[0]

    for col, value in (overrides or {}).items():
        if col in total:
            total[col] = value

    records = df.to_dict(orient="records")
    records.append(total)
    return pd.DataFrame.from_records(records, columns=df.columns)



def build_at_a_glance_total_row(channel_rows: Sequence[Mapping[str, Any]]) -> dict[str, object]:
    """Build the Product detail *At a glance* Total row from the visible channel rows.

    Integer quantity metrics intentionally sum the already-rounded values used by
    the channel rows. This guarantees that what users can add on screen reconciles
    exactly to Total. Ratio metrics are never averaged: Margin % is recomputed from
    summed margin / turnover, T/O:T/P from summed turnover / purchased, and Avg PH
    is weighted by displayed received quantity.
    """

    rows = list(channel_rows)

    def _numeric_values(key: str) -> list[float]:
        values: list[float] = []
        for row in rows:
            value = row.get(key)
            if value is None or value is pd.NA:
                continue
            try:
                if pd.isna(value):
                    continue
            except (TypeError, ValueError):
                pass
            try:
                values.append(float(value))
            except (TypeError, ValueError):
                continue
        return values

    def _sum_int(key: str) -> int:
        # Channel rows already contain the rounded integer shown in the table.
        return int(sum(int(v) for v in _numeric_values(key)))

    def _sum_float(key: str) -> float:
        return float(sum(_numeric_values(key)))

    turnover = _sum_float("Turnover")
    margin = _sum_float("Margin (€)")
    purchased = _sum_float("Total Purchased (Fair) (€)")
    received = _sum_int("Received Qty")

    avg_ph_num = 0.0
    if received > 0:
        for row in rows:
            try:
                qty = int(float(row.get("Received Qty") or 0))
                price = float(row.get("Avg PH (€)") or 0)
            except (TypeError, ValueError):
                continue
            avg_ph_num += price * qty

    return {
        "Channel": "Total",
        "Qty sold": _sum_int("Qty sold"),
        "Qty sold (adj.)": _sum_int("Qty sold (adj.)"),
        "Qty Missed (est.)": _sum_int("Qty Missed (est.)"),
        "Growth %": float("nan"),
        "Qty Buy": _sum_int("Qty Buy"),
        "Qty in bundle": _sum_int("Qty in bundle"),
        "Turnover": turnover,
        "Margin (€)": margin,
        "Margin %": (100.0 * margin / turnover) if turnover else 0.0,
        "Received Qty": received,
        "Total Purchased (Fair) (€)": purchased,
        "T/O : T/P": (turnover / purchased) if purchased > 0 else float("nan"),
        "Qty to Receive (Total)": _sum_int("Qty to Receive (Total)"),
        "Avg PH (€)": (avg_ph_num / received) if received > 0 else 0.0,
        "Stock qty": _sum_int("Stock qty"),
        "Stock value (€)": _sum_float("Stock value (€)"),
    }


def split_trailing_total_row(
    df: pd.DataFrame,
    *,
    label_col: str,
    label: str = "Total",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split only a generated trailing Total row from a dataframe.

    A data row whose label happens to be ``Total`` is left untouched unless it is
    the final row. This is used to render the Total as a fixed footer below a
    scrollable table without changing the underlying dataframe/export data.
    """
    if df.empty or label_col not in df.columns:
        return df.copy(), df.iloc[0:0].copy()
    if str(df.iloc[-1][label_col]).strip() != str(label).strip():
        return df.copy(), df.iloc[0:0].copy()
    return df.iloc[:-1].copy(), df.iloc[[-1]].copy()
