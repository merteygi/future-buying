import pandas as pd
from app.db import catalogue, image_uri
from .name_cleaning import clean_product_name


def load_products_cache():
    data = pd.DataFrame(catalogue())
    data["pair_group"] = clean_product_name(data["name"])
    data["image_url"] = data.image_id.map(
        lambda n: image_uri(int(n)) if pd.notna(n) else None
    )
    return data


def _norm_sku(sku: object) -> str:
    return str(sku or "").strip().upper()


def pairs_for_sku(
    products_df: pd.DataFrame, sku: str
) -> tuple[pd.DataFrame, str | None]:
    """
    Return all rows sharing ``pair_group`` with ``sku``.

    Returns ``(pairs_df, message)`` where message is set when lookup fails or group is empty.
    """
    if products_df is None or products_df.empty:
        return pd.DataFrame(), "Product pairs cache is empty."
    sku_key = _norm_sku(sku)
    if not sku_key:
        return pd.DataFrame(), "No SKU — load a product first."
    hits = products_df[products_df["sku"].str.upper() == sku_key]
    if hits.empty:
        return pd.DataFrame(), f"SKU {sku!r} not found in product pairs cache."
    pair_group = str(hits.iloc[0].get("pair_group") or "").strip()
    if not pair_group:
        return (
            hits.copy(),
            "Pair group is empty for this product (name may be color-only).",
        )
    pairs = products_df[products_df["pair_group"] == pair_group].copy()
    return pairs, None
