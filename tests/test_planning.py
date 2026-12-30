import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from fastapi.testclient import TestClient
from app.main import app
from app.service import build_series, resolve_product
from app.analytics import (
    Grain,
    margin_floor_qty_sold_multiplier,
    retail_m3_reallocate_to_flow_retail_m12,
    split_flow_qty_for_variant_n,
)
from app.qty_buy_formula import (
    compute_channel_accs,
    compute_size_buys,
    default_qty_buy_formula,
)
from app.product_pairs.cache import load_products_cache, pairs_for_sku


class Planning(unittest.TestCase):
    def metrics(self, sku, **kwargs):
        return build_series(sku, Grain.daily, None, None, 1, 28, **kwargs)[
            "variant_metrics"
        ]

    def test_readme_stockout(self):
        day = build_series("ARC01", Grain.daily, None, None, 1, 28)[
            "missed_sales_daily"
        ][70]
        self.assertEqual((day["d"], day["stock_qty"]), ("2026-03-12", 70))
        sizes = {r["size"]: r["missed_est"] for r in day["missed_by_size"]}
        self.assertAlmostEqual(sizes["42"], 10 / 28, places=4)
        self.assertAlmostEqual(sizes["43"], 12 / 28, places=4)
        self.assertAlmostEqual(day["missed_units_est"], 22 / 28, places=4)

    def test_readme_markdown(self):
        data = build_series("ARC02", Grain.daily, None, None, 1, 28)
        days = [
            d for d in data["missed_sales_daily"] if d["week_start"] == "2026-06-15"
        ]
        self.assertEqual(sum(d["qty_sold"] for d in days), 9)
        self.assertEqual(sum(d["qty_sold_adjusted"] for d in days), 4.5)
        self.assertFalse(any(d["missed_sales_included"] for d in days))

    def test_examples(self):
        for sku, sold, buy in [("ARC01", 1079, 1103), ("ARC02", 1334, 858)]:
            v = self.metrics(sku)
            self.assertEqual(
                sum(r["qty_sold_online"] + r["qty_sold_retail"] for r in v), sold
            )
            channels = compute_channel_accs(v, default_qty_buy_formula())
            self.assertEqual(sum(sum(c.values()) for c in channels), buy)

    def test_size_42(self):
        r = self.metrics("ARC01")[3]
        self.assertEqual(r["size_text"], "42")
        self.assertAlmostEqual(r["missed_qty_est"], 10.5357, places=3)
        for growth in [0, 5, 50, -10]:
            q = compute_size_buys(r, default_qty_buy_formula(), growth_pct=growth)
            self.assertEqual(q["online"], q["online_core"] + q["m3_f1"])
            if not growth:
                self.assertEqual((q["online"], q["retail"]), (208, 17))

    def test_margin(self):
        for margin, weight in [(10, 0), (20, 0.5), (40, 1), (50, 1)]:
            self.assertEqual(margin_floor_qty_sold_multiplier(margin, 40), weight)

    def test_flow_conservation(self):
        self.assertEqual(retail_m3_reallocate_to_flow_retail_m12(16, 78), (17, 77, 1))
        for n in range(1, 7):
            parts = split_flow_qty_for_variant_n(131, 77, [100 / n] * n)
            self.assertEqual(sum(parts), 208)
            self.assertGreaterEqual(parts[0], 78)

    def test_pairs(self):
        frame = load_products_cache()
        self.assertEqual(frame.pair_group.nunique(), 15)
        self.assertEqual(len(pairs_for_sku(frame, "arc01")[0]), 4)

    def test_parallel_lookup(self):
        codes = [f"ARC{i:02}" for i in range(1, 61)] * 4
        with ThreadPoolExecutor(6) as pool:
            self.assertEqual(
                [x[0]["sku"] for x in pool.map(resolve_product, codes)], codes
            )

    def test_api(self):
        with TestClient(app) as client:
            self.assertEqual(client.get("/api/product/UNKNOWN/meta").status_code, 404)
            r = client.get("/api/product/ARC01/series?include_offline=true")
            self.assertEqual(r.status_code, 200)
            self.assertGreater(
                sum(v["qty_sold_offline"] for v in r.json()["variant_metrics"]), 0
            )
