"""Seeded planning scenarios. No production connection or external requests."""

import base64
import random
import sqlite3
import tomllib
from .queries import EANS, PRODUCT_CARD
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CFG = tomllib.loads((ROOT / "settings.toml").read_text())
AS_OF = date.fromisoformat(CFG["as_of"])
SIZES = CFG["sizes"]
STORES = CFG["stores"]


@lru_cache
def image_uri(image_id):
    if str(image_id) in ("1", "2"):
        path = ROOT / "assets" / ("blue.png" if str(image_id) == "1" else "black.png")
        return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def catalogue():
    products = []
    for i in range(1, 61):
        color = ["Blue", "Black", "Red", "White"][i % 4 - 1]
        model = (
            "Arc "
            + "Sprint Glide Apex Wave Swift Ridge Peak Orbit Link Aero Storm Flash Pace Spin Strike".split()[
                (i - 1) // 4
            ]
            + " FG"
        )
        launch = (
            date(2026, 1, 1)
            if i <= 4
            else date(2025, 1, 1) + timedelta(days=(i * 41) % 600)
        )
        products.append(
            dict(
                conf_id=i,
                product_id=i,
                sku=f"ARC{i:02}",
                brand="Vela",
                name=f"Vela {model} {color}",
                color=color,
                collection="Arc",
                model=model,
                main_category="Footwear",
                type="Football boots",
                ground="Firm ground",
                fit="Regular",
                audience="Adults",
                purpose="Match",
                first_day_on_sale=launch,
                last_day_on_sale=AS_OF,
                rrp=125,
                sale_price=75 if i % 4 == 2 else 115,
                image_id=i if i < 3 else None,
            )
        )
    return products


def populate(conn, table, rows):
    fields = rows[0]
    columns = ",".join(
        k + (" day" if isinstance(v, date) else "") for k, v in fields.items()
    )
    conn.execute(f"create table {table} ({columns})")
    placeholders = ",".join(":" + k for k in fields)
    conn.executemany(f"insert into {table} values ({placeholders})", rows)


@lru_cache(maxsize=4)
def database(i):
    conn = sqlite3.connect(
        ":memory:",
        check_same_thread=False,
        cached_statements=0,
        detect_types=sqlite3.PARSE_DECLTYPES,
    )
    products = catalogue()
    populate(conn, "products", products)
    if not i:
        populate(
            conn,
            "variants",
            [
                dict(
                    conf_id=pid,
                    simp_id=pid * 100 + j,
                    size_text=str(size),
                    ean=f"DEMO-{pid * 100 + j}",
                )
                for pid in range(1, len(products) + 1)
                for j, size in enumerate(SIZES)
            ],
        )
        conn.commit()
        return conn
    rng = random.Random(CFG["seed"] + i)
    start = products[i - 1]["first_day_on_sale"]
    stores = [
        dict(
            shop_code=f"S{n}",
            shop_name=name,
            main_warehouse_codes=f"W{n}",
            retail_inbound_wh=f"R{n}",
        )
        for n, name in enumerate(STORES)
    ]
    populate(conn, "stores", stores)
    orders, stock, sales = [], [], []
    for j, size in enumerate(SIZES):
        sid = i * 100 + j
        for offset in range((AS_OF - start).days + 1):
            d = start + timedelta(days=offset)
            peak = d.month in (3, 8, 9)
            low = i % 4 == 2 and d.month >= 5
            price = 75 if low else 115
            for n in range(-2, len(stores)):
                channel = "offline" if n == -2 else "online" if n == -1 else "retail"
                code, name, wh = (
                    ("OFFLINE", "Events", "")
                    if n == -2
                    else ("WEB", "Web", "WEB-STOCK")
                    if n == -1
                    else (f"S{n}", STORES[n], f"W{n}")
                )
                unavailable = (
                    n == -1
                    and i % 4 == 1
                    and size in (42, 43)
                    and (70 <= offset < 93 or 230 <= offset < 250)
                )
                qty = (
                    0
                    if unavailable
                    else rng.randint(8, 28)
                    if n == -1
                    else rng.randint(1, 5)
                )
                if n != -2:
                    stock.append(
                        dict(
                            d=d,
                            channel=channel,
                            conf_id=i,
                            simple_id=sid,
                            warehouse_code=wh,
                            stock=qty,
                            stock_value=qty * 60,
                        )
                    )
                rate = 0.34 if n == -1 else 0.018 if n == -2 else 0.045
                rate *= (
                    (1.7 if peak else 1)
                    * (1.35 if low else 1)
                    * (1 if size in (41, 42, 43) else 0.46)
                )
                if not unavailable and rng.random() < rate:
                    sales.append(
                        dict(
                            d=d,
                            channel=channel,
                            simple_id=sid,
                            conf_id=i,
                            shop_code=code,
                            shop_name=name,
                            qty_sold=1,
                            sold_in_bundle=int(rng.random() < 0.06),
                            turnover=price,
                            margin=price - 60,
                        )
                    )
    for n in range(-1, len(stores)):
        for k, arrival in enumerate([start, AS_OF + timedelta(days=21)]):
            units = (360 if n == -1 else 48) // (k + 1)
            wh = "INBOUND" if n == -1 else f"R{n}"
            orders.append(
                dict(
                    conf_id=i,
                    channel="online" if n == -1 else "retail",
                    retail_inbound_wh=wh,
                    warehouse_code=wh,
                    purchase_order=f"PO-{i}-{n + 1}-{k}",
                    purchase_reference="Season",
                    purchase_status="Open" if k else "Received",
                    unit_ph_price=60,
                    qty_received=0 if k else units,
                    received_date=None if k else arrival,
                    qty_to_receive=units if k else 0,
                    expected_date=arrival,
                )
            )
    for table, rows in [
        ("orders", orders),
        ("stock", stock),
        ("sales", sales),
    ]:
        populate(conn, table, rows)
    conn.execute("create index sizes on stock(simple_id,d)")
    conn.commit()
    return conn


sqlite3.register_converter("day", lambda b: date.fromisoformat(b.decode()))
sqlite3.register_adapter(date, date.isoformat)


def fetch_all(sql, params):
    params = params or {}
    conn = database(0 if sql in (EANS, PRODUCT_CARD) else params.get("conf_id", 0))
    cur = conn.execute(sql, params)
    keys = [field[0] for field in cur.description]
    return [dict(zip(keys, row)) for row in cur]
