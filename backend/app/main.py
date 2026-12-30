from __future__ import annotations

import os
from datetime import date

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.analytics import Grain
from app.service import (
    build_series,
    parse_first_day_on_sale,
    resolve_product,
    serialize,
)

app = FastAPI(title="Future Buying API", version="0.1.1")


def _cors_origins_from_env() -> list[str]:
    """Comma-separated API origins; ``*`` keeps the legacy open-CORS behaviour."""
    raw = (os.environ.get("FUTURE_BUYING_CORS_ORIGINS") or "http://localhost:8501").strip()
    if not raw or raw == "*":
        return ["*"]
    return [x.strip() for x in raw.split(",") if x.strip()]


_cors_origins = _cors_origins_from_env()
_api_key = (os.environ.get("FUTURE_BUYING_API_KEY") or "").strip()


@app.middleware("http")
async def optional_api_key_guard(request: Request, call_next):  # type: ignore[no-untyped-def]
    """Protect product API endpoints when FUTURE_BUYING_API_KEY is configured."""
    if (
        _api_key
        and request.url.path.startswith("/api/")
        and request.url.path != "/api/health"
        and request.headers.get("X-API-Key") != _api_key
    ):
        return JSONResponse(status_code=401, content={"detail": "Invalid or missing API key"})
    return await call_next(request)


app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    # Browsers cannot use credentialed CORS with wildcard origins. If explicit
    # origins are configured, credentials are allowed for future authenticated use.
    allow_credentials=_cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/product/{sku}/meta")
def product_meta(sku: str) -> dict:
    try:
        row, eans, simple_ids = resolve_product(sku)
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    return serialize(
        {
            "attribution": row,
            "eans": eans,
            "simple_ids": simple_ids,
            "has_first_day_on_sale": parse_first_day_on_sale(row.get("first_day_on_sale"))
            is not None,
        }
    )


@app.get("/api/product/{sku}/series")
def product_series(
    sku: str,
    grain: Grain = Query(default=Grain.daily),
    date_from: date | None = Query(default=None),
    date_to: date | None = Query(default=None),
    missed_x: float = Query(default=1.0, ge=0.0, le=100.0),
    rolling_days: int = Query(default=28, ge=1, le=365),
    shop_group: str = Query(
        default="online",
        description="online = web sales, WEB-STOCK+INBOUND stock; retail = store sales, mapped local/store warehouses; offline = OFFLINE shop (sales only)",
    ),
    margin_missed_threshold_pct: float = Query(
        default=40.0,
        ge=0.0,
        le=100.0,
        description="Missed sales (per size) only count in weeks where weekly margin %% >= this value",
    ),
    artificial_growth_pct: float = Query(
        default=0.0,
        ge=-100.0,
        le=1000.0,
        description="Uniform %% scaling on qty-buy integers (per size; retail shops via Flow Retail weights); 0 = off",
    ),
    num_flows: int = Query(
        default=3,
        ge=1,
        le=6,
        description="Number of online receiving flows (F1..Fn) for time-bucket model and split",
    ),
    include_offline: bool = Query(
        default=False,
        description="Include OFFLINE shop sales (Channel = 'OFFLINE'). No stock/purchase/missed/adj.",
    ),
) -> dict:
    try:
        return build_series(
            sku,
            grain,
            date_from,
            date_to,
            missed_x,
            rolling_days,
            shop_group=shop_group,
            margin_missed_threshold_pct=margin_missed_threshold_pct,
            artificial_growth_pct=artificial_growth_pct,
            num_flows=num_flows,
            include_offline=include_offline,
            json_safe=True,
        )
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
