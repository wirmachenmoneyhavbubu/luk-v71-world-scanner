from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from world_engine import WorldLukConfig, WorldLukMarketScanner

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
SETTINGS_FILE = BASE_DIR / "world_scanner_settings.json"

app = FastAPI(title="Luk v7.1 Live WORLD (Ex-US) Market Scanner")
scanner = WorldLukMarketScanner()
_notified_keys: set[str] = set()


class WorldScanRequest(BaseModel):
    timeframes: list[str] = Field(default_factory=lambda: ["1d", "1h", "15m"])
    region_filter: str = "ALL"  # "ALL" | "EUROPE" | "ASIA_PAC" | "AMERICAS_EX_US"
    risk_pct: float = 0.3
    account_size: float = 50000.0
    min_adr_pct: float = 4.5
    max_stop_adr: float = 1.0
    max_stop_pct: float = 6.0
    min_dol_vol_m: float = 20.0
    min_mom_3m6m: float = 25.0
    min_rs: float = 60.0
    min_cr_pct: float = 55.0
    max_cluster_abr: float = 3.0
    max_ext9_abr: float = 1.5
    mkt_mode: str = "flex"
    avwap_mode: str = "auto"
    intra_trend_mode: str = "luk_mtf"
    only_confirmed: bool = False
    enable_21_bounce: bool = True
    use_avwap_break: bool = True
    require_vwap_intra: bool = True
    require_prev_high: bool = True
    include_shorts: bool = False
    max_candidates: int = 200
    force_refresh_daily: bool = False


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/settings")
def load_saved_settings() -> dict[str, Any]:
    if SETTINGS_FILE.exists():
        try:
            return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


@app.post("/api/scan")
def api_run_scan(req: WorldScanRequest) -> dict[str, Any]:
    try:
        SETTINGS_FILE.write_text(json.dumps(req.model_dump(), indent=2), encoding="utf-8")
    except Exception:
        pass

    cfg = WorldLukConfig(
        region_filter=req.region_filter,
        risk_pct=req.risk_pct,
        account_size=req.account_size,
        min_adr_pct=req.min_adr_pct,
        max_stop_adr=req.max_stop_adr,
        max_stop_pct=req.max_stop_pct,
        min_dol_vol_m=req.min_dol_vol_m,
        min_mom_3m6m=req.min_mom_3m6m,
        min_rs=req.min_rs,
        min_cr_pct=req.min_cr_pct,
        max_cluster_abr=req.max_cluster_abr,
        max_ext9_abr=req.max_ext9_abr,
        mkt_mode=req.mkt_mode,
        avwap_mode=req.avwap_mode,
        intra_trend_mode=req.intra_trend_mode,
        only_confirmed=req.only_confirmed,
        enable_21_bounce=req.enable_21_bounce,
        use_avwap_break=req.use_avwap_break,
        require_vwap_intra=req.require_vwap_intra,
        require_prev_high=req.require_prev_high,
        include_shorts=req.include_shorts,
        max_candidates=req.max_candidates,
    )

    tfs = [tf for tf in req.timeframes if tf in ("1d", "1h", "15m", "5m")] or ["1d"]
    try:
        res = scanner.run_scan(tfs, cfg, force_refresh_daily=req.force_refresh_daily)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    new_cnt = 0
    for item in res["results"]:
        if item["category"] in ("BUY_APLUS", "BUY_SETUP_A", "BUY_SETUP_B"):
            k = f"{item['tv_symbol']}_{item['timeframe']}_{item['bar_time']}"
            if k not in _notified_keys:
                _notified_keys.add(k)
                new_cnt += 1
    res["new_alerts_count"] = new_cnt
    return res


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
