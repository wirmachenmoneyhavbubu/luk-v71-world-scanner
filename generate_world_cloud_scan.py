"""
Automatischer 15-Minuten Cloud-Scanner für den gesamten Rest der Welt (Ex-USA:
Europa, Asien-Pazifik, Kanada, Lateinamerika – 24 Länder).
"""
from __future__ import annotations

import json
from pathlib import Path

from world_engine import WorldLukConfig, WorldLukMarketScanner


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "static"
    out_dir.mkdir(parents=True, exist_ok=True)

    scanner = WorldLukMarketScanner()
    cfg = WorldLukConfig(
        region_filter="ALL",
        min_adr_pct=3.8,
        min_dol_vol_m=15.0,
        max_stop_adr=1.5,
        max_stop_pct=8.0,
        include_shorts=True,
        max_candidates=220,
    )
    data = scanner.run_scan(["1d", "1h", "15m"], cfg, force_refresh_daily=True)
    data["cloud_mode"] = True

    out_file = out_dir / "latest_scan.json"
    out_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"World Cloud-Scan gespeichert: {len(data['results'])} Setups in {data['elapsed_sec']}s -> {out_file}")


if __name__ == "__main__":
    main()
