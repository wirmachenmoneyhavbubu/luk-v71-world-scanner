from __future__ import annotations

import gc
import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, date, timezone
from typing import Any

import httpx
import numpy as np
import pandas as pd
import yfinance as yf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

# Währungsumrechnung in USD (inkl. GBX = Britische Pence = 0.01 GBP!)
FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "EUR": 1.08,
    "GBP": 1.27,
    "GBX": 0.0127,
    "GBp": 0.0127,
    "CHF": 1.13,
    "CAD": 0.72,
    "AUD": 0.65,
    "JPY": 0.0066,
    "HKD": 0.128,
    "KRW": 0.00072,
    "INR": 0.0118,
    "SEK": 0.094,
    "NOK": 0.091,
    "DKK": 0.145,
    "PLN": 0.25,
    "BRL": 0.17,
    "MXN": 0.050,
    "SGD": 0.74,
    "TWD": 0.031,
}

CCY_SYMBOL: dict[str, str] = {
    "USD": "$",
    "EUR": "€",
    "GBP": "£",
    "GBX": "p ",
    "CHF": "CHF ",
    "CAD": "C$",
    "AUD": "A$",
    "JPY": "¥",
    "HKD": "HK$",
    "KRW": "₩",
    "INR": "₹",
    "SEK": "kr ",
    "NOK": "kr ",
    "DKK": "kr ",
    "PLN": "zł ",
    "BRL": "R$",
    "MXN": "MX$",
    "SGD": "S$",
    "TWD": "NT$",
}

COUNTRY_INFO: dict[str, tuple[str, str, str]] = {
    # country_name -> (flag_code, region_group, market_key)
    "Germany": ("🇩🇪 DE", "EUROPE", "germany"),
    "United Kingdom": ("🇬🇧 UK", "EUROPE", "uk"),
    "France": ("🇫🇷 FR", "EUROPE", "france"),
    "Switzerland": ("🇨🇭 CH", "EUROPE", "switzerland"),
    "Netherlands": ("🇳🇱 NL", "EUROPE", "netherlands"),
    "Italy": ("🇮🇹 IT", "EUROPE", "italy"),
    "Spain": ("🇪🇸 ES", "EUROPE", "spain"),
    "Sweden": ("🇸🇪 SE", "EUROPE", "sweden"),
    "Norway": ("🇳🇴 NO", "EUROPE", "norway"),
    "Denmark": ("🇩🇰 DK", "EUROPE", "denmark"),
    "Finland": ("🇫🇮 FI", "EUROPE", "finland"),
    "Belgium": ("🇧🇪 BE", "EUROPE", "belgium"),
    "Austria": ("🇦🇹 AT", "EUROPE", "austria"),
    "Poland": ("🇵🇱 PL", "EUROPE", "poland"),
    "Japan": ("🇯🇵 JP", "ASIA_PAC", "japan"),
    "Hong Kong": ("🇭🇰 HK", "ASIA_PAC", "hongkong"),
    "Australia": ("🇦🇺 AU", "ASIA_PAC", "australia"),
    "South Korea": ("🇰🇷 KR", "ASIA_PAC", "korea"),
    "Republic of Korea": ("🇰🇷 KR", "ASIA_PAC", "korea"),
    "India": ("🇮🇳 IN", "ASIA_PAC", "india"),
    "Singapore": ("🇸🇬 SG", "ASIA_PAC", "singapore"),
    "Taiwan": ("🇹🇼 TW", "ASIA_PAC", "taiwan"),
    "Canada": ("🇨🇦 CA", "AMERICAS_EX_US", "canada"),
    "Brazil": ("🇧🇷 BR", "AMERICAS_EX_US", "brazil"),
    "Mexico": ("🇲🇽 MX", "AMERICAS_EX_US", "mexico"),
}

PRIMARY_EXCHANGES = [
    "XETR", "LSE", "EURONEXT", "SIX", "MIL", "BME",
    "OMXSTO", "OMXCOP", "OMXHEX", "OSL", "VIE", "GPW",
    "TSX", "TSXV", "BMFBOVESPA", "BMV",
    "TSE", "HKEX", "ASX", "KRX", "KOSDAQ", "NSE", "SGX", "TWSE", "TPEX",
]

ALL_WORLD_MARKETS = [
    "germany", "uk", "france", "switzerland", "netherlands", "italy", "spain",
    "sweden", "norway", "denmark", "finland", "belgium", "austria", "poland",
    "canada", "brazil", "mexico",
    "japan", "hongkong", "australia", "korea", "india", "singapore", "taiwan",
]


def tv_to_yf_world(name: str, exch: str, country: str) -> str:
    clean = str(name).strip()
    if exch == "HKEX":
        digits = clean.lstrip("0") or "0"
        return f"{digits.zfill(4)}.HK"
    if exch == "LSE":
        c = clean.rstrip(".")
        return c.replace(".", "-").replace("_", "-") + ".L"
    if exch == "EURONEXT":
        suf_map = {
            "France": ".PA",
            "Netherlands": ".AS",
            "Belgium": ".BR",
            "Portugal": ".LS",
            "Ireland": ".IR",
        }
        suf = suf_map.get(country, ".PA")
        return clean.replace(".", "-").replace("_", "-") + suf
    ex_map = {
        "XETR": ".DE",
        "SIX": ".SW",
        "MIL": ".MI",
        "BME": ".MC",
        "OMXSTO": ".ST",
        "OMXCOP": ".CO",
        "OMXHEX": ".HE",
        "OSL": ".OL",
        "VIE": ".VI",
        "GPW": ".WA",
        "TSX": ".TO",
        "TSXV": ".V",
        "BMFBOVESPA": ".SA",
        "BMV": ".MX",
        "TSE": ".T",
        "ASX": ".AX",
        "KRX": ".KS",
        "KOSDAQ": ".KQ",
        "NSE": ".NS",
        "SGX": ".SI",
        "TWSE": ".TW",
        "TPEX": ".TWO",
    }
    suf = ex_map.get(exch, "")
    c = clean.replace("_", "-").replace(".", "-").rstrip("-")
    return c + suf


@dataclass
class WorldLukConfig:
    # Globale Benchmarks (Ex-USA)
    bench_sym: str = "VXUS"     # Welt ohne USA (Total International Stock ETF)
    breadth_sym: str = "EFA"    # Industrieländer Europa / Asien-Pazifik
    sector_sym: str = "EEM"     # Schwellenländer (Taiwan, Korea, Indien, Brasilien)

    # Regionen-Filter: "ALL" | "EUROPE" | "ASIA_PAC" | "AMERICAS_EX_US"
    region_filter: str = "ALL"

    # Risiko & R-Management (Konto in USD/EUR Basis)
    risk_pct: float = 0.3
    max_stop_adr: float = 1.0
    max_stop_pct: float = 6.0
    account_size: float = 50000.0

    # Zeitrahmen & MTF
    avwap_mode: str = "auto"
    intra_trend_mode: str = "luk_mtf"

    # AVWAP & Struktur
    d_swing_l: int = 10
    d_swing_r: int = 2
    d_min_bars: int = 3
    keep_major: bool = True
    h_swing_l: int = 12
    h_swing_r: int = 2
    h_min_bars: int = 4
    m_swing_l: int = 16
    m_swing_r: int = 2
    m_min_bars: int = 5
    conf_tol_adr: float = 0.6

    # Signale & Filter (Welt-Standard: Min $25M USD Tagesvolumen & >= 4.5% ADR!)
    min_adr_pct: float = 4.5
    min_dol_vol_m: float = 25.0
    min_mom_3m6m: float = 25.0
    min_cr_pct: float = 55.0
    max_cluster_abr: float = 3.0
    max_ext9_abr: float = 1.5
    use_anti_para: bool = True
    max_1y_perf: float = 500.0
    use_rs_filter: bool = True
    min_rs: float = 60.0
    mkt_mode: str = "flex"
    enable_21_bounce: bool = True
    include_shorts: bool = False
    only_confirmed: bool = False
    use_avwap_break: bool = True
    require_vwap_intra: bool = True
    require_prev_high: bool = True
    one_per_cycle: bool = True
    use_sec_filter: bool = False
    use_iwm_filter: bool = False
    cooldown_bars: int = 10
    touch_tol_pct: float = 0.5
    max_candidates: int = 220


# === EXAKTE PINE-SCRIPT MATHE-HELFER ===

def pine_ema(arr: np.ndarray, length: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < length or length <= 0:
        return out
    alpha = 2.0 / (length + 1.0)
    valid_vals = []
    valid_idx = -1
    for i in range(n):
        v = arr[i]
        if not np.isnan(v):
            valid_vals.append(v)
            if len(valid_vals) == length:
                valid_idx = i
                break
    if valid_idx == -1:
        return out
    prev = float(np.mean(valid_vals))
    out[valid_idx] = prev
    for i in range(valid_idx + 1, n):
        v = arr[i]
        if np.isnan(v):
            out[i] = prev
        else:
            prev = alpha * v + (1.0 - alpha) * prev
            out[i] = prev
    return out


def pine_sma(arr: np.ndarray, length: int) -> np.ndarray:
    return pd.Series(arr, dtype=np.float64).rolling(window=length, min_periods=length).mean().to_numpy()


def pine_highest(arr: np.ndarray, length: int) -> np.ndarray:
    return pd.Series(arr, dtype=np.float64).rolling(window=length, min_periods=min(length, 126)).max().to_numpy()


def detect_pivothigh(high: np.ndarray, left: int, right: int) -> np.ndarray:
    n = len(high)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= left + right:
        return out
    for t in range(left + right, n):
        p = t - right
        val = high[p]
        if np.isnan(val):
            continue
        ls = high[p - left : p]
        rs = high[p + 1 : t + 1]
        if np.any(np.isnan(ls)) or np.any(np.isnan(rs)):
            continue
        if val >= np.max(ls) and (right == 0 or val > np.max(rs)):
            out[t] = val
    return out


def detect_pivotlow(low: np.ndarray, left: int, right: int) -> np.ndarray:
    n = len(low)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= left + right:
        return out
    for t in range(left + right, n):
        p = t - right
        val = low[p]
        if np.isnan(val):
            continue
        ls = low[p - left : p]
        rs = low[p + 1 : t + 1]
        if np.any(np.isnan(ls)) or np.any(np.isnan(rs)):
            continue
        if val <= np.min(ls) and (right == 0 or val < np.min(rs)):
            out[t] = val
    return out


def _isnan(v: Any) -> bool:
    return v is None or (isinstance(v, (float, np.floating)) and math.isnan(float(v)))


def first_valid(a: float, b: float) -> float:
    return a if not _isnan(a) else b


def compute_daily_structure(df_d: pd.DataFrame, sw_l: int, sw_r: int, protect_major: bool, fx_to_usd: float = 1.0) -> dict[str, Any]:
    o = df_d["Open"].to_numpy(dtype=np.float64)
    h = df_d["High"].to_numpy(dtype=np.float64)
    l = df_d["Low"].to_numpy(dtype=np.float64)
    c = df_d["Close"].to_numpy(dtype=np.float64)
    v = df_d["Volume"].to_numpy(dtype=np.float64)
    n = len(c)

    hlc3 = (h + l + c) / 3.0
    e9 = pine_ema(c, 9)
    e21 = pine_ema(c, 21)
    e50 = pine_ema(c, 50)
    e150 = pine_ema(c, 150)

    rng = np.full(n, np.nan, dtype=np.float64)
    np.divide(h, l, out=rng, where=(l > 0))
    rng = (rng - 1.0) * 100.0
    adr20 = pine_sma(rng, 20)
    a_vol50 = pine_sma(v, 50)
    # Währungsbereinigtes USD-Tagesvolumen!
    a_dol50 = pine_sma(v * c * fx_to_usd, 50)

    e21_up = np.zeros(n, dtype=bool)
    e50_up = np.zeros(n, dtype=bool)
    e50_dn = np.zeros(n, dtype=bool)
    u_prev_l = np.zeros(n, dtype=bool)
    r_prev_h = np.zeros(n, dtype=bool)
    b_prev_h = np.zeros(n, dtype=bool)

    for i in range(1, n):
        if not np.isnan(l[i - 1]):
            u_prev_l[i] = (l[i] < l[i - 1]) and (c[i] > l[i - 1])
        if not np.isnan(h[i - 1]):
            r_prev_h[i] = (h[i] > h[i - 1]) and (c[i] < h[i - 1])
            b_prev_h[i] = c[i] > h[i - 1]
        if i >= 5:
            if not np.isnan(e21[i]) and not np.isnan(e21[i - 5]):
                e21_up[i] = e21[i] >= e21[i - 5]
            if not np.isnan(e50[i]) and not np.isnan(e50[i - 5]):
                e50_up[i] = e50[i] >= e50[i - 5]
                e50_dn[i] = e50[i] <= e50[i - 5]

    ph_arr = detect_pivothigh(h, sw_l, sw_r)
    pl_arr = detect_pivotlow(l, sw_l, sw_r)

    d_avwap = np.full(n, np.nan, dtype=np.float64)
    d_short_avwap = np.full(n, np.nan, dtype=np.float64)
    prior_base_arr = np.full(n, np.nan, dtype=np.float64)
    bars_since_peak = np.full(n, np.nan, dtype=np.float64)
    dip9_arr = np.zeros(n, dtype=bool)
    dip_av_arr = np.zeros(n, dtype=bool)

    d_sum_pv = math.nan
    d_sum_v = math.nan
    major_high = math.nan
    prior_base_h = math.nan
    d_peak_bar = -1
    d_dip9 = False
    d_dip_av = False
    s_sum_pv = math.nan
    s_sum_v = math.nan

    for t in range(n):
        ph = ph_arr[t]
        if not math.isnan(ph):
            accept_new = (
                (not protect_major)
                or math.isnan(major_high)
                or (ph >= major_high * 0.97)
                or (c[t] > major_high)
            )
            if accept_new:
                if not math.isnan(major_high) and ph > major_high:
                    prior_base_h = major_high
                elif math.isnan(prior_base_h):
                    prior_base_h = ph
                major_high = ph
                d_peak_bar = t - sw_r
                d_dip9 = False
                d_dip_av = False

                p_idx = t - sw_r
                s_pv = float(hlc3[p_idx] * v[p_idx]) if not math.isnan(v[p_idx]) else 0.0
                s_v = float(v[p_idx]) if not math.isnan(v[p_idx]) else 0.0
                for k in range(1, sw_r + 1):
                    idx = t - (sw_r - k)
                    if not math.isnan(e9[idx]) and l[idx] < e9[idx]:
                        d_dip9 = True
                    s_pv += float(hlc3[idx] * v[idx]) if not math.isnan(v[idx]) else 0.0
                    s_v += float(v[idx]) if not math.isnan(v[idx]) else 0.0
                    t_av = (s_pv / s_v) if s_v > 0 else math.nan
                    if not math.isnan(t_av) and l[idx] < t_av:
                        d_dip_av = True
                d_sum_pv = s_pv
                d_sum_v = s_v
            elif not math.isnan(d_sum_pv):
                d_sum_pv += float(hlc3[t] * v[t]) if not math.isnan(v[t]) else 0.0
                d_sum_v += float(v[t]) if not math.isnan(v[t]) else 0.0
        elif not math.isnan(d_sum_pv):
            d_sum_pv += float(hlc3[t] * v[t]) if not math.isnan(v[t]) else 0.0
            d_sum_v += float(v[t]) if not math.isnan(v[t]) else 0.0

        cur_av = (d_sum_pv / d_sum_v) if (not math.isnan(d_sum_v) and d_sum_v > 0) else math.nan
        if not math.isnan(e9[t]) and l[t] < e9[t]:
            d_dip9 = True
        if not math.isnan(cur_av) and l[t] < cur_av:
            d_dip_av = True

        d_avwap[t] = cur_av
        prior_base_arr[t] = prior_base_h
        bars_since_peak[t] = float(t - d_peak_bar) if d_peak_bar >= 0 else math.nan
        dip9_arr[t] = d_dip9
        dip_av_arr[t] = d_dip_av

        pl = pl_arr[t]
        if not math.isnan(pl):
            p_idx = t - sw_r
            l_pv = float(hlc3[p_idx] * v[p_idx]) if not math.isnan(v[p_idx]) else 0.0
            l_v = float(v[p_idx]) if not math.isnan(v[p_idx]) else 0.0
            for k in range(1, sw_r + 1):
                idx = t - (sw_r - k)
                l_pv += float(hlc3[idx] * v[idx]) if not math.isnan(v[idx]) else 0.0
                l_v += float(v[idx]) if not math.isnan(v[idx]) else 0.0
            s_sum_pv = l_pv
            s_sum_v = l_v
        elif not math.isnan(s_sum_pv):
            s_sum_pv += float(hlc3[t] * v[t]) if not math.isnan(v[t]) else 0.0
            s_sum_v += float(v[t]) if not math.isnan(v[t]) else 0.0

        d_short_avwap[t] = (s_sum_pv / s_sum_v) if (not math.isnan(s_sum_v) and s_sum_v > 0) else math.nan

    h52 = pine_highest(h, 252)
    p3m = np.full(n, np.nan, dtype=np.float64)
    p6m = np.full(n, np.nan, dtype=np.float64)
    p1y = np.full(n, np.nan, dtype=np.float64)
    rs = np.full(n, np.nan, dtype=np.float64)

    for t in range(n):
        if t >= 63 and c[t - 63] > 0:
            p3m[t] = (c[t] / c[t - 63] - 1.0) * 100.0
        if t >= 126 and c[t - 126] > 0:
            p6m[t] = (c[t] / c[t - 126] - 1.0) * 100.0
        if t >= 252 and c[t - 252] > 0:
            p1y[t] = (c[t] / c[t - 252] - 1.0) * 100.0
            if c[t - 63] > 0 and c[t - 126] > 0 and c[t - 189] > 0:
                rs[t] = (
                    0.4 * (c[t] / c[t - 63] - 1.0)
                    + 0.2 * (c[t] / c[t - 126] - 1.0)
                    + 0.2 * (c[t] / c[t - 189] - 1.0)
                    + 0.2 * (c[t] / c[t - 252] - 1.0)
                )

    idx_naive = df_d.index.tz_localize(None) if df_d.index.tz is not None else df_d.index
    s_close = pd.Series(c, index=idx_naive)
    w_df = s_close.resample("W-FRI").last().dropna()
    w_c_vals = w_df.to_numpy(dtype=np.float64)
    w_e9_vals = pine_ema(w_c_vals, 9)
    w_e21_vals = pine_ema(w_c_vals, 21)
    d_week_end = idx_naive.to_period("W-FRI").end_time.date
    w_dates = [ts.date() for ts in w_df.index]
    w_map = {wd: (w_c_vals[i], w_e9_vals[i], w_e21_vals[i]) for i, wd in enumerate(w_dates)}
    w_close = np.full(n, np.nan, dtype=np.float64)
    w_e21 = np.full(n, np.nan, dtype=np.float64)
    for t in range(n):
        wk = d_week_end[t]
        if wk in w_map:
            _, _, we21 = w_map[wk]
            w_close[t] = c[t]
            w_e21[t] = we21

    dates = [ts.date() for ts in idx_naive]
    return {
        "dates": dates,
        "close": c,
        "volume": v,
        "e9": e9,
        "e21": e21,
        "e50": e50,
        "e150": e150,
        "adr20": adr20,
        "a_vol50": a_vol50,
        "a_dol50": a_dol50,
        "e21_up": e21_up,
        "e50_up": e50_up,
        "e50_dn": e50_dn,
        "d_avwap": d_avwap,
        "d_short_avwap": d_short_avwap,
        "prior_base": prior_base_arr,
        "bars_peak": bars_since_peak,
        "dip9": dip9_arr,
        "dip_av": dip_av_arr,
        "h52": h52,
        "p3m": p3m,
        "p6m": p6m,
        "p1y": p1y,
        "rs": rs,
        "w_close": w_close,
        "w_e21": w_e21,
    }


def compute_index_daily(df_idx: pd.DataFrame) -> dict[str, Any]:
    c = df_idx["Close"].to_numpy(dtype=np.float64)
    n = len(c)
    e9 = pine_ema(c, 9)
    e21 = pine_ema(c, 21)
    e50 = pine_ema(c, 50)
    rs = np.full(n, np.nan, dtype=np.float64)
    for t in range(252, n):
        if c[t - 252] > 0 and c[t - 189] > 0 and c[t - 126] > 0 and c[t - 63] > 0:
            rs[t] = (
                0.4 * (c[t] / c[t - 63] - 1.0)
                + 0.2 * (c[t] / c[t - 126] - 1.0)
                + 0.2 * (c[t] / c[t - 189] - 1.0)
                + 0.2 * (c[t] / c[t - 252] - 1.0)
            )
    idx_naive = df_idx.index.tz_localize(None) if df_idx.index.tz is not None else df_idx.index
    dates = [ts.date() for ts in idx_naive]
    return {"dates": dates, "close": c, "e9": e9, "e21": e21, "e50": e50, "rs": rs}


def _find_daily_idx(dates: list[date], target_date: date, strictly_before: bool) -> int:
    best = -1
    for i, d in enumerate(dates):
        if strictly_before:
            if d < target_date:
                best = i
            else:
                break
        else:
            if d <= target_date:
                best = i
            else:
                break
    return best


def is_region_market_open(region: str) -> bool:
    now_utc = datetime.now(timezone.utc)
    if now_utc.weekday() >= 5:
        return False
    mins = now_utc.hour * 60 + now_utc.minute
    if region == "ASIA_PAC":
        return 0 <= mins <= (8 * 60 + 30)
    if region == "EUROPE":
        return (7 * 60 + 55) <= mins <= (16 * 60 + 40)
    if region == "AMERICAS_EX_US":
        return (14 * 60 + 30) <= mins <= (21 * 60 + 5)
    return False


def evaluate_world_symbol(
    symbol: str,
    tv_symbol: str,
    meta: dict[str, Any],
    df_chart: pd.DataFrame,
    tf: str,
    d_struct: dict[str, Any],
    bench_d: dict[str, Any],
    iwm_d: dict[str, Any],
    sec_d: dict[str, Any],
    cfg: WorldLukConfig,
) -> dict[str, Any] | None:
    if df_chart is None or len(df_chart) < 35:
        return None

    is_daily_tf = tf == "1d"
    is_hourly_tf = tf == "1h"
    tf_tag = {"1d": "1D", "1h": "1H", "15m": "15m", "5m": "5m"}.get(tf, tf)
    eff_left = cfg.d_swing_l if is_daily_tf else (cfg.h_swing_l if is_hourly_tf else cfg.m_swing_l)
    eff_right = cfg.d_swing_r if is_daily_tf else (cfg.h_swing_r if is_hourly_tf else cfg.m_swing_r)
    eff_min_bars = cfg.d_min_bars if is_daily_tf else (cfg.h_min_bars if is_hourly_tf else cfg.m_min_bars)

    region = meta.get("region", "EUROPE")
    market_is_open = is_region_market_open(region)
    ccy = meta.get("currency", "USD") or "USD"
    fx_to_usd = FX_TO_USD.get(ccy, 1.0)
    ccy_sym = CCY_SYMBOL.get(ccy, ccy + " ")

    o = df_chart["Open"].to_numpy(dtype=np.float64)
    h = df_chart["High"].to_numpy(dtype=np.float64)
    l = df_chart["Low"].to_numpy(dtype=np.float64)
    c = df_chart["Close"].to_numpy(dtype=np.float64)
    v = df_chart["Volume"].to_numpy(dtype=np.float64)
    n = len(c)

    if np.isnan(c[-1]) or c[-1] <= 0:
        return None

    hlc3 = (h + l + c) / 3.0
    sig_ema9 = pine_ema(c, 9)
    sig_ema21 = pine_ema(c, 21)
    sig_ema50 = pine_ema(c, 50)
    sig_ema150 = pine_ema(c, 150)

    sig_bar_rng = np.full(n, np.nan, dtype=np.float64)
    np.divide(h, l, out=sig_bar_rng, where=(l > 0))
    sig_bar_rng = (sig_bar_rng - 1.0) * 100.0
    sig_abr = pine_sma(sig_bar_rng, 20)

    denom_hl = h - l
    sig_cr_pct = np.full(n, np.nan, dtype=np.float64)
    np.divide((c - l) * 100.0, denom_hl, out=sig_cr_pct, where=(denom_hl > 0))

    ph_chart = detect_pivothigh(h, eff_left, eff_right)
    bar_dates = [ts.date() for ts in df_chart.index]
    use_daily_anchor_on_intra = (not is_daily_tf) and (cfg.avwap_mode == "auto")

    intra_day_low = math.nan
    flushed_vwap = False
    sess_sum_pv = 0.0
    sess_sum_v = 0.0
    prev_date: date | None = None

    chart_sum_pv = math.nan
    chart_sum_v = math.nan
    chart_major_h = math.nan
    chart_peak_b = -1
    chart_dip9 = False
    chart_dip_avwap = False
    avwap_cycle_used = False

    last_long_bar = -9999
    last_short_bar = -9999

    in_active_trade = False
    trade_entry = math.nan
    trade_stop = math.nan
    trade_r = math.nan
    hit_3r = False
    hit_5r = False
    bt_total_trades = 0
    bt_wins = 0
    bt_net_r = 0.0

    long_sig_bars: list[tuple[int, str]] = []
    last_state: dict[str, Any] = {}

    d_dates = d_struct["dates"]
    b_dates = bench_d["dates"]
    i_dates = iwm_d["dates"]
    s_dates = sec_d["dates"]
    date_to_d_idx: dict[date, tuple[int, int, int, int, int]] = {}

    for t in range(n):
        cur_date = bar_dates[t]
        new_day_session = (prev_date is None) or (cur_date != prev_date)
        prev_date = cur_date

        if not is_daily_tf:
            pv_bar = float(hlc3[t] * v[t]) if not math.isnan(v[t]) else 0.0
            vv_bar = float(v[t]) if not math.isnan(v[t]) else 0.0
            if new_day_session or math.isnan(intra_day_low):
                sess_sum_pv = pv_bar
                sess_sum_v = vv_bar
                ivwap = (sess_sum_pv / sess_sum_v) if sess_sum_v > 0 else math.nan
                intra_day_low = float(l[t])
                flushed_vwap = (not math.isnan(ivwap)) and (l[t] < ivwap)
            else:
                sess_sum_pv += pv_bar
                sess_sum_v += vv_bar
                ivwap = (sess_sum_pv / sess_sum_v) if sess_sum_v > 0 else math.nan
                intra_day_low = min(intra_day_low, float(l[t]))
                if (not math.isnan(ivwap)) and (l[t] < ivwap):
                    flushed_vwap = True
            active_lod = intra_day_low
        else:
            ivwap = math.nan
            active_lod = float(l[t])

        if cur_date not in date_to_d_idx:
            d_live_i = _find_daily_idx(d_dates, cur_date, strictly_before=False)
            d_htf_i = _find_daily_idx(d_dates, cur_date, strictly_before=True)
            b_i = _find_daily_idx(b_dates, cur_date, strictly_before=False)
            iw_i = _find_daily_idx(i_dates, cur_date, strictly_before=False)
            sc_i = _find_daily_idx(s_dates, cur_date, strictly_before=False)
            date_to_d_idx[cur_date] = (d_live_i, d_htf_i, b_i, iw_i, sc_i)
        else:
            d_live_i, d_htf_i, b_i, iw_i, sc_i = date_to_d_idx[cur_date]

        f_idx = d_live_i if is_daily_tf else d_htf_i
        if f_idx < 0 or d_live_i < 0:
            continue

        is_last_unconfirmed = (t == n - 1) and market_is_open
        confirm_ok = (not cfg.only_confirmed) or (not is_last_unconfirmed)

        ph = ph_chart[t]
        raw_new_pivot = (not math.isnan(ph)) and confirm_ok
        accept_chart_pivot = raw_new_pivot and (
            (not cfg.keep_major)
            or math.isnan(chart_major_h)
            or (ph >= chart_major_h * 0.985)
            or (c[t] > chart_major_h)
        )

        if accept_chart_pivot:
            p_idx = t - eff_right
            s_pv = float(hlc3[p_idx] * v[p_idx]) if not math.isnan(v[p_idx]) else 0.0
            s_v = float(v[p_idx]) if not math.isnan(v[p_idx]) else 0.0
            chart_major_h = ph
            chart_peak_b = p_idx
            chart_dip9 = False
            chart_dip_avwap = False
            for k in range(1, eff_right + 1):
                idx = t - (eff_right - k)
                if not math.isnan(sig_ema9[idx]) and l[idx] < sig_ema9[idx]:
                    chart_dip9 = True
                s_pv += float(hlc3[idx] * v[idx]) if not math.isnan(v[idx]) else 0.0
                s_v += float(v[idx]) if not math.isnan(v[idx]) else 0.0
                tmp_av = (s_pv / s_v) if s_v > 0 else math.nan
                if not math.isnan(tmp_av) and l[idx] < tmp_av:
                    chart_dip_avwap = True
            chart_sum_pv = s_pv
            chart_sum_v = s_v
        elif not math.isnan(chart_sum_pv):
            chart_sum_pv += float(hlc3[t] * v[t]) if not math.isnan(v[t]) else 0.0
            chart_sum_v += float(v[t]) if not math.isnan(v[t]) else 0.0

        chart_swing_avwap = (chart_sum_pv / chart_sum_v) if (not math.isnan(chart_sum_v) and chart_sum_v > 0) else math.nan
        if not accept_chart_pivot:
            if not math.isnan(sig_ema9[t]) and l[t] < sig_ema9[t]:
                chart_dip9 = True
            if not math.isnan(chart_swing_avwap) and l[t] < chart_swing_avwap:
                chart_dip_avwap = True

        htf_d_avwap = float(d_struct["d_avwap"][f_idx])
        d_avwap_live = float(d_struct["d_avwap"][d_live_i])
        prev_active_avwap = last_state.get("active_avwap", math.nan)

        if is_daily_tf:
            active_avwap = d_avwap_live
            active_short_avwap = float(d_struct["d_short_avwap"][d_live_i])
            active_prior_base = float(d_struct["prior_base"][d_live_i])
        else:
            active_avwap = first_valid(htf_d_avwap, chart_swing_avwap) if use_daily_anchor_on_intra else chart_swing_avwap
            active_short_avwap = first_valid(float(d_struct["d_short_avwap"][f_idx]), float(d_struct["d_short_avwap"][d_live_i]))
            active_prior_base = first_valid(float(d_struct["prior_base"][f_idx]), float(d_struct["prior_base"][d_live_i]))

        d_bars_peak_live = float(d_struct["bars_peak"][d_live_i])
        htf_bars_peak = float(d_struct["bars_peak"][f_idx])

        if accept_chart_pivot or (is_daily_tf and not math.isnan(d_bars_peak_live) and int(d_bars_peak_live) == cfg.d_swing_r):
            avwap_cycle_used = False
        if (not is_daily_tf) and use_daily_anchor_on_intra and (not math.isnan(htf_bars_peak)) and htf_bars_peak <= cfg.d_swing_r + 1 and new_day_session:
            avwap_cycle_used = False

        f_close = float(d_struct["close"][f_idx])
        f_e9 = float(d_struct["e9"][f_idx])
        f_e21 = float(d_struct["e21"][f_idx])
        f_e50 = float(d_struct["e50"][f_idx])
        f_e150 = float(d_struct["e150"][f_idx])
        f_adr = first_valid(float(d_struct["adr20"][f_idx]), float(d_struct["adr20"][d_live_i]))
        f_dol_vol = float(d_struct["a_dol50"][f_idx])
        f_p3m = float(d_struct["p3m"][f_idx])
        f_p6m = float(d_struct["p6m"][f_idx])
        f_p1y = float(d_struct["p1y"][f_idx])
        f_rs_st = float(d_struct["rs"][f_idx])
        f_e21_up = bool(d_struct["e21_up"][f_idx])
        f_e50_up = bool(d_struct["e50_up"][f_idx])
        f_e50_dn = bool(d_struct["e50_dn"][f_idx])

        w_close_v = float(d_struct["w_close"][d_live_i])
        w_e21_v = float(d_struct["w_e21"][d_live_i])
        weekly_ok = math.isnan(w_e21_v) or (w_close_v >= w_e21_v * 0.98)

        fb_close = float(bench_d["close"][b_i]) if b_i >= 0 else math.nan
        fb_e9 = float(bench_d["e9"][b_i]) if b_i >= 0 else math.nan
        fb_e50 = float(bench_d["e50"][b_i]) if b_i >= 0 else math.nan
        f_rs_bench = float(bench_d["rs"][b_i]) if b_i >= 0 else math.nan

        fi_close = float(iwm_d["close"][iw_i]) if iw_i >= 0 else math.nan
        fi_e50 = float(iwm_d["e50"][iw_i]) if iw_i >= 0 else math.nan
        fs_close = float(sec_d["close"][sc_i]) if sc_i >= 0 else math.nan
        fs_e9 = float(sec_d["e9"][sc_i]) if sc_i >= 0 else math.nan
        fs_e50 = float(sec_d["e50"][sc_i]) if sc_i >= 0 else math.nan

        sig_rs_approx = (
            max(1.0, min(99.0, 50.0 + 49.0 * math.tanh((f_rs_st - f_rs_bench) * 1.15)))
            if (not math.isnan(f_rs_st) and not math.isnan(f_rs_bench))
            else math.nan
        )
        if t == n - 1 and meta.get("ibd_rs") is not None:
            sig_rs_approx = float(meta["ibd_rs"])

        e9_t, e21_t, e50_t, e150_t = float(sig_ema9[t]), float(sig_ema21[t]), float(sig_ema50[t]), float(sig_ema150[t])
        abr_t = float(sig_abr[t])
        cr_t = float(sig_cr_pct[t])

        if not (math.isnan(e9_t) or math.isnan(e21_t) or math.isnan(e50_t)) and c[t] > 0:
            sig_ema_max = max(e9_t, e21_t, e50_t)
            sig_ema_min = min(e9_t, e21_t, e50_t)
            sig_clst_pct = (sig_ema_max - sig_ema_min) / c[t] * 100.0
            sig_clst_abr = (sig_clst_pct / abr_t) if (not math.isnan(abr_t) and abr_t > 0) else math.nan
        else:
            sig_clst_pct = math.nan
            sig_clst_abr = math.nan

        sig_dist9 = ((c[t] / e9_t - 1.0) * 100.0) if (not math.isnan(e9_t) and e9_t > 0) else math.nan
        sig_ext9_abr = (sig_dist9 / abr_t) if (not math.isnan(abr_t) and abr_t > 0 and not math.isnan(sig_dist9)) else math.nan

        stop_lod_pct = ((c[t] - active_lod) / c[t] * 100.0) if (c[t] > active_lod and c[t] > 0) else math.nan
        stop_in_adr = (stop_lod_pct / f_adr) if (not math.isnan(stop_lod_pct) and not math.isnan(f_adr) and f_adr > 0) else math.nan
        max_pos_pct = ((cfg.risk_pct / stop_lod_pct) * 100.0) if (not math.isnan(stop_lod_pct) and stop_lod_pct > 0.1) else math.nan

        tol_pct = (f_adr if not math.isnan(f_adr) else 3.0) * cfg.conf_tol_adr
        near_prior_base = (
            (not math.isnan(active_prior_base))
            and active_prior_base > 0
            and (abs(active_lod - active_prior_base) / active_prior_base * 100.0 <= tol_pct)
        )

        sig_u_prev_l = (t >= 1) and (l[t] < l[t - 1]) and (c[t] > l[t - 1])
        sig_r_prev_h = (t >= 1) and (h[t] > h[t - 1]) and (c[t] < h[t - 1])
        sig_b_prev_h = (t >= 1) and (c[t] > h[t - 1])
        sig_gap_dn = (t >= 1) and (c[t - 1] > 0) and (o[t] <= c[t - 1] * 0.999)
        sig_e50_up = (t >= 5) and (not math.isnan(e50_t)) and (not math.isnan(sig_ema50[t - 5])) and (e50_t >= sig_ema50[t - 5])
        sig_e50_dn = (t >= 5) and (not math.isnan(e50_t)) and (not math.isnan(sig_ema50[t - 5])) and (e50_t <= sig_ema50[t - 5])

        f_leading = (not math.isnan(f_e50)) and (not math.isnan(f_e150)) and (f_close > f_e50) and (f_close > f_e150)
        f_lagging = (not math.isnan(f_e50)) and (not math.isnan(f_e150)) and (f_close < f_e50) and (f_close < f_e150)
        sig_leading = (not math.isnan(e50_t)) and (not math.isnan(e150_t)) and (c[t] > e50_t) and (c[t] > e150_t)
        sig_lagging = (not math.isnan(e50_t)) and (not math.isnan(e150_t)) and (c[t] < e50_t) and (c[t] < e150_t)

        htf_in_pullback_zone = True if is_daily_tf else (
            ((not math.isnan(f_e9)) and active_lod <= f_e9 * (1.0 + tol_pct * 0.005))
            or ((not math.isnan(f_e21)) and active_lod <= f_e21 * (1.0 + tol_pct * 0.005))
            or ((not math.isnan(active_avwap)) and active_lod <= active_avwap * (1.0 + tol_pct * 0.005))
        )

        if is_daily_tf:
            long_trend_ok = f_leading and f_e50_up and weekly_ok
        else:
            if cfg.intra_trend_mode == "luk_mtf":
                long_trend_ok = f_leading and f_e50_up and weekly_ok and htf_in_pullback_zone
            elif cfg.intra_trend_mode == "daily_plus_50":
                long_trend_ok = f_leading and f_e50_up and (c[t] > e50_t)
            else:
                long_trend_ok = sig_leading and sig_e50_up

        short_trend_ok = (
            (f_lagging and f_e50_dn)
            if (is_daily_tf or cfg.intra_trend_mode != "chart_only")
            else (sig_lagging and sig_e50_dn)
        )

        mom_leader_ok = (cfg.min_mom_3m6m <= 0.0) or (
            (not math.isnan(f_p3m) and f_p3m >= cfg.min_mom_3m6m)
            or (not math.isnan(f_p6m) and f_p6m >= cfg.min_mom_3m6m)
        )
        liq_ok = (cfg.min_dol_vol_m <= 0.0) or (not math.isnan(f_dol_vol) and f_dol_vol >= cfg.min_dol_vol_m * 1e6)
        adr_ok = (cfg.min_adr_pct <= 0.0) or (not math.isnan(f_adr) and f_adr >= cfg.min_adr_pct)

        if is_daily_tf:
            dipped9_eff = bool(d_struct["dip9"][d_live_i])
            dipped_av_eff = bool(d_struct["dip_av"][d_live_i])
            past_min_bars = (not math.isnan(d_bars_peak_live)) and (d_bars_peak_live >= cfg.d_min_bars)
        else:
            if use_daily_anchor_on_intra:
                dipped9_eff = bool(d_struct["dip9"][f_idx]) or chart_dip9 or ((not math.isnan(f_e9)) and active_lod < f_e9)
                dipped_av_eff = bool(d_struct["dip_av"][f_idx]) or chart_dip_avwap or ((not math.isnan(active_avwap)) and active_lod < active_avwap)
                past_min_bars = (not math.isnan(htf_bars_peak)) and (htf_bars_peak >= cfg.d_min_bars)
            else:
                dipped9_eff = chart_dip9
                dipped_av_eff = chart_dip_avwap
                past_min_bars = (chart_peak_b >= 0) and ((t - chart_peak_b) >= eff_min_bars)

        above_ema9 = (not math.isnan(e9_t)) and (c[t] > e9_t) and ((not use_daily_anchor_on_intra) or math.isnan(f_e9) or (c[t] > f_e9))
        above_avwap = (not math.isnan(active_avwap)) and (c[t] > active_avwap)
        prev_above9 = (
            (t >= 1)
            and (not math.isnan(sig_ema9[t - 1]))
            and (c[t - 1] > sig_ema9[t - 1])
            and ((not use_daily_anchor_on_intra) or math.isnan(f_e9) or (c[t - 1] > f_e9))
        )
        prev_above_av = (t >= 1) and (not math.isnan(prev_active_avwap)) and (c[t - 1] > prev_active_avwap)

        if cfg.use_avwap_break:
            setup_a_reclaim = above_ema9 and above_avwap and (not (prev_above9 and prev_above_av)) and dipped9_eff and dipped_av_eff and past_min_bars
        else:
            setup_a_reclaim = above_ema9 and (not prev_above9) and dipped9_eff

        ref_e21 = e21_t if is_daily_tf else first_valid(f_e21, e21_t)
        ref_e50 = e50_t if is_daily_tf else first_valid(f_e50, e50_t)
        ref_21_up = bool(d_struct["e21_up"][d_live_i]) if is_daily_tf else f_e21_up

        test21 = (not math.isnan(ref_e21)) and ref_21_up and (active_lod <= ref_e21 * (1.0 + tol_pct * 0.003)) and (c[t] > ref_e21)
        test50 = (not math.isnan(ref_e50)) and f_e50_up and (active_lod <= ref_e50 * (1.0 + tol_pct * 0.003)) and (c[t] > ref_e50)
        shakeout_reversal = sig_u_prev_l or sig_gap_dn or ((not is_daily_tf) and flushed_vwap and (not math.isnan(ivwap)) and (c[t] > ivwap))
        intra_micro_trigger = is_daily_tf or ((c[t] > e9_t) and ((not cfg.require_prev_high) or sig_b_prev_h))

        prev_above_ref21_clean = (
            (t >= 1)
            and (not math.isnan(ref_e21))
            and (c[t - 1] > ref_e21)
            and (l[t - 1] > ref_e21 * (1.0 + tol_pct * 0.003))
            and (not test21)
        )
        setup_b_bounce = cfg.enable_21_bounce and (test21 or test50) and shakeout_reversal and intra_micro_trigger and past_min_bars and (not prev_above_ref21_clean)

        trigger_long = setup_a_reclaim or setup_b_bounce
        vwap_intra_ok = is_daily_tf or (not cfg.require_vwap_intra) or ((not math.isnan(ivwap)) and (c[t] > ivwap))
        prev_high_ok = is_daily_tf or (not cfg.require_prev_high) or sig_b_prev_h
        react_long = (not math.isnan(cr_t)) and (cr_t >= cfg.min_cr_pct) and ((c[t] > o[t]) or sig_u_prev_l) and vwap_intra_ok and (is_daily_tf or prev_high_ok)

        tight_stop_ok = (not math.isnan(stop_lod_pct)) and (stop_lod_pct <= cfg.max_stop_pct) and (math.isnan(stop_in_adr) or (stop_in_adr <= cfg.max_stop_adr))
        cluster_ok = (not math.isnan(sig_clst_abr)) and (sig_clst_abr <= cfg.max_cluster_abr)
        not_ext9 = (not math.isnan(sig_ext9_abr)) and (sig_ext9_abr <= cfg.max_ext9_abr)
        anti_para_ok = (not cfg.use_anti_para) or ((not math.isnan(f_p1y)) and (f_p1y <= cfg.max_1y_perf))
        rs_ok = (not cfg.use_rs_filter) or ((not math.isnan(sig_rs_approx)) and (sig_rs_approx >= cfg.min_rs))

        if cfg.mkt_mode == "off":
            mkt_long_ok = True
            mkt_short_ok = True
        elif cfg.mkt_mode == "strict":
            mkt_long_ok = (not math.isnan(fb_e50)) and (fb_close > fb_e50)
            mkt_short_ok = (not math.isnan(fb_e50)) and (not math.isnan(fb_e9)) and ((fb_close < fb_e50) or (fb_close < fb_e9))
        else:
            mkt_long_ok = (not math.isnan(fb_e50)) and (not math.isnan(fb_e9)) and ((fb_close > fb_e50) or (fb_close > fb_e9))
            mkt_short_ok = (not math.isnan(fb_e50)) and (not math.isnan(fb_e9)) and ((fb_close < fb_e50) or (fb_close < fb_e9))

        sec_long_ok = (not cfg.use_sec_filter) or ((not math.isnan(fs_e50)) and (not math.isnan(fs_e9)) and ((fs_close > fs_e50) or (fs_close > fs_e9)))
        iwm_long_ok = (not cfg.use_iwm_filter) or ((not math.isnan(fi_e50)) and (fi_close >= fi_e50))

        raw_long_no_stop = (
            long_trend_ok
            and mom_leader_ok
            and liq_ok
            and adr_ok
            and trigger_long
            and react_long
            and cluster_ok
            and not_ext9
            and anti_para_ok
            and rs_ok
            and mkt_long_ok
            and sec_long_ok
            and iwm_long_ok
        )
        raw_long = raw_long_no_stop and tight_stop_ok

        tight_stop_aplus = (not math.isnan(stop_in_adr)) and (stop_in_adr <= 0.65)
        confluence_3way = near_prior_base or (setup_a_reclaim and (test21 or test50)) or ((not math.isnan(sig_clst_abr)) and sig_clst_abr <= 1.8)
        aplus_bonus = confluence_3way and (shakeout_reversal or tight_stop_aplus) and ((not math.isnan(fb_e50)) and fb_close > fb_e50)

        tol_factor = cfg.touch_tol_pct / 100.0
        bounce9 = (not math.isnan(e9_t)) and (h[t] >= e9_t * (1.0 - tol_factor)) and (c[t] <= e9_t)
        bounce21 = (not math.isnan(e21_t)) and (h[t] >= e21_t * (1.0 - tol_factor)) and (c[t] <= e21_t)
        bounce50 = (not math.isnan(e50_t)) and (h[t] >= e50_t * (1.0 - tol_factor)) and (c[t] <= e50_t)
        bounce_sav = (not math.isnan(active_short_avwap)) and (h[t] >= active_short_avwap * (1.0 - tol_factor)) and (c[t] <= active_short_avwap)
        react_short = (not math.isnan(cr_t)) and (cr_t <= (100.0 - cfg.min_cr_pct)) and ((c[t] <= o[t]) or sig_r_prev_h)
        raw_short = short_trend_ok and liq_ok and adr_ok and (bounce9 or bounce21 or bounce50 or bounce_sav) and react_short and mkt_short_ok

        cycle_ok = (not cfg.one_per_cycle) or (not avwap_cycle_used)
        cooldown_ok = cfg.one_per_cycle or ((t - last_long_bar) > cfg.cooldown_bars)

        long_signal = confirm_ok and raw_long and cycle_ok and cooldown_ok
        short_signal = confirm_ok and raw_short and ((t - last_short_bar) > cfg.cooldown_bars)

        trail_ref_ema = e21_t if is_daily_tf else first_valid(f_e21, e50_t)
        prev_trail_ref = float(sig_ema21[t - 1]) if (is_daily_tf and t >= 1) else trail_ref_ema
        active_bt_stop = (trade_entry if hit_3r else trade_stop) if in_active_trade else math.nan
        hit_stop_now = in_active_trade and (not long_signal) and (not math.isnan(active_bt_stop)) and (l[t] <= active_bt_stop)
        hit_trail_exit = (
            in_active_trade
            and (not long_signal)
            and (not hit_stop_now)
            and (t >= 1)
            and (not math.isnan(trail_ref_ema))
            and (c[t] < trail_ref_ema)
            and (c[t - 1] >= prev_trail_ref)
        )

        if (hit_stop_now or hit_trail_exit or (in_active_trade and long_signal)) and (not math.isnan(trade_r)) and trade_r > 0:
            core_exit_price = active_bt_stop if hit_stop_now else float(c[t])
            core_r = (core_exit_price - trade_entry) / trade_r
            if hit_5r:
                realized_r = 0.15 * 3.0 + 0.15 * 5.0 + 0.70 * max(0.0, core_r)
            elif hit_3r:
                realized_r = 0.15 * 3.0 + 0.85 * max(0.0, core_r)
            else:
                realized_r = core_r
            bt_total_trades += 1
            bt_net_r += realized_r
            if realized_r > 0:
                bt_wins += 1
            if not long_signal:
                in_active_trade = False

        if in_active_trade and (not hit_stop_now) and (not hit_trail_exit) and (not long_signal) and (not math.isnan(trade_r)) and trade_r > 0:
            if h[t] >= trade_entry + 3.0 * trade_r:
                hit_3r = True
            if h[t] >= trade_entry + 5.0 * trade_r:
                hit_5r = True

        if long_signal:
            sig_kind = "A+" if aplus_bonus else ("SETUP_A" if setup_a_reclaim else "SETUP_B")
            long_sig_bars.append((t, sig_kind))
            last_long_bar = t
            avwap_cycle_used = True
            in_active_trade = True
            trade_entry = float(c[t])
            trade_stop = float(active_lod)
            trade_r = max(float(c[t] - active_lod), 1e-4)
            hit_3r = False
            hit_5r = False

        if short_signal:
            last_short_bar = t

        last_state = {
            "active_avwap": active_avwap,
            "active_prior_base": active_prior_base,
            "active_lod": active_lod,
            "ivwap": ivwap,
            "e9_t": e9_t,
            "f_e9": f_e9,
            "long_signal": long_signal,
            "short_signal": short_signal,
            "aplus_long": long_signal and aplus_bonus,
            "reclaim_long": long_signal and (not aplus_bonus) and setup_a_reclaim,
            "bounce_long": long_signal and (not aplus_bonus) and (not setup_a_reclaim) and setup_b_bounce,
            "wide_stop_candidate": raw_long_no_stop and (not tight_stop_ok) and cycle_ok,
            "f_leading": f_leading,
            "mom_leader_ok": mom_leader_ok,
            "liq_ok": liq_ok,
            "adr_ok": adr_ok,
            "anti_para_ok": anti_para_ok,
            "rs_ok": rs_ok,
            "near_prior_base": near_prior_base,
            "confluence_3way": confluence_3way,
            "sig_rs_approx": sig_rs_approx,
            "f_p3m": f_p3m,
            "f_p6m": f_p6m,
            "f_p1y": f_p1y,
            "f_adr": f_adr,
            "f_dol_vol": f_dol_vol,
            "cr_t": cr_t,
            "sig_clst_pct": sig_clst_pct,
            "sig_clst_abr": sig_clst_abr,
            "sig_ext9_abr": sig_ext9_abr,
            "stop_lod_pct": stop_lod_pct,
            "stop_in_adr": stop_in_adr,
            "max_pos_pct": max_pos_pct,
            "is_confirmed_bar": not is_last_unconfirmed,
            "d_live_i": d_live_i,
        }

    if not last_state or not last_state["adr_ok"]:
        return None

    st = last_state
    close_now = float(c[-1])
    lod_now = float(st["active_lod"])
    avwap_now = float(st["active_avwap"])
    d_live_i = st["d_live_i"]

    dist_avwap_pct = ((close_now / avwap_now - 1.0) * 100.0) if (not math.isnan(avwap_now) and avwap_now > 0) else math.nan
    d_e9_live = float(d_struct["e9"][d_live_i])
    d_e21_live = float(d_struct["e21"][d_live_i])
    d_e50_live = float(d_struct["e50"][d_live_i])
    dist_d9 = ((close_now / d_e9_live - 1.0) * 100.0) if (not math.isnan(d_e9_live) and d_e9_live > 0) else math.nan

    trig_candidates = [close_now]
    if not math.isnan(st["e9_t"]):
        trig_candidates.append(float(st["e9_t"]))
    if cfg.use_avwap_break and not math.isnan(avwap_now):
        trig_candidates.append(avwap_now)
    if (not is_daily_tf) and use_daily_anchor_on_intra and not math.isnan(st["f_e9"]):
        trig_candidates.append(float(st["f_e9"]))
    if (not is_daily_tf) and cfg.require_vwap_intra and not math.isnan(st["ivwap"]):
        trig_candidates.append(float(st["ivwap"]))
    if (not is_daily_tf) and cfg.require_prev_high and n >= 2:
        trig_candidates.append(float(h[-2]))
    tick_step = 1.0 if ccy in ("JPY", "KRW") else 0.01
    next_trigger_px = max(trig_candidates) + tick_step
    dist_to_trig_pct = max(0.0, (next_trigger_px / close_now - 1.0) * 100.0) if close_now > 0 else math.nan

    is_top_leader = (
        st["f_leading"]
        and bool(d_struct["e50_up"][d_live_i])
        and st["mom_leader_ok"]
        and st["liq_ok"]
        and st["adr_ok"]
        and st["anti_para_ok"]
        and st["rs_ok"]
    )
    in_pullback_zone = is_top_leader and (
        ((not math.isnan(avwap_now)) and close_now <= avwap_now * 1.015)
        or ((not math.isnan(d_e9_live)) and close_now <= d_e9_live * 1.012)
        or ((not math.isnan(d_e21_live)) and close_now <= d_e21_live * 1.02)
    ) and (close_now >= d_e50_live * 0.99 if not math.isnan(d_e50_live) else True)

    bars_since_long = (n - 1 - long_sig_bars[-1][0]) if long_sig_bars else None
    recent_sig_kind = long_sig_bars[-1][1] if long_sig_bars else None

    category = "NONE"
    badge = ""
    priority = 0

    if st["aplus_long"]:
        category = "BUY_APLUS"
        badge = "KAUF A+ (3-Way Confluence)"
        priority = 100
    elif st["reclaim_long"]:
        category = "BUY_SETUP_A"
        badge = "KAUF SETUP A (9 + AVWAP Reclaim)"
        priority = 90
    elif st["bounce_long"]:
        category = "BUY_SETUP_B"
        badge = "KAUF SETUP B (21/50 Bounce)"
        priority = 85
    elif st["wide_stop_candidate"]:
        category = "WIDE_STOP"
        badge = "TRIGGER DA – Stop > Max ADR (Intraday timen!)"
        priority = 75
    elif bars_since_long is not None and 1 <= bars_since_long <= 2 and in_active_trade:
        category = "RECENT_BUY"
        badge = f"FRISCH ({recent_sig_kind} vor {bars_since_long} {'Tag' if is_daily_tf else 'Kerz.'})"
        priority = 70
    elif cfg.include_shorts and st["short_signal"]:
        category = "SHORT_NOW"
        badge = "SHORT (Pullback Reject)"
        priority = 65
    elif in_pullback_zone:
        category = "PULLBACK_WATCH"
        badge = "PULLBACK-ZONE (Bereit für Reclaim!)"
        priority = 50
    elif is_top_leader:
        category = "LEADING_EXT"
        badge = "LEADING (Warten auf Pullback)"
        priority = 20

    if category == "NONE":
        return None

    cur_r_mult = ((close_now - trade_entry) / trade_r) if (in_active_trade and not math.isnan(trade_r) and trade_r > 0) else math.nan
    eff_stop = trade_stop if (category == "RECENT_BUY" and in_active_trade and not math.isnan(trade_stop)) else lod_now
    eff_entry = trade_entry if (category == "RECENT_BUY" and in_active_trade and not math.isnan(trade_entry)) else close_now
    eff_stop_pct = ((eff_entry - eff_stop) / eff_entry * 100.0) if (eff_entry > eff_stop and eff_entry > 0) else st["stop_lod_pct"]
    eff_stop_adr = (eff_stop_pct / st["f_adr"]) if (eff_stop_pct is not None and not math.isnan(eff_stop_pct) and not math.isnan(st["f_adr"]) and st["f_adr"] > 0) else st["stop_in_adr"]

    risk_per_share_local = max(eff_entry - eff_stop, 1e-4) if eff_entry > eff_stop else math.nan
    target_3r = (eff_entry + 3.0 * risk_per_share_local) if not math.isnan(risk_per_share_local) else math.nan
    target_5r = (eff_entry + 5.0 * risk_per_share_local) if not math.isnan(risk_per_share_local) else math.nan

    # Währungsbereinigte Stückzahl & USD-Positionsgröße!
    risk_usd = cfg.account_size * (cfg.risk_pct / 100.0)
    risk_per_share_usd = risk_per_share_local * fx_to_usd if not math.isnan(risk_per_share_local) else math.nan
    raw_shares = int(risk_usd / risk_per_share_usd) if (not math.isnan(risk_per_share_usd) and risk_per_share_usd > 0) else 0
    pos_value_usd = raw_shares * eff_entry * fx_to_usd
    pos_pct = (pos_value_usd / cfg.account_size * 100.0) if cfg.account_size > 0 else 0.0

    bt_win_rate = (bt_wins * 100.0 / bt_total_trades) if bt_total_trades > 0 else math.nan

    rs_score = st["sig_rs_approx"] if not math.isnan(st["sig_rs_approx"]) else 50.0
    stop_adr_val = eff_stop_adr if (eff_stop_adr is not None and not math.isnan(eff_stop_adr)) else 1.5
    clst_val = st["sig_clst_abr"] if not math.isnan(st["sig_clst_abr"]) else 3.0
    trig_proximity_bonus = max(0.0, (3.0 - dist_to_trig_pct)) * 6.0 if (category == "PULLBACK_WATCH" and not math.isnan(dist_to_trig_pct)) else 0.0
    quality_score = round(
        priority * 10.0
        + rs_score * 0.65
        + max(0.0, (1.5 - stop_adr_val)) * 20.0
        + max(0.0, (3.0 - clst_val)) * 5.0
        + trig_proximity_bonus
        + (12.0 if st["near_prior_base"] else 0.0)
        + (8.0 if st["confluence_3way"] else 0.0),
        1,
    )

    digits_p = 0 if ccy in ("JPY", "KRW") else (1 if ccy == "GBX" else 2)

    def _clean(val: float, digits: int = 2) -> float | None:
        if val is None or math.isnan(val) or math.isinf(val):
            return None
        return round(float(val), digits)

    bar_ts = df_chart.index[-1]
    bar_time_str = bar_ts.strftime("%Y-%m-%d %H:%M") if not is_daily_tf else bar_ts.strftime("%Y-%m-%d")

    return {
        "symbol": meta.get("display_ticker", symbol),
        "yf_symbol": symbol,
        "company_name": meta.get("company_name", "") or symbol,
        "tv_symbol": tv_symbol,
        "exchange": meta.get("exchange", ""),
        "country": meta.get("country", ""),
        "country_flag": meta.get("country_flag", "🌍"),
        "region": region,
        "currency": ccy,
        "ccy_sym": ccy_sym,
        "fx_to_usd": fx_to_usd,
        "sector": meta.get("sector", "") or "N/A",
        "industry": meta.get("industry", "") or "N/A",
        "timeframe": tf_tag,
        "tf_raw": tf,
        "bar_time": bar_time_str,
        "is_confirmed": bool(st["is_confirmed_bar"]),
        "category": category,
        "badge": badge,
        "priority": priority,
        "quality_score": quality_score,
        "price": _clean(close_now, digits_p),
        "entry_price": _clean(eff_entry, digits_p),
        "stop_lod": _clean(eff_stop, digits_p),
        "stop_pct": _clean(eff_stop_pct, 2),
        "stop_adr": _clean(eff_stop_adr, 2),
        "cur_r_mult": _clean(cur_r_mult, 2),
        "trigger_price": _clean(next_trigger_px, digits_p),
        "dist_to_trigger_pct": _clean(dist_to_trig_pct, 2),
        "target_3r": _clean(target_3r, digits_p),
        "target_5r": _clean(target_5r, digits_p),
        "shares": raw_shares,
        "pos_value_usd": _clean(pos_value_usd, 0),
        "pos_pct_account": _clean(pos_pct, 1),
        "rs_score": _clean(st["sig_rs_approx"], 1),
        "adr_pct": _clean(st["f_adr"], 2),
        "dol_vol_m": _clean(st["f_dol_vol"] / 1e6 if not math.isnan(st["f_dol_vol"]) else math.nan, 1),
        "perf_3m": _clean(st["f_p3m"], 1),
        "perf_6m": _clean(st["f_p6m"], 1),
        "avwap": _clean(avwap_now, digits_p),
        "dist_avwap_pct": _clean(dist_avwap_pct, 2),
        "near_prior_base": bool(st["near_prior_base"]),
        "confluence_3way": bool(st["confluence_3way"]),
        "dist_d9_pct": _clean(dist_d9, 2),
        "cluster_abr": _clean(st["sig_clst_abr"], 2),
        "closing_range_pct": _clean(st["cr_t"], 1),
        "bt_trades": bt_total_trades,
        "bt_winrate": _clean(bt_win_rate, 0),
        "bt_net_r": _clean(bt_net_r, 1),
    }


class WorldLukMarketScanner:
    def __init__(self) -> None:
        self._daily_cache: dict[str, tuple[float, pd.DataFrame]] = {}
        self._daily_ttl = 900.0
        self._kr_kq_resolved: dict[str, str] = {}

    def fetch_world_candidates(self, cfg: WorldLukConfig) -> tuple[list[dict[str, Any]], int]:
        min_vol_usd = max(8.0, cfg.min_dol_vol_m * 0.65) * 1e6
        min_adr_pre = max(2.5, cfg.min_adr_pct * 0.78)
        min_mom_pre = max(0.0, cfg.min_mom_3m6m - 7.0)

        if cfg.region_filter in ("EUROPE", "ASIA_PAC", "AMERICAS_EX_US"):
            markets = list({v[2] for v in COUNTRY_INFO.values() if v[1] == cfg.region_filter})
        else:
            markets = ALL_WORLD_MARKETS

        payload = {
            "filter": [
                {"left": "type", "operation": "in_range", "right": ["stock"]},
                {"left": "is_primary", "operation": "equal", "right": True},
                {"left": "exchange", "operation": "in_range", "right": PRIMARY_EXCHANGES},
                {"left": "Value.Traded", "operation": "greater", "right": min_vol_usd},
            ],
            "options": {"lang": "en"},
            "markets": markets,
            "symbols": {"query": {"types": []}, "tickers": []},
            "columns": [
                "name",
                "description",
                "exchange",
                "country",
                "close",
                "currency",
                "Value.Traded",
                "Perf.3M",
                "Perf.6M",
                "ADR",
                "Volatility.M",
                "EMA50",
                "sector",
                "industry",
                "market_cap_basic",
            ],
            "sort": {"sortBy": "Value.Traded", "sortOrder": "desc"},
            "range": [0, 3500],
        }
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
            "Origin": "https://www.tradingview.com",
            "Referer": "https://www.tradingview.com/",
        }
        resp = httpx.post("https://scanner.tradingview.com/global/scan", json=payload, headers=headers, timeout=25.0)
        resp.raise_for_status()
        rows = resp.json().get("data", [])
        total_liquid = len(rows)

        # Echtes globales IBD-Perzentil-RS (1–99) über alle ~1.320 liquiden Welt-Aktien!
        rs_raw_map: dict[str, float] = {}
        for item in rows:
            tsym = item.get("s", "")
            d = item.get("d", [])
            if len(d) >= 9 and tsym:
                p3 = float(d[7]) if d[7] is not None else 0.0
                p6 = float(d[8]) if d[8] is not None else p3
                rs_raw_map[tsym] = 0.55 * p3 + 0.45 * p6
        sorted_rs = sorted(rs_raw_map.keys(), key=lambda k: rs_raw_map[k])
        n_rs = max(1, len(sorted_rs) - 1)
        ibd_rs_lookup: dict[str, float] = {
            k: round(1.0 + 98.0 * idx / n_rs, 1) for idx, k in enumerate(sorted_rs)
        }

        long_cands: list[dict[str, Any]] = []
        short_cands: list[dict[str, Any]] = []

        for item in rows:
            tv_sym = item.get("s", "")
            d = item.get("d", [])
            if len(d) < 15:
                continue
            name, desc, exch, country, close_p, ccy, val_traded, p3m, p6m, tv_adr, vol_m, ema50, sector, industry, mcap = d
            if not name or not close_p or "/" in str(name):
                continue
            close_f = float(close_p)
            tv_adr_pct = (float(tv_adr) / close_f * 100.0) if (tv_adr is not None and close_f > 0) else 0.0
            est_adr_pct = max(tv_adr_pct, float(vol_m or 0.0))
            if cfg.min_adr_pct > 0 and est_adr_pct < min_adr_pre:
                continue

            c_flag, reg_grp, _ = COUNTRY_INFO.get(country, ("🌍", "EUROPE", ""))
            if cfg.region_filter != "ALL" and reg_grp != cfg.region_filter:
                continue

            yf_sym = tv_to_yf_world(str(name), str(exch), str(country))
            yf_sym = self._kr_kq_resolved.get(yf_sym, yf_sym)

            p3 = float(p3m) if p3m is not None else -999.0
            p6 = float(p6m) if p6m is not None else -999.0
            e50 = float(ema50) if ema50 is not None else 0.0

            entry = {
                "display_ticker": str(name),
                "company_name": str(desc or name),
                "yf_symbol": yf_sym,
                "tv_symbol": tv_sym,
                "exchange": str(exch),
                "country": str(country),
                "country_flag": c_flag,
                "region": reg_grp,
                "currency": str(ccy or "USD"),
                "sector": sector,
                "industry": industry,
                "market_cap": mcap,
                "est_dol_vol": float(val_traded or 0),
                "pre_mom": max(p3, p6),
                "ibd_rs": ibd_rs_lookup.get(tv_sym),
            }

            if (p3 >= min_mom_pre or p6 >= min_mom_pre) and (e50 == 0.0 or close_f >= e50 * 0.93):
                long_cands.append(entry)
            elif cfg.include_shorts and e50 > 0 and close_f < e50 * 0.99:
                short_cands.append(entry)

        long_cands.sort(key=lambda x: (x["pre_mom"], x["est_dol_vol"]), reverse=True)
        selected = long_cands[: cfg.max_candidates]
        if cfg.include_shorts and len(selected) < cfg.max_candidates:
            rem = max(25, cfg.max_candidates - len(selected))
            short_cands.sort(key=lambda x: x["est_dol_vol"], reverse=True)
            selected.extend(short_cands[: min(rem, 40)])

        return selected, total_liquid

    @staticmethod
    def _extract_ticker_df(raw: pd.DataFrame, ticker: str, single_mode: bool) -> pd.DataFrame | None:
        try:
            if single_mode:
                sub = raw.copy()
                if isinstance(sub.columns, pd.MultiIndex):
                    if ticker in sub.columns.get_level_values(0):
                        sub = sub[ticker]
                    else:
                        sub.columns = sub.columns.get_level_values(-1)
            else:
                if not isinstance(raw.columns, pd.MultiIndex) or ticker not in raw.columns.get_level_values(0):
                    return None
                sub = raw[ticker].copy()
            sub = sub[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "High", "Low", "Close"])
            return sub if len(sub) >= 25 else None
        except Exception:
            return None

    def _download_daily_cached(self, candidates: list[dict[str, Any]], idx_syms: list[str], force_refresh: bool = False) -> dict[str, pd.DataFrame]:
        now = time.time()
        result: dict[str, pd.DataFrame] = {}
        missing: list[str] = []

        all_syms = list(dict.fromkeys(idx_syms + [c["yf_symbol"] for c in candidates]))
        for s in all_syms:
            if not force_refresh and s in self._daily_cache:
                ts, df = self._daily_cache[s]
                if now - ts < self._daily_ttl:
                    result[s] = df
                    continue
            missing.append(s)

        if missing:
            chunk_size = 110
            for i in range(0, len(missing), chunk_size):
                chunk = missing[i : i + chunk_size]
                raw = yf.download(chunk, period="2y", interval="1d", progress=False, group_by="ticker", auto_adjust=True, threads=True)
                if raw is not None and not raw.empty:
                    single = len(chunk) == 1
                    for sym in chunk:
                        sub = self._extract_ticker_df(raw, sym, single)
                        if sub is not None:
                            self._daily_cache[sym] = (now, sub)
                            result[sym] = sub

            # Korea KOSDAQ Fallback (.KS -> .KQ)
            kr_missing = [s for s in missing if s.endswith(".KS") and s not in result]
            if kr_missing:
                kq_list = [s[:-3] + ".KQ" for s in kr_missing]
                raw_kq = yf.download(kq_list, period="2y", interval="1d", progress=False, group_by="ticker", auto_adjust=True, threads=True)
                if raw_kq is not None and not raw_kq.empty:
                    single = len(kq_list) == 1
                    for orig_ks, kq_sym in zip(kr_missing, kq_list):
                        sub = self._extract_ticker_df(raw_kq, kq_sym, single)
                        if sub is not None:
                            self._kr_kq_resolved[orig_ks] = kq_sym
                            self._daily_cache[kq_sym] = (now, sub)
                            result[kq_sym] = sub
                            for c in candidates:
                                if c["yf_symbol"] == orig_ks:
                                    c["yf_symbol"] = kq_sym
        return result

    def _download_intraday(self, symbols: list[str], tf: str) -> dict[str, pd.DataFrame]:
        period_map = {"1h": "60d", "15m": "20d", "5m": "10d"}
        period = period_map.get(tf, "20d")
        result: dict[str, pd.DataFrame] = {}
        chunk_size = 100
        for i in range(0, len(symbols), chunk_size):
            chunk = symbols[i : i + chunk_size]
            raw = yf.download(chunk, period=period, interval=tf, progress=False, group_by="ticker", auto_adjust=True, prepost=False, threads=True)
            if raw is None or raw.empty:
                continue
            single = len(chunk) == 1
            for sym in chunk:
                sub = self._extract_ticker_df(raw, sym, single)
                if sub is not None:
                    result[sym] = sub
        return result

    def run_scan(self, timeframes: list[str], cfg: WorldLukConfig, force_refresh_daily: bool = False) -> dict[str, Any]:
        t0 = time.time()
        candidates, total_liquid = self.fetch_world_candidates(cfg)

        b_sym = cfg.bench_sym.split(":")[-1]
        i_sym = cfg.breadth_sym.split(":")[-1]
        s_sym = cfg.sector_sym.split(":")[-1]
        idx_syms = list(dict.fromkeys([b_sym, i_sym, s_sym]))

        daily_dfs = self._download_daily_cached(candidates, idx_syms, force_refresh=force_refresh_daily)

        if b_sym not in daily_dfs:
            raise RuntimeError(f"Welt-Benchmark ({b_sym}) konnte nicht geladen werden.")

        bench_d = compute_index_daily(daily_dfs[b_sym])
        iwm_d = compute_index_daily(daily_dfs[i_sym]) if i_sym in daily_dfs else bench_d
        sec_d = compute_index_daily(daily_dfs[s_sym]) if s_sym in daily_dfs else bench_d

        d_structs: dict[str, dict[str, Any]] = {}
        valid_candidates: list[dict[str, Any]] = []
        for cand in candidates:
            sym = cand["yf_symbol"]
            if sym in daily_dfs and len(daily_dfs[sym]) >= 160:
                fx = FX_TO_USD.get(cand["currency"], 1.0)
                d_structs[sym] = compute_daily_structure(daily_dfs[sym], cfg.d_swing_l, cfg.d_swing_r, cfg.keep_major, fx_to_usd=fx)
                valid_candidates.append(cand)

        valid_syms = [c["yf_symbol"] for c in valid_candidates]
        all_results: list[dict[str, Any]] = []

        for tf in timeframes:
            chart_dfs = daily_dfs if tf == "1d" else self._download_intraday(valid_syms, tf)
            for cand in valid_candidates:
                sym = cand["yf_symbol"]
                df_c = chart_dfs.get(sym)
                if df_c is None:
                    continue
                res = evaluate_world_symbol(
                    symbol=sym,
                    tv_symbol=cand["tv_symbol"],
                    meta=cand,
                    df_chart=df_c,
                    tf=tf,
                    d_struct=d_structs[sym],
                    bench_d=bench_d,
                    iwm_d=iwm_d,
                    sec_d=sec_d,
                    cfg=cfg,
                )
                if res is not None:
                    all_results.append(res)

        all_results.sort(key=lambda x: (x["priority"], x["quality_score"]), reverse=True)

        bc, be9, be21, be50 = (
            float(bench_d["close"][-1]),
            float(bench_d["e9"][-1]),
            float(bench_d["e21"][-1]),
            float(bench_d["e50"][-1]),
        )
        ic, ie50 = float(iwm_d["close"][-1]), float(iwm_d["e50"][-1])
        sc, se9, se21, se50 = (
            float(sec_d["close"][-1]),
            float(sec_d["e9"][-1]),
            float(sec_d["e21"][-1]),
            float(sec_d["e50"][-1]),
        )

        if cfg.mkt_mode == "off":
            mkt_ok = True
        elif cfg.mkt_mode == "strict":
            mkt_ok = bc > be50
        else:
            mkt_ok = (bc > be50) or (bc > be9)

        elapsed = round(time.time() - t0, 1)
        counts = {
            "buy_now": sum(1 for r in all_results if r["category"] in ("BUY_APLUS", "BUY_SETUP_A", "BUY_SETUP_B")),
            "aplus": sum(1 for r in all_results if r["category"] == "BUY_APLUS"),
            "wide_stop": sum(1 for r in all_results if r["category"] == "WIDE_STOP"),
            "recent_buy": sum(1 for r in all_results if r["category"] == "RECENT_BUY"),
            "pullback_watch": sum(1 for r in all_results if r["category"] == "PULLBACK_WATCH"),
            "shorts": sum(1 for r in all_results if r["category"] == "SHORT_NOW"),
            "leading_other": sum(1 for r in all_results if r["category"] == "LEADING_EXT"),
        }

        if len(self._daily_cache) > 250:
            self._daily_cache.clear()
        gc.collect()

        open_regions = [reg for reg in ("ASIA_PAC", "EUROPE", "AMERICAS_EX_US") if is_region_market_open(reg)]

        return {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "utc_time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "open_regions": open_regions,
            "elapsed_sec": elapsed,
            "timeframes": timeframes,
            "universe_stats": {
                "total_liquid_world": total_liquid,
                "deep_scanned": len(valid_candidates),
                "matches_total": len(all_results),
            },
            "counts": counts,
            "market_regime": {
                "bench_sym": b_sym,
                "bench_close": round(bc, 2),
                "bench_above_9": bc >= be9,
                "bench_above_21": bc >= be21,
                "bench_above_50": bc >= be50,
                "mkt_filter_ok": mkt_ok,
                "iwm_sym": i_sym,
                "iwm_close": round(ic, 2),
                "iwm_above_50": ic >= ie50,
                "sec_sym": s_sym,
                "sec_close": round(sc, 2),
                "sec_above_9": sc >= se9,
                "sec_above_21": sc >= se21,
                "sec_above_50": sc >= se50,
            },
            "results": all_results,
        }
