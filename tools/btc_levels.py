#!/usr/bin/env python3
"""
BTC higher-timeframe levels
===========================
Pulls Binance spot candles and computes the reference levels used for
HTF-structure -> LTF-execution trading: period opens, prior period
highs/lows, anchored VWAPs, prior-week volume profile (POC / VAH / VAL),
daily swing structure, 200D SMA and a 4h RVWAP read.

Usage:
    python tools/btc_levels.py                     # print JSON
    python tools/btc_levels.py --out levels.json   # write JSON file
    python tools/btc_levels.py --symbol ETHUSDT
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import requests

from signals.indicators.rvwap import (
    rvwap, rvwap_deviation, rvwap_zscore, efficiency_score, generate_signal,
)

# Binance's public market-data host: same /api/v3 endpoints as api.binance.com,
# but reachable from regions where api.binance.com answers 451.
BASE = "https://data-api.binance.vision"


def klines(symbol: str, interval: str, limit: int, base: str = BASE) -> pd.DataFrame:
    r = requests.get(f"{base}/api/v3/klines",
                     params={"symbol": symbol, "interval": interval, "limit": limit},
                     timeout=20)
    r.raise_for_status()
    df = pd.DataFrame(r.json(), columns=[
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"])
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df["t"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    return df[["t", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def anchored_vwap(h1: pd.DataFrame, since: pd.Timestamp):
    seg = h1[h1["t"] >= since]
    if seg.empty or h1["t"].iloc[0] > since:
        return None  # not enough hourly history to cover the anchor
    tp = (seg["high"] + seg["low"] + seg["close"]) / 3
    return float((tp * seg["volume"]).sum() / seg["volume"].sum())


def volume_profile(seg: pd.DataFrame, bins: int = 120, va: float = 0.70):
    """Approximate profile from candles: each candle's volume spread evenly
    over its high-low range. Returns (POC, VAH, VAL)."""
    lo, hi = seg["low"].min(), seg["high"].max()
    edges = np.linspace(lo, hi, bins + 1)
    vol = np.zeros(bins)
    for l, h, v in zip(seg["low"], seg["high"], seg["volume"]):
        a = max(0, np.searchsorted(edges, l, side="right") - 1)
        b = min(bins - 1, np.searchsorted(edges, h, side="left") - 1)
        b = max(a, b)
        vol[a:b + 1] += v / (b - a + 1)
    poc = int(vol.argmax())
    lo_i = hi_i = poc
    total, acc = vol.sum(), vol[poc]
    while acc < va * total and (lo_i > 0 or hi_i < bins - 1):
        up = vol[hi_i + 1] if hi_i < bins - 1 else -1
        dn = vol[lo_i - 1] if lo_i > 0 else -1
        if up >= dn:
            hi_i += 1
            acc += up
        else:
            lo_i -= 1
            acc += dn
    mid = (edges[:-1] + edges[1:]) / 2
    return float(mid[poc]), float(edges[hi_i + 1]), float(edges[lo_i])


def swings(d1: pd.DataFrame, k: int = 2):
    """Confirmed daily fractal pivots (k bars each side)."""
    highs, lows = [], []
    for i in range(k, len(d1) - k):
        h, l = d1["high"].iloc[i], d1["low"].iloc[i]
        if h == d1["high"].iloc[i - k:i + k + 1].max():
            highs.append({"price": round(float(h), 2), "date": d1["t"].iloc[i].strftime("%Y-%m-%d")})
        if l == d1["low"].iloc[i - k:i + k + 1].min():
            lows.append({"price": round(float(l), 2), "date": d1["t"].iloc[i].strftime("%Y-%m-%d")})
    return highs, lows


def bias_from(highs, lows):
    if len(highs) < 2 or len(lows) < 2:
        return "unclear"
    hh = highs[-1]["price"] > highs[-2]["price"]
    hl = lows[-1]["price"] > lows[-2]["price"]
    if hh and hl:
        return "bullish (higher high + higher low)"
    if not hh and not hl:
        return "bearish (lower high + lower low)"
    return "range (mixed swings)"


def atr(d1: pd.DataFrame, n: int = 14) -> float:
    prev = d1["close"].shift(1)
    tr = pd.concat([d1["high"] - d1["low"], (d1["high"] - prev).abs(),
                    (d1["low"] - prev).abs()], axis=1).max(axis=1)
    return float(tr.iloc[-n:].mean())


def compute(symbol: str = "BTCUSDT") -> dict:
    h1 = klines(symbol, "1h", 1000)
    h4 = klines(symbol, "4h", 300)
    d1 = klines(symbol, "1d", 400)
    w1 = klines(symbol, "1w", 60)
    mo = klines(symbol, "1M", 24)

    price = float(h1["close"].iloc[-1])
    day_ago = h1[h1["t"] <= h1["t"].iloc[-1] - pd.Timedelta(hours=24)]
    chg24 = (price / float(day_ago["close"].iloc[-1]) - 1) * 100 if not day_ago.empty else None

    L = []

    def add(label, value, kind, note=""):
        if value is not None and np.isfinite(value):
            L.append({"label": label, "price": round(float(value), 2), "kind": kind, "note": note})

    add("Daily open", d1["open"].iloc[-1], "open")
    add("Weekly open", w1["open"].iloc[-1], "open", "Monday 00:00 UTC")
    add("Monthly open", mo["open"].iloc[-1], "open")
    year = mo["t"].iloc[-1].year
    jan = mo[(mo["t"].dt.year == year) & (mo["t"].dt.month == 1)]
    if not jan.empty:
        add("Yearly open", jan["open"].iloc[0], "open")

    add("Prev day high", d1["high"].iloc[-2], "range")
    add("Prev day low", d1["low"].iloc[-2], "range")
    add("Prev week high", w1["high"].iloc[-2], "range")
    add("Prev week low", w1["low"].iloc[-2], "range")
    add("Prev month high", mo["high"].iloc[-2], "range")
    add("Prev month low", mo["low"].iloc[-2], "range")

    add("Weekly VWAP", anchored_vwap(h1, w1["t"].iloc[-1]), "vwap", "anchored at weekly open")
    add("Monthly VWAP", anchored_vwap(h1, mo["t"].iloc[-1]), "vwap", "anchored at monthly open")

    pw = h1[(h1["t"] >= w1["t"].iloc[-2]) & (h1["t"] < w1["t"].iloc[-1])]
    if len(pw) > 24:
        poc, vah, val = volume_profile(pw)
        note = "prior week, approx. from 1h candles"
        add("Prev week POC", poc, "profile", note)
        add("Prev week VAH", vah, "profile", note)
        add("Prev week VAL", val, "profile", note)

    if len(d1) >= 200:
        add("200D SMA", d1["close"].iloc[-200:].mean(), "ma")

    sh, sl = swings(d1.iloc[:-1])  # ignore today's unfinished candle
    if sh:
        add("Last swing high (D)", sh[-1]["price"], "swing", sh[-1]["date"])
    if sl:
        add("Last swing low (D)", sl[-1]["price"], "swing", sl[-1]["date"])

    hi, lo, cl, vo = (h4[c].to_numpy() for c in ["high", "low", "close", "volume"])
    rv = rvwap(hi, lo, cl, vo, 20)
    dev = rvwap_deviation(cl, rv)
    z = rvwap_zscore(dev, 20)
    add("4h RVWAP (20)", rv[-1], "vwap", "rolling fair value")

    L.sort(key=lambda x: -x["price"])
    return {
        "symbol": symbol,
        "asof": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "Binance spot candles via data-api.binance.vision",
        "price": round(price, 2),
        "change24h": round(chg24, 2) if chg24 is not None else None,
        "atr14d": round(atr(d1.iloc[:-1]), 2),
        "structure": {
            "bias": bias_from(sh, sl),
            "position": (
                "below last daily swing low (structure broken down)" if sl and price < sl[-1]["price"]
                else "above last daily swing high (structure broken up)" if sh and price > sh[-1]["price"]
                else "inside last daily swing range"
            ),
            "swingHighs": sh[-3:],
            "swingLows": sl[-3:],
        },
        "rvwap4h": {
            "value": round(float(rv[-1]), 2),
            "deviationPct": round(float(dev[-1]), 3),
            "z": round(float(z[-1]), 2),
            "signal": generate_signal(float(z[-1])),
            "efficiency": efficiency_score(dev, z, vo, 50),
        },
        "levels": L,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--out", help="write JSON here instead of stdout")
    a = ap.parse_args()
    data = compute(a.symbol)
    text = json.dumps(data, indent=2)
    if a.out:
        Path(a.out).write_text(text)
        print(f"wrote {a.out}: {a.symbol} {data['price']} | {len(data['levels'])} levels | {data['structure']['bias']}")
    else:
        print(text)


if __name__ == "__main__":
    main()
