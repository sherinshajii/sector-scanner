import io
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf

BENCH = "^NSEI"

# name: (index ticker, NSE csv slug, fallback stocks if the NSE download fails)
SECTORS = {
    "Bank":     ("^NSEBANK", "bank",    ["HDFCBANK", "ICICIBANK", "SBIN", "AXISBANK", "KOTAKBANK", "INDUSINDBK"]),
    "IT":       ("^CNXIT", "it",      ["TCS", "INFY", "HCLTECH", "WIPRO", "TECHM", "LTIM"]),
    "Pharma":   ("^CNXPHARMA", "pharma",  ["SUNPHARMA", "CIPLA", "DRREDDY", "DIVISLAB", "LUPIN", "AUROPHARMA"]),
    "Auto":     ("^CNXAUTO", "auto",    ["MARUTI", "M&M", "TATAMOTORS", "BAJAJ-AUTO", "EICHERMOT", "HEROMOTOCO"]),
    "Metal":    ("^CNXMETAL", "metal",   ["TATASTEEL", "JSWSTEEL", "HINDALCO", "VEDL", "JINDALSTEL", "NMDC"]),
    "FMCG":     ("^CNXFMCG", "fmcg",    ["HINDUNILVR", "ITC", "NESTLEIND", "BRITANNIA", "DABUR", "TATACONSUM"]),
    "Energy":   ("^CNXENERGY", "energy",  ["RELIANCE", "ONGC", "NTPC", "POWERGRID", "BPCL", "COALINDIA"]),
    "Realty":   ("^CNXREALTY", "realty",  ["DLF", "GODREJPROP", "OBEROIRLTY", "PRESTIGE", "PHOENIXLTD", "LODHA"]),
    "Infra":    ("^CNXINFRA", "infra",   ["LT", "ADANIPORTS", "ULTRACEMCO", "GRASIM", "BHARTIARTL", "SIEMENS"]),
    "PSU Bank": ("^CNXPSUBANK", "psubank", ["SBIN", "BANKBARODA", "PNB", "CANBK", "UNIONBANK", "BANKINDIA"]),
    "Fin Svc":  ("^CNXFIN", "finance",     ["BAJFINANCE", "BAJAJFINSV", "HDFCBANK", "ICICIBANK", "SBILIFE", "CHOLAFIN"]),
    "Media":    ("^CNXMEDIA", "media",   ["ZEEL", "SUNTV", "PVRINOX", "NETWORK18", "TV18BRDCST", "SAREGAMA"]),
}


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def hist(ticker):
    df = yf.Ticker(ticker).history(period="2y", auto_adjust=True)
    return df["Close"].dropna() if not df.empty else pd.Series(dtype=float)


def ret(s, n):
    return (s.iloc[-1] / s.iloc[-n - 1] - 1) * 100


def constituents(slug, fallback):
    try:
        r = requests.get(f"https://www.niftyindices.com/IndexConstituent/ind_nifty{slug}list.csv",
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        r.raise_for_status()
        syms = pd.read_csv(io.StringIO(r.text))["Symbol"].dropna().str.strip().tolist()
        return syms if syms else fallback
    except Exception as e:
        print(f"{slug}: using fallback list ({e})")
        return fallback


def load_prices(symbols):
    tk = [f"{x}.NS" for x in sorted(set(symbols))]
    return yf.download(tk, period="1y", progress=False, auto_adjust=True, threads=True)["Close"]


def breadth(stocks, px):
    a50, a200, n = 0, 0, 0
    for x in stocks:
        c = px[f"{x}.NS"].dropna() if f"{x}.NS" in px.columns else pd.Series(dtype=float)
        if len(c) < 60:
            continue
        n += 1
        a50 += c.iloc[-1] > ema(c, 50).iloc[-1]
        if len(c) >= 200:
            a200 += c.iloc[-1] > ema(c, 200).iloc[-1]
    if n == 0:
        return np.nan, np.nan, 0
    return round(100 * a50 / n), round(100 * a200 / n), n


def analyze():
    bench = hist(BENCH)
    cons = {n: constituents(slug, fb) for n, (_, slug, fb) in SECTORS.items()}
    px = load_prices([x for v in cons.values() for x in v])
    rows = []
    for name, (idx, _, _) in SECTORS.items():
        s = hist(idx)
        if len(s) < 210:
            continue
        s = s.reindex(bench.index).ffill().dropna()
        b = bench.reindex(s.index)
        ratio = s / b
        rs = {p: ret(s, n) - ret(b, n) for p, n in (("1m", 21), ("3m", 63), ("6m", 126))}
        e50, e200 = ema(s, 50), ema(s, 200)
        rr = 100 * ratio / ema(ratio, 63)
        mom = 100 * rr / rr.shift(10)
        quad = ("Leading" if mom.iloc[-1] >= 100 else "Weakening") if rr.iloc[-1] >= 100 else ("Improving" if mom.iloc[-1] >= 100 else "Lagging")
        rs_ser = rsi(s)
        cross = ((s > e50) & (s.shift(1) <= e50.shift(1))).tail(20).any()
        b50, b200, n_st = breadth(cons[name], px)
        rows.append({
            "sector": name,
            "close": round(s.iloc[-1], 2),
            "rs_1m": round(rs["1m"], 2), "rs_3m": round(rs["3m"], 2), "rs_6m": round(rs["6m"], 2),
            "rs_blend": (rs["1m"] + rs["3m"] + rs["6m"]) / 3,
            "above_50": bool(s.iloc[-1] > e50.iloc[-1]),
            "above_200": bool(s.iloc[-1] > e200.iloc[-1]),
            "golden": bool(e50.iloc[-1] > e200.iloc[-1]),
            "rsi": round(rs_ser.iloc[-1], 1),
            "rsi_rising": bool(rs_ser.iloc[-1] > rs_ser.iloc[-6]),
            "quadrant": quad,
            "recent_cross": bool(cross),
            "rs_rising": bool(ratio.iloc[-1] > ema(ratio, 50).iloc[-1]),
            "breadth": b50,
            "breadth200": b200,
            "stocks": n_st,
        })
    df = pd.DataFrame(rows)
    df["rs_rank"] = df["rs_blend"].rank(pct=True)

    def score(r):
        sc = r.rs_rank * 35
        sc += 10 * r.above_50 + 10 * r.above_200 + 5 * r.golden
        sc += 15 if 55 <= r.rsi <= 75 else 7 if (50 <= r.rsi < 55 or 75 < r.rsi <= 80) else 0
        sc += 0.15 * (r.breadth if not np.isnan(r.breadth) else 0)
        sc += 10 * r.rs_rising
        return round(sc, 1)

    def emerging(r):
        sc = 30 if r.quadrant == "Improving" else 15 if r.quadrant == "Leading" else 0
        sc += 20 if r.rs_1m > r.rs_3m / 3 else 0
        sc += 15 if (r.rsi_rising and r.rsi < 70) else 0
        sc += 15 if r.recent_cross else 0
        sc += 0.2 * (r.breadth if not np.isnan(r.breadth) else 0)
        return round(sc, 1)

    df["emerging"] = df.apply(emerging, axis=1)
    df["score"] = df.apply(score, axis=1)
    df["verdict"] = np.where((df.score >= 70) & (df.rs_3m > 0), "TRADE", np.where(df.score >= 50, "WATCH", "AVOID"))
    return df.drop(columns=["rs_blend", "rs_rank"]).sort_values("score", ascending=False).reset_index(drop=True)


CSS = """body{font-family:system-ui,sans-serif;background:#0f1117;color:#e6e6e6;margin:0;padding:16px}
h1{font-size:20px}table{border-collapse:collapse;width:100%;max-width:1100px}
th,td{padding:8px 10px;border-bottom:1px solid #2a2d36;text-align:right;font-size:14px}
th:first-child,td:first-child{text-align:left}th{color:#9aa0ae;font-weight:600}
.TRADE{color:#2ecc71;font-weight:700}.WATCH{color:#f1c40f;font-weight:700}.AVOID{color:#e74c3c;font-weight:700}
.pos{color:#2ecc71}.neg{color:#e74c3c}.wrap{overflow-x:auto}small{color:#8a8f9c}"""


def tick(v):
    return "✔" if v else "✘"


def cls(v):
    return "pos" if v >= 0 else "neg"


def render(df):
    up = df.sort_values("emerging", ascending=False).head(5)
    h = ["<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
         f"<title>Sector Scanner</title><style>{CSS}</style></head><body>",
         "<h1>NSE Sector Swing Scanner</h1>",
         f"<small>Updated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC · RS = sector return minus Nifty 50 return</small><br><br>",
         "<h1>Upcoming / Emerging Sectors</h1><div class='wrap'><table><tr><th>Sector</th><th>Emerging score</th><th>RRG quadrant</th><th>RS 1M</th><th>RSI</th><th>% stocks &gt;50EMA</th><th>Recent 50EMA cross</th></tr>"
         + "".join(f"<tr><td>{r.sector}</td><td>{r.emerging}</td><td>{r.quadrant}</td><td class='{cls(r.rs_1m)}'>{r.rs_1m}</td><td>{r.rsi}</td><td>{r.breadth}</td><td>{tick(r.recent_cross)}</td></tr>" for r in up.itertuples())
         + "</table></div><br><h1>Current Leaders</h1>"
         "<div class='wrap'><table><tr><th>Sector</th><th>Score</th><th>Verdict</th><th>RS 1M</th><th>RS 3M</th><th>RS 6M</th>"
         "<th>&gt;50EMA</th><th>&gt;200EMA</th><th>50&gt;200</th><th>RSI</th><th>RS rising</th><th>% &gt;50EMA</th><th>% &gt;200EMA</th><th>Stocks</th></tr>"]
    for r in df.itertuples():
        h.append(
            f"<tr><td>{r.sector}</td><td>{r.score}</td><td class='{r.verdict}'>{r.verdict}</td>"
            f"<td class='{cls(r.rs_1m)}'>{r.rs_1m}</td><td class='{cls(r.rs_3m)}'>{r.rs_3m}</td><td class='{cls(r.rs_6m)}'>{r.rs_6m}</td>"
            f"<td>{tick(r.above_50)}</td><td>{tick(r.above_200)}</td><td>{tick(r.golden)}</td>"
            f"<td>{r.rsi}</td><td>{tick(r.rs_rising)}</td><td>{r.breadth}</td><td>{r.breadth200}</td><td>{r.stocks}</td></tr>")
    h.append("</table></div><br><small>Educational use only, not financial advice.</small></body></html>")
    return "".join(h)


if __name__ == "__main__":
    out = analyze()
    print(out.to_string())
    out.to_json("docs/data.json", orient="records", indent=2)
    with open("docs/index.html", "w", encoding="utf-8") as f:
        f.write(render(out))