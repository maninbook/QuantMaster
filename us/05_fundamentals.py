"""
US 05. SEC EDGAR point-in-time 재무 수집
 - ticker->CIK 매핑(company_tickers.json)
 - companyfacts에서 연간 순이익(10-K), 자기자본(StockholdersEquity), 발행주식수 추출
 - 각 값은 'filed'(공시일) 보유 → 이후 월말부터만 사용해 룩어헤드 방지
출력: us/data/fundamentals_raw.parquet  (long: symbol, metric, end, filed, val)
"""
import warnings; warnings.filterwarnings("ignore")
import time, json
import requests
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"; CACHE = DATA / "sec"; CACHE.mkdir(parents=True, exist_ok=True)
H = {"User-Agent": "QuantMaster research contact@example.com"}

def cik_map():
    f = DATA / "company_tickers.json"
    if not f.exists():
        r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=H, timeout=20)
        f.write_text(r.text)
    j = json.loads(f.read_text())
    return {v["ticker"]: str(v["cik_str"]).zfill(10) for v in j.values()}

def facts_for(cik):
    f = CACHE / f"{cik}.json"
    if f.exists():
        try: return json.loads(f.read_text())
        except Exception: pass
    r = requests.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json", headers=H, timeout=30)
    if r.status_code != 200:
        return None
    f.write_text(r.text); return r.json()

def pull(facts, ns, tag, annual=False):
    node = facts.get("facts", {}).get(ns, {}).get(tag)
    if not node: return []
    rows = []
    for unit, pts in node["units"].items():
        for p in pts:
            if "val" not in p or "filed" not in p or "end" not in p: continue
            if annual and p.get("form") not in ("10-K", "10-K/A"): continue
            if annual and "start" not in p: continue
            rows.append((p["end"], p["filed"], float(p["val"])))
    return rows

def main():
    syms = pd.read_csv(DATA / "sp500_listing.csv")["Symbol"].str.replace(".", "-", regex=False).tolist()
    cm = cik_map()
    out = []
    miss = 0
    for i, sym in enumerate(syms, 1):
        key = sym.replace("-", ".")            # SEC는 BRK-B를 BRK.B로? 실제론 보통 무점. 두 형태 시도
        cik = cm.get(sym) or cm.get(sym.replace("-", "")) or cm.get(key)
        if not cik:
            miss += 1; continue
        facts = facts_for(cik)
        if not facts:
            miss += 1; continue
        specs = [("us-gaap", "NetIncomeLoss", True, "ni"),
                 ("us-gaap", "StockholdersEquity", False, "equity"),
                 ("dei", "EntityCommonStockSharesOutstanding", False, "shares")]
        for ns, tag, ann, label in specs:
            for end, filed, val in pull(facts, ns, tag, ann):
                out.append((sym, label, end, filed, val))
        if i % 50 == 0:
            print(f"  {i}/{len(syms)} (행 {len(out):,}, 미스 {miss})", flush=True)
        time.sleep(0.12)                       # SEC 10req/s 제한 여유
    df = pd.DataFrame(out, columns=["symbol", "metric", "end", "filed", "val"])
    df["end"] = pd.to_datetime(df["end"]); df["filed"] = pd.to_datetime(df["filed"])
    df = df.drop_duplicates(["symbol", "metric", "end", "filed"])
    df.to_parquet(DATA / "fundamentals_raw.parquet", index=False)
    print(f"완료: {df.symbol.nunique()}종목, {len(df):,}행, 미스 {miss} -> fundamentals_raw.parquet")

if __name__ == "__main__":
    main()
