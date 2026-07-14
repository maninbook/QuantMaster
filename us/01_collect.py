import warnings; warnings.filterwarnings("ignore")
import sys, time
import pandas as pd
import FinanceDataReader as fdr
from pathlib import Path
ROOT = Path(__file__).resolve().parent
PRICES = ROOT / "data" / "prices"; PRICES.mkdir(parents=True, exist_ok=True)
START, END = "2009-06-01", "2026-06-17"

def main():
    sp = fdr.StockListing("S&P500")
    sp.to_csv(ROOT / "data" / "sp500_listing.csv", index=False)
    syms = [s.replace(".", "-") for s in sp["Symbol"].tolist()]
    print(f"S&P500 {len(syms)}종목 수집 시작 ({START}~{END})", flush=True)
    ok = 0
    for i, sym in enumerate(syms, 1):
        f = PRICES / f"{sym}.parquet"
        if f.exists():
            ok += 1; continue
        try:
            df = fdr.DataReader(sym, START, END)
            if len(df) > 250:
                df = df.reset_index().rename(columns={"index": "Date"})
                df = df.rename(columns={df.columns[0]: "Date"})
                if "Adj Close" in df.columns:
                    df["Close"] = df["Adj Close"]          # 배당·분할 반영 총수익 기준
                keep = [c for c in ["Date","Open","High","Low","Close","Volume"] if c in df.columns]
                df = df[keep]; df["Symbol"] = sym
                df.to_parquet(f, index=False); ok += 1
        except Exception as e:
            print(f"  {sym} 실패 {str(e)[:40]}", flush=True)
        if i % 50 == 0:
            print(f"  {i}/{len(syms)} (성공 {ok})", flush=True)
        time.sleep(0.05)
    # 통합
    dfs = [pd.read_parquet(p) for p in PRICES.glob("*.parquet")]
    allp = pd.concat(dfs, ignore_index=True)
    allp.to_parquet(ROOT / "data" / "us_prices.parquet", index=False)
    print(f"완료: {ok}종목, {len(allp):,}행 -> us/data/us_prices.parquet", flush=True)

if __name__ == "__main__":
    main()
