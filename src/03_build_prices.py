"""
03. 가격 패널 구성 (FiveForFire df_price.csv 재사용; 읽기 전용)
- 유니버스(보통주)로 필터, WARMUP_START 이후
- 일별 종가/거래대금 + 월말 종가 패널 + 월별 수익률
출력:
  data/prices_daily.parquet   (Date, Code, Close, Volume, Amount)
  data/prices_monthly.parquet (month_end x Code -> Close)  wide
"""
import warnings; warnings.filterwarnings("ignore")
import sys
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA, FIVE_PRICE, WARMUP_START

def main():
    uni = pd.read_csv(DATA / "universe.csv", dtype={"Code": str})
    uni["Code"] = uni["Code"].str.zfill(6)
    codes = set(uni["Code"])

    df = pd.read_csv(FIVE_PRICE, dtype={"Code": str},
                     usecols=["Date", "Close", "Volume", "Code"])
    df["Code"] = df["Code"].str.zfill(6)
    df = df[df["Code"].isin(codes)]
    df["Date"] = pd.to_datetime(df["Date"])
    df = df[df["Date"] >= WARMUP_START].copy()
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce")
    df = df.dropna(subset=["Close"])
    df = df[df["Close"] > 0]
    df["Amount"] = df["Close"] * df["Volume"]   # 근사 거래대금
    df = df.sort_values(["Code", "Date"]).reset_index(drop=True)

    df.to_parquet(DATA / "prices_daily.parquet", index=False)
    print(f"[daily] rows={len(df)} codes={df['Code'].nunique()} "
          f"range={df['Date'].min().date()}~{df['Date'].max().date()}")

    # 월말 종가 (각 종목의 그 달 마지막 거래일 종가)
    df["ym"] = df["Date"].dt.to_period("M")
    me = (df.sort_values("Date")
            .groupby(["Code", "ym"])
            .tail(1)[["ym", "Code", "Close"]])
    me_wide = me.pivot(index="ym", columns="Code", values="Close").sort_index()
    me_wide.index = me_wide.index.to_timestamp("M")  # 월말 타임스탬프
    me_wide.to_parquet(DATA / "prices_monthly.parquet")
    print(f"[monthly] months={len(me_wide)} codes={me_wide.shape[1]} "
          f"range={me_wide.index.min().date()}~{me_wide.index.max().date()}")

if __name__ == "__main__":
    main()
