"""
US 02. 월간 팩터 패널 구성 (S&P500, 가격/거래량 기반)
 팩터: 모멘텀(12-1, 6m, 3m), 단기반전(1m), 저변동성(3m,6m), 추세(200MA), 유동성(달러거래대금)
 타깃: 다음달 수익률 fwd_ret_1m
출력: us/data/us_panel.parquet
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

def main():
    fs = list((DATA / "prices").glob("*.parquet"))
    df = pd.concat([pd.read_parquet(p) for p in fs], ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"])
    close = df.pivot(index="Date", columns="Symbol", values="Close").sort_index()
    vol = df.pivot(index="Date", columns="Symbol", values="Volume").sort_index()
    dollar = close * vol

    dret = close.pct_change()
    me = close.resample("ME").last().index          # 월말 일자
    def at_me(daily): return daily.reindex(me, method="ffill")

    m_close = at_me(close)
    mom_12_1 = (m_close.shift(1) / m_close.shift(12) - 1)
    ret_6m = m_close / m_close.shift(6) - 1
    ret_3m = m_close / m_close.shift(3) - 1
    ret_1m = m_close / m_close.shift(1) - 1
    vol_3m = at_me(dret.rolling(63).std())
    vol_6m = at_me(dret.rolling(126).std())
    trend = at_me(close / close.rolling(200).mean() - 1)
    liq = at_me(np.log(dollar.rolling(63).mean()))
    fwd = m_close.shift(-1) / m_close - 1            # 타깃(미래) — 학습/평가에만 사용

    def stack(x, name):
        return x.stack().rename(name)
    panel = pd.concat([
        stack(mom_12_1, "mom_12_1"), stack(ret_6m, "ret_6m"), stack(ret_3m, "ret_3m"),
        stack(-ret_1m, "reversal_1m"), stack(vol_3m, "vol_3m"), stack(vol_6m, "vol_6m"),
        stack(trend, "trend"), stack(liq, "liq"), stack(ret_1m, "ret_1m"),
        stack(fwd, "fwd_ret_1m"),
    ], axis=1).reset_index().rename(columns={"level_0": "date", "Date": "date", "Symbol": "sym"})
    panel.columns = ["date", "sym"] + list(panel.columns[2:])

    # 섹터 머지
    lst = pd.read_csv(DATA / "sp500_listing.csv")
    lst["sym"] = lst["Symbol"].str.replace(".", "-", regex=False)
    panel = panel.merge(lst[["sym", "Sector"]], on="sym", how="left")

    # 유동성 하위10%(저거래) 제거, 가격 팩터 결측 제거
    panel = panel.dropna(subset=["mom_12_1", "vol_3m", "liq"])
    panel.to_parquet(DATA / "us_panel.parquet", index=False)
    print(f"[US panel] {len(panel):,}행 / {panel.sym.nunique()}종목 / "
          f"{panel.date.min().date()}~{panel.date.max().date()} / 월수 {panel.date.nunique()}")
    print("컬럼:", [c for c in panel.columns if c not in ('date','sym')])

if __name__ == "__main__":
    main()
