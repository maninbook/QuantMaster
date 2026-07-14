"""
US 07. 소액 시드(100~150만) 실전 플랜
 (1) 코어 ETF 후보 실측 비교 (CAGR/Sharpe/MDD)
 (2) 위성: 가격+재무 선형모델의 '현재 시점' 추천 종목
 (3) 코어/위성 블렌드 + 월 적립액별 5/10년 시뮬레이션
출력: us/results/smallseed_plan.txt
"""
import warnings; warnings.filterwarnings("ignore")
import sys, importlib.util
import numpy as np, pandas as pd
from pathlib import Path
import FinanceDataReader as fdr
ROOT = Path(__file__).resolve().parent
DATA, RES = ROOT / "data", ROOT / "results"
spec = importlib.util.spec_from_file_location("f6", ROOT / "06_fund_backtest.py")
f6 = importlib.util.module_from_spec(spec); spec.loader.exec_module(f6)

ETFS = {"SPY": "S&P500(시장)", "VTI": "미국전체", "MTUM": "모멘텀", "QUAL": "퀄리티",
        "VLUE": "가치", "SPMO": "S&P모멘텀", "USMV": "최소변동성"}

def etf_stats(start="2016-01-01"):
    rows = []
    for sym, lab in ETFS.items():
        try:
            df = fdr.DataReader(sym, start, "2026-06-17")["Close"].resample("ME").last()
            r = df.pct_change().dropna()
            yrs = len(r) / 12
            cagr = (df.iloc[-1] / df.iloc[0]) ** (1 / yrs) - 1
            vol = r.std() * np.sqrt(12); sh = (r.mean() * 12 - 0.03) / vol
            mdd = (df / df.cummax() - 1).min()
            rows.append(dict(ETF=sym, 성격=lab, CAGR=round(cagr * 100, 1),
                             Sharpe=round(sh, 2), MDD=round(mdd * 100, 1)))
        except Exception as e:
            rows.append(dict(ETF=sym, 성격=lab, CAGR=None, Sharpe=None, MDD=str(e)[:20]))
    return pd.DataFrame(rows).sort_values("Sharpe", ascending=False)

def current_picks(n=15):
    panel = pd.read_parquet(DATA / "us_panel.parquet"); panel["date"] = pd.to_datetime(panel["date"])
    panel = f6.merge_fundamentals(panel)
    def lin(g):
        sc = pd.Series(0.0, index=g.index); k = 0
        for x in f6.PRICE_F + f6.FUND_F:
            sc = sc.add(f6.zscore(g[x]) * f6.SIGN[x], fill_value=0); k += 1
        return sc / k
    panel["score"] = panel.groupby("date", group_keys=False).apply(lin)
    last = panel[panel.date == panel.date.max()].dropna(subset=["score"])
    lst = pd.read_csv(DATA / "sp500_listing.csv")
    lst["sym"] = lst["Symbol"].str.replace(".", "-", regex=False)
    top = last.nlargest(n, "score").merge(lst[["sym", "Name"]], on="sym", how="left")
    return panel.date.max(), top

def fv(seed, monthly, annual, years):
    rm = annual / 12; n = years * 12
    return seed * (1 + rm) ** n + monthly * (((1 + rm) ** n - 1) / rm)

def main():
    out = []
    def log(*a): s = " ".join(str(x) for x in a); print(s); out.append(s)

    log("=" * 60)
    log("(1) 코어 ETF 후보 실측 (2016~2026, 월간)")
    log("=" * 60)
    e = etf_stats()
    log(e.to_string(index=False))
    log("→ 코어는 분산·저비용이 목적. Sharpe·MDD 균형 좋은 것 1~2개 선택 권장.")

    log("\n" + "=" * 60)
    d, top = current_picks(15)
    log(f"(2) 위성: 가격+재무 선형모델 현재 추천 ({pd.Timestamp(d).date()} 기준 Top15)")
    log("=" * 60)
    show = top[["sym", "Name", "Sector", "mom_12_1", "earnings_yield", "bm", "roe"]].copy()
    for c in ["mom_12_1", "earnings_yield", "bm", "roe"]:
        show[c] = show[c].round(3)
    log(show.to_string(index=False))

    log("\n" + "=" * 60)
    log("(3) 블렌드 + 월 적립 시뮬레이션 (시드 120만, 코어70%/위성30%)")
    log("=" * 60)
    log("가정: 보수 10% / 기본 13% / 낙관 16% (생존편향 감안해 백테스트보다 보수적)")
    for r, lab in [(0.10, "보수10%"), (0.13, "기본13%"), (0.16, "낙관16%")]:
        log(f"\n[{lab}] — 시드 120만원")
        log(f"{'월적립':>8}{'5년후':>10}{'10년후':>11}{'15년후':>11}")
        for m in [10, 20, 30]:
            log(f"{m:>6}만" + "".join(f"{fv(120, m, r, y):>9.0f}만" for y in [5, 10, 15]))

    log("\n핵심: 작은 시드는 '월 적립액'이 5~10년 결과를 좌우. 수익률 엣지는 장기에 누적.")
    Path(RES / "smallseed_plan.txt").write_text("\n".join(out), encoding="utf-8")
    log("\n저장: us/results/smallseed_plan.txt")

if __name__ == "__main__":
    main()
