"""
08. 단기(며칠~주간 보유) 전략 백테스트 — 일별 종가 기준
- 보유기간 H(거래일), 룩백 L, 신호: 단기반전(낙폭주 매수) vs 단기모멘텀(상승주 매수)
- 저변동/거래대금 필터, 현실적 비용(편도 35bp: 세금+수수료+슬리피지)
- 월 환산 수익·연환산·MDD·승률 + 월별 수익 분포(과연 매월 10% 가능한가)
출력: results/shortterm_summary.csv, results/shortterm_monthly_dist.csv
"""
import warnings; warnings.filterwarnings("ignore")
import sys
import numpy as np
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA, RESULTS, INIT_CAPITAL

EVAL_START = pd.Timestamp("2023-03-01")
COST_BPS_ST = 35           # 단기 편도비용(매도세 0.18%+수수료+슬리피지 평균 가정)
RET_CLIP = (-0.5, 1.0)     # 며칠 보유 이상치 방지
MIN_AMT = 1e9              # 거래대금 20일평균 10억↑ (단기는 유동성이 생명)
MIN_PRICE = 2000

def load_wide():
    d = pd.read_parquet(DATA / "prices_daily.parquet")
    d["Date"] = pd.to_datetime(d["Date"])
    close = d.pivot(index="Date", columns="Code", values="Close").sort_index()
    amt = d.pivot(index="Date", columns="Code", values="Amount").sort_index()
    return close, amt

def backtest_short(close, amt, L, H, mode, vol_filter=False, name=""):
    dret = close.pct_change()
    amt20 = amt.rolling(20, min_periods=10).mean()
    vol20 = dret.rolling(20, min_periods=10).std()
    dates = list(close.index)
    # 비중복 리밸런스 그리드
    i0 = max(L, 20)
    idxs = list(range(i0, len(dates) - H, H))
    rets = []
    prev = set()
    for i in idxs:
        t = dates[i]
        px = close.iloc[i]
        sig = close.iloc[i] / close.iloc[i - L] - 1.0        # 과거 L일 수익
        # 투자가능 필터
        ok = (amt20.iloc[i] > MIN_AMT) & (px > MIN_PRICE) & sig.notna()
        cand = sig[ok]
        if vol_filter:
            v = vol20.iloc[i][ok]
            cand = cand[v < v.quantile(0.5)]                 # 저변동 절반만
        if len(cand) < 20:
            rets.append((t, 0.0)); continue
        if mode == "reversal":
            picks = cand.nsmallest(20).index                 # 가장 많이 빠진 종목 매수
        else:
            picks = cand.nlargest(20).index                  # 가장 많이 오른 종목 매수
        fwd = (close.iloc[i + H] / close.iloc[i] - 1.0).reindex(picks).clip(*RET_CLIP)
        gross = fwd.mean()
        nowset = set(picks)
        turnover = len(nowset ^ prev) / 20 if prev else 1.0
        cost = turnover * COST_BPS_ST / 10000.0
        prev = nowset
        rets.append((t, gross - cost))
    r = pd.Series(dict(rets)).sort_index()
    r = r[r.index >= EVAL_START]
    return summarize(name, r, H)

def summarize(name, r, H):
    eq = (1 + r).cumprod() * INIT_CAPITAL
    periods_per_year = 252 / H
    n = len(r)
    years = n / periods_per_year
    cagr = (eq.iloc[-1] / INIT_CAPITAL) ** (1 / years) - 1 if years > 0 else np.nan
    per_period = r.mean()
    monthly = (1 + per_period) ** (periods_per_year / 12) - 1     # 월 환산
    vol = r.std() * np.sqrt(periods_per_year)
    sharpe = (r.mean() * periods_per_year - 0.03) / vol if vol > 0 else np.nan
    mdd = (eq / eq.cummax() - 1).min()
    win = (r > 0).mean()
    return {
        "전략": name, "보유일": H, "최종자산": int(eq.iloc[-1]),
        "월환산수익%": round(monthly * 100, 2), "연환산%": round(cagr * 100, 1),
        "기간당평균%": round(per_period * 100, 2), "MDD": round(mdd, 3),
        "Sharpe": round(sharpe, 2), "승률": round(win, 3), "리밸수": n,
    }, r

def main():
    close, amt = load_wide()
    rows, series = [], {}
    grid = []
    for mode in ("reversal", "momentum"):
        for L in (5, 20, 60):
            for H in (5, 10):
                grid.append((L, H, mode, False))
    # 저변동 필터 버전 몇 개
    grid += [(5, 5, "reversal", True), (20, 10, "momentum", True)]

    for L, H, mode, vf in grid:
        nm = f"{'단기반전' if mode=='reversal' else '단기모멘텀'} L{L}/H{H}{'+저변동' if vf else ''}"
        m, r = backtest_short(close, amt, L, H, mode, vf, nm)
        rows.append(m); series[nm] = r

    summary = pd.DataFrame(rows).sort_values("월환산수익%", ascending=False).reset_index(drop=True)
    summary.to_csv(RESULTS / "shortterm_summary.csv", index=False)

    pd.set_option("display.unicode.east_asian_width", True)
    print("===== 단기 전략 성과 (월환산수익 내림차순) =====")
    print(summary.to_string(index=False))

    # 최우수 전략의 '월별 수익 분포' — 매월 10% 가능성 점검
    best = summary.iloc[0]["전략"]
    rb = series[best]
    monthly = (1 + rb).groupby(rb.index.to_period("M")).prod() - 1
    dist = pd.DataFrame({
        "지표": ["월평균", "월중앙값", "최고월", "최저월",
                "10%이상 달성월%", "플러스월%", "총월수"],
        "값": [f"{monthly.mean()*100:.2f}%", f"{monthly.median()*100:.2f}%",
              f"{monthly.max()*100:.2f}%", f"{monthly.min()*100:.2f}%",
              f"{(monthly>=0.10).mean()*100:.1f}%", f"{(monthly>0).mean()*100:.1f}%",
              f"{len(monthly)}"]})
    dist.to_csv(RESULTS / "shortterm_monthly_dist.csv", index=False)
    print(f"\n===== 최우수 단기전략 '{best}' 의 월별 수익 분포 =====")
    print(dist.to_string(index=False))
    print(f"\n저장: shortterm_summary.csv, shortterm_monthly_dist.csv")

if __name__ == "__main__":
    main()
