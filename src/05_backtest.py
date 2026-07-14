"""
05. 백테스트 엔진 + 조건 스윕 + 추천
- 월 리밸런싱, 시작금액 300만원, 편도 거래비용 30bp
- 단일/복합 팩터, 레짐(시장상황) 조건부 전략 비교
- CAGR/MDD/Sharpe/Sortino/승률/벤치(KOSPI) 대비
출력: results/backtest_summary.csv, results/equity_curves.csv, results/equity_top.png, results/monthly_best.csv
"""
import warnings; warnings.filterwarnings("ignore")
import sys
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "AppleGothic"   # 한글 폰트(macOS)
plt.rcParams["axes.unicode_minus"] = False
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA, RESULTS, INIT_CAPITAL, COST_BPS

RF_ANNUAL = 0.03
MIN_LIQ = 5e8          # 거래대금 3개월평균 5억 이상
MIN_PRICE = 1000
RET_CLIP = (-0.90, 1.0)  # 데이터 오류성 이상치 방지
EVAL_START = pd.Timestamp("2023-03-01")  # 모든 전략 공통 평가구간(최근 3년)

# 팩터 부호: 점수가 높을수록 기대수익 ↑ 가 되도록 sign 부여
FACTOR_SIGN = {
    "bm": +1, "earnings_yield": +1, "div_yield": +1,            # 가치/배당
    "roe": +1, "op_margin": +1, "net_margin": +1, "debt_ratio": -1,  # 퀄리티
    "ni_growth": +1, "rev_growth": +1,                          # 성장
    "mom_12_1": +1, "ret_6m": +1, "ret_3m": +1, "trend_ma120": +1,   # 모멘텀/추세
    "vol_3m": -1,                                               # 저변동성
    "mktcap": -1,                                               # 소형주
    "reversal_1m": +1,                                          # 단기반전(= -ret_1m)
    "val_score": +1,                                            # 가치평가점수(높을수록 저평가)
}

def zscore(s):
    s = s.astype(float)
    lo, hi = s.quantile(0.01), s.quantile(0.99)
    s = s.clip(lo, hi)
    mu, sd = s.mean(), s.std()
    return (s - mu) / sd if sd and sd > 0 else s * 0.0

def load_panel():
    p = pd.read_parquet(DATA / "panel.parquet")
    p["date"] = pd.to_datetime(p["date"])
    p = p[(p["liq_3m"] > MIN_LIQ) & (p["close"] > MIN_PRICE)].copy()
    p["fwd_ret_1m"] = p["fwd_ret_1m"].clip(*RET_CLIP)
    return p

def build_score(df, components):
    """components: list of factor names. 각 월 cross-section z-score 평균."""
    score = pd.Series(0.0, index=df.index)
    n = 0
    for f in components:
        if f not in df.columns:
            continue
        z = df.groupby("date")[f].transform(zscore) * FACTOR_SIGN[f]
        score = score.add(z, fill_value=0.0)
        n += 1
    return score / max(n, 1)

def run_strategy(p, components, top_n=20, regime=None, name=""):
    """
    regime: None 또는 함수(month_macro_row)->bool. False 인 달은 현금(무위험) 보유.
    반환: dict(metrics), equity Series
    """
    df = p.dropna(subset=["fwd_ret_1m"]).copy()
    needed = [c for c in components if c in df.columns]
    df = df.dropna(subset=needed)
    df["score"] = build_score(df, components)

    dates = sorted(df["date"].unique())
    prev_holdings = set()
    rows = []
    for d in dates:
        sub = df[df["date"] == d]
        # 레짐 체크: 현금 보유 여부
        risk_on = True
        if regime is not None:
            mrow = sub.iloc[0]
            risk_on = bool(regime(mrow))
        if not risk_on or len(sub) < top_n:
            mret = RF_ANNUAL / 12.0
            holdings = set()
        else:
            picks = sub.nlargest(top_n, "score")
            holdings = set(picks["Code"])
            gross = picks["fwd_ret_1m"].mean()
            # 거래비용 (대칭 차집합 회전율)
            if prev_holdings:
                turnover = len(holdings ^ prev_holdings) / top_n
            else:
                turnover = 1.0
            cost = turnover * COST_BPS / 10000.0
            mret = gross - cost
        prev_holdings = holdings
        rows.append((d, mret))
    r = pd.Series(dict(rows)).sort_index()
    r = r[r.index >= EVAL_START]                 # 공통 평가구간으로 정렬
    eq = (1 + r).cumprod() * INIT_CAPITAL
    return metrics(name, r, eq), eq, r

def metrics(name, r, eq):
    n = len(r)
    years = n / 12.0
    total = eq.iloc[-1] / INIT_CAPITAL - 1
    cagr = (eq.iloc[-1] / INIT_CAPITAL) ** (1 / years) - 1 if years > 0 else np.nan
    vol = r.std() * np.sqrt(12)
    sharpe = (r.mean() * 12 - RF_ANNUAL) / vol if vol > 0 else np.nan
    downside = r[r < 0].std() * np.sqrt(12)
    sortino = (r.mean() * 12 - RF_ANNUAL) / downside if downside > 0 else np.nan
    roll_max = eq.cummax()
    mdd = (eq / roll_max - 1).min()
    winrate = (r > 0).mean()
    return {
        "strategy": name, "최종자산": int(eq.iloc[-1]), "총수익률": round(total, 4),
        "연평균수익률%": round(cagr * 100, 1), "CAGR": round(cagr, 4),
        "MDD": round(mdd, 4), "변동성": round(vol, 4),
        "Sharpe": round(sharpe, 3), "Sortino": round(sortino, 3),
        "승률": round(winrate, 3), "월수": n,
    }

def benchmark(p):
    """KOSPI 동일 시작금액 buy&hold"""
    m = pd.read_parquet(DATA / "macro_daily.parquet")
    m.index = pd.to_datetime(m.index)
    dates = sorted(p["date"].unique())
    ks = m["KOSPI"].reindex(dates, method="ffill")
    r = ks.pct_change().dropna()
    # 백테스트 수익은 fwd_ret 기준(t->t+1). 벤치도 동일 정렬: shift
    r = ks.pct_change().shift(-1).dropna()
    r = r[r.index >= EVAL_START]
    eq = (1 + r).cumprod() * INIT_CAPITAL
    return metrics("KOSPI(벤치마크)", r, eq), eq

def main():
    p = load_panel()
    print(f"[universe] 월평균 {int(p.groupby('date').Code.count().mean())}종목, "
          f"{p['date'].min().date()}~{p['date'].max().date()}")

    strategies = {
        # 단일 팩터 계열
        "밸류에이션점수(가치평가)": ["val_score"],
        "밸류에이션+모멘텀": ["val_score", "mom_12_1", "ret_6m"],
        "가치(BM+이익수익률+배당)": ["bm", "earnings_yield", "div_yield"],
        "퀄리티(ROE+마진+저부채)": ["roe", "op_margin", "debt_ratio"],
        "모멘텀(12-1+6M+추세)": ["mom_12_1", "ret_6m", "trend_ma120"],
        "저변동성": ["vol_3m"],
        "소형주": ["mktcap"],
        "단기반전": ["reversal_1m"],
        "성장(매출+이익성장)": ["rev_growth", "ni_growth"],
        # 복합/스타일 결합
        "마법공식(이익수익률+ROE)": ["earnings_yield", "roe"],
        "가치+퀄리티": ["bm", "earnings_yield", "roe", "debt_ratio"],
        "모멘텀+저변동": ["mom_12_1", "ret_6m", "vol_3m"],
        "소형+가치": ["mktcap", "bm", "earnings_yield"],
        "퀄리티+모멘텀": ["roe", "op_margin", "mom_12_1", "ret_6m"],
        "올라운드(가치+퀄+모멘+저변동)": ["bm", "earnings_yield", "roe", "debt_ratio",
                                  "mom_12_1", "ret_6m", "vol_3m"],
    }

    # 레짐 정의: KOSPI가 6개월 이평 위 = 리스크온
    regime_trend = lambda row: row.get("kospi_above_ma6", 1) == 1

    results, curves = [], {}
    for name, comp in strategies.items():
        for tn in (20,):
            mt, eq, r = run_strategy(p, comp, top_n=tn, name=f"{name}")
            results.append(mt); curves[name] = eq

    # 대표 전략들에 레짐 오버레이 적용본 추가
    for base in ["올라운드(가치+퀄+모멘+저변동)", "모멘텀+저변동", "퀄리티+모멘텀"]:
        comp = strategies[base]
        mt, eq, r = run_strategy(p, comp, top_n=20, regime=regime_trend,
                                 name=f"{base}+레짐필터")
        results.append(mt); curves[f"{base}+레짐필터"] = eq

    # top_n 민감도 (최우수 후보)
    for tn in (10, 15, 30):
        mt, eq, r = run_strategy(p, strategies["올라운드(가치+퀄+모멘+저변동)"],
                                 top_n=tn, name=f"올라운드 TopN={tn}")
        results.append(mt); curves[f"올라운드 TopN={tn}"] = eq

    bm_metrics, bm_eq = benchmark(p)
    results.append(bm_metrics); curves["KOSPI(벤치마크)"] = bm_eq

    summary = pd.DataFrame(results).sort_values("CAGR", ascending=False).reset_index(drop=True)
    summary.to_csv(RESULTS / "backtest_summary.csv", index=False)
    pd.DataFrame(curves).to_csv(RESULTS / "equity_curves.csv")

    pd.set_option("display.unicode.east_asian_width", True)
    print("\n===== 백테스트 결과 (CAGR 내림차순) =====")
    print(summary.to_string(index=False))

    # 상위 5개 + 벤치 그래프
    top5 = summary.head(5)["strategy"].tolist()
    plt.figure(figsize=(12, 6))
    for s in top5 + ["KOSPI(벤치마크)"]:
        if s in curves:
            plt.plot(curves[s].index, curves[s].values, label=s, lw=2 if "벤치" not in s else 1.5)
    plt.axhline(INIT_CAPITAL, color="gray", ls="--", lw=0.8)
    plt.title("상위 전략 자산곡선 (시작 300만원, 월 리밸런싱)")
    plt.ylabel("평가금액(원)"); plt.legend(fontsize=8); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(RESULTS / "equity_top.png", dpi=120)
    print(f"\n저장: {RESULTS/'backtest_summary.csv'}, {RESULTS/'equity_top.png'}")

if __name__ == "__main__":
    main()
