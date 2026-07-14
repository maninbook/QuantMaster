"""
07. 확장 전략 배터리 (월간 리밸런싱 유지)
- 다양한 단일/복합 팩터, 구성/가중치 변형, 추세필터, 롱숏, 레짐 스위칭
- 팩터 5분위 단조성 분석
출력: results/advanced_summary.csv, results/quintile_spread.csv, results/advanced_top.png
"""
import warnings; warnings.filterwarnings("ignore")
import sys, importlib.util
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "AppleGothic"; plt.rcParams["axes.unicode_minus"] = False
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA, RESULTS, INIT_CAPITAL, COST_BPS

spec = importlib.util.spec_from_file_location("bt05", Path(__file__).resolve().parent / "05_backtest.py")
bt = importlib.util.module_from_spec(spec); spec.loader.exec_module(bt)
FACTOR_SIGN, zscore, EVAL_START = dict(bt.FACTOR_SIGN), bt.zscore, bt.EVAL_START
FACTOR_SIGN.update({"fcf_yield": +1, "sales_yield": +1})   # 수익률계열 추가 부호
RF_ANNUAL = bt.RF_ANNUAL

def comp_score(sub, components):
    s = pd.Series(0.0, index=sub.index); n = 0
    for f in components:
        if f in sub.columns:
            s = s.add(zscore(sub[f]) * FACTOR_SIGN[f], fill_value=0.0); n += 1
    return s / max(n, 1)

def flex_backtest(p, score_fn, top_n=20, weighting="equal", trend_filter=False,
                  long_short=False, regime_switch=None, name=""):
    df = p.dropna(subset=["fwd_ret_1m"]).copy()
    dates = sorted(d for d in df["date"].unique() if d >= EVAL_START)
    prev_w = pd.Series(dtype=float)
    rows = []
    for d in dates:
        sub = df[df["date"] == d].copy()
        comps = regime_switch(sub.iloc[0]) if regime_switch else None
        sub["score"] = score_fn(sub) if comps is None else comp_score(sub, comps)
        sub = sub.dropna(subset=["score"])
        if trend_filter:
            sub = sub[sub["trend_ma120"] > 0]
        if len(sub) < top_n:
            rows.append((d, RF_ANNUAL / 12.0)); prev_w = pd.Series(dtype=float); continue
        longs = sub.nlargest(top_n, "score")
        w = _weights(longs, weighting)                    # longs.index 기준
        gross = float((w.values * longs["fwd_ret_1m"].values).sum())
        if long_short:
            shorts = sub.nsmallest(top_n, "score")
            ws = _weights(shorts, "equal")
            gross -= float((ws.values * shorts["fwd_ret_1m"].values).sum())
        # 거래비용: 가중치 변화량 기반 (Code 인덱스)
        cur_w = pd.Series(w.values, index=longs["Code"].values)
        allk = cur_w.index.union(prev_w.index)
        turnover = (cur_w.reindex(allk, fill_value=0) - prev_w.reindex(allk, fill_value=0)).abs().sum()
        cost = turnover * COST_BPS / 10000.0
        prev_w = cur_w
        rows.append((d, gross - cost))
    r = pd.Series(dict(rows)).sort_index()
    eq = (1 + r).cumprod() * INIT_CAPITAL
    return bt.metrics(name, r, eq), eq

def _weights(picks, scheme):
    n = len(picks)
    if scheme == "equal":
        return pd.Series(1.0 / n, index=picks.index)
    if scheme == "invvol":
        iv = 1.0 / picks["vol_3m"].clip(lower=0.005)
        return (iv / iv.sum())
    if scheme == "score":
        sc = picks["score"].rank()
        return sc / sc.sum()
    return pd.Series(1.0 / n, index=picks.index)

def quintile_spread(p, factors):
    df = p.dropna(subset=["fwd_ret_1m"]).copy()
    df = df[df["date"] >= EVAL_START]
    out = []
    for label, f in factors.items():
        sub = df.dropna(subset=[f]).copy()
        sub["s"] = sub.groupby("date")[f].transform(zscore) * FACTOR_SIGN[f]
        sub["q"] = sub.groupby("date")["s"].transform(
            lambda x: pd.qcut(x.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]))
        qm = sub.groupby("q")["fwd_ret_1m"].mean() * 100  # 월평균%
        spread = qm[5] - qm[1]
        out.append({"팩터": label, "Q1(최저)": round(qm[1], 2), "Q3": round(qm[3], 2),
                    "Q5(최고)": round(qm[5], 2), "Q5-Q1 스프레드": round(spread, 2),
                    "단조성": "✔" if qm.is_monotonic_increasing else ""})
    return pd.DataFrame(out).sort_values("Q5-Q1 스프레드", ascending=False)

def main():
    p = bt.load_panel()
    R = []   # (metrics, eq)

    # ---------- A. 신규/세분 복합 전략 ----------
    strat = {
        "QVM(가치+퀄리티+모멘텀)": ["bm", "earnings_yield", "roe", "op_margin", "mom_12_1", "ret_6m"],
        "GARP(가치+성장)": ["earnings_yield", "bm", "ni_growth", "rev_growth"],
        "방어형인컴(저변동+배당+퀄리티)": ["vol_3m", "div_yield", "roe", "debt_ratio"],
        "FCF+퀄리티": ["fcf_yield", "roe", "op_margin", "debt_ratio"],
        "배당+저변동": ["div_yield", "vol_3m"],
        "이익수익률+모멘텀(싼승자)": ["earnings_yield", "mom_12_1", "ret_6m"],
        "전방위5팩터": ["bm", "roe", "mom_12_1", "vol_3m", "mktcap"],
    }
    for nm, c in strat.items():
        R.append(flex_backtest(p, lambda s, c=c: comp_score(s, c), name=nm))

    base_all = ["bm", "earnings_yield", "roe", "debt_ratio", "mom_12_1", "ret_6m", "vol_3m"]
    base_qvm = strat["QVM(가치+퀄리티+모멘텀)"]

    # ---------- B. 집중도(TopN) ----------
    for tn in (5, 10, 40):
        R.append(flex_backtest(p, lambda s: comp_score(s, base_qvm), top_n=tn, name=f"QVM TopN={tn}"))

    # ---------- C. 가중치 변형 ----------
    for w in ("invvol", "score"):
        R.append(flex_backtest(p, lambda s: comp_score(s, base_all), weighting=w,
                               name=f"올라운드-{('역변동성가중' if w=='invvol' else '점수가중')}"))

    # ---------- D. 종목별 추세필터 오버레이 ----------
    R.append(flex_backtest(p, lambda s: comp_score(s, base_all), trend_filter=True,
                           name="올라운드+개별추세필터(MA120↑)"))
    R.append(flex_backtest(p, lambda s: comp_score(s, base_qvm), trend_filter=True,
                           name="QVM+개별추세필터"))

    # ---------- E. 롱숏(상위-하위) ----------
    R.append(flex_backtest(p, lambda s: comp_score(s, base_all), long_short=True,
                           name="올라운드 롱숏(시장중립)"))
    R.append(flex_backtest(p, lambda s: comp_score(s, ["mom_12_1", "ret_6m"]), long_short=True,
                           name="모멘텀 롱숏"))

    # ---------- F. 레짐 스위칭 ----------
    up_factors = ["bm", "earnings_yield", "div_yield"]        # 상승장: 가치/배당
    dn_factors = ["mom_12_1", "ret_6m", "roe", "op_margin"]   # 하락장: 모멘텀/퀄리티
    def switch(mrow):
        return up_factors if mrow.get("kospi_above_ma6", 1) == 1 else dn_factors
    R.append(flex_backtest(p, None, regime_switch=switch, name="레짐스위칭(상승=가치/하락=모멘텀)"))

    # ---------- 참고: 기존 핵심 ----------
    R.append(flex_backtest(p, lambda s: comp_score(s, base_all), name="올라운드(기준)"))
    R.append(flex_backtest(p, lambda s: comp_score(s, ["roe", "op_margin", "debt_ratio"]), name="퀄리티(기준)"))
    bm_m, bm_eq = bt.benchmark(p); R.append((bm_m, bm_eq))

    summary = pd.DataFrame([m for m, _ in R]).sort_values("연평균수익률%", ascending=False).reset_index(drop=True)
    summary.to_csv(RESULTS / "advanced_summary.csv", index=False)
    curves = {m["strategy"]: eq for m, eq in R}

    # 5분위 단조성
    qf = {"이익수익률": "earnings_yield", "BM": "bm", "배당": "div_yield", "FCF수익률": "fcf_yield",
          "ROE": "roe", "영업이익률": "op_margin", "저부채": "debt_ratio", "모멘텀12-1": "mom_12_1",
          "모멘텀6M": "ret_6m", "저변동성": "vol_3m", "소형주": "mktcap", "단기반전": "reversal_1m",
          "가치평가점수": "val_score"}
    qs = quintile_spread(p, qf); qs.to_csv(RESULTS / "quintile_spread.csv", index=False)

    pd.set_option("display.unicode.east_asian_width", True)
    cols = ["strategy", "최종자산", "연평균수익률%", "MDD", "변동성", "Sharpe", "Sortino", "승률"]
    print("===== 확장 전략 성과 (연평균수익률 내림차순) =====")
    print(summary[cols].to_string(index=False))
    print("\n===== 팩터 5분위 단조성 (Top20 long의 월평균%, Q5=신호최고분위) =====")
    print(qs.to_string(index=False))

    top = summary.head(6)["strategy"].tolist()
    plt.figure(figsize=(12, 6))
    for s in top + ["KOSPI(벤치마크)"]:
        if s in curves:
            plt.plot(curves[s].index, curves[s].values, label=s, lw=1.6)
    plt.axhline(INIT_CAPITAL, color="gray", ls="--", lw=0.8)
    plt.title("확장 전략 상위 자산곡선 (월 리밸런싱, 시작 300만원)")
    plt.ylabel("평가금액(원)"); plt.legend(fontsize=8); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(RESULTS / "advanced_top.png", dpi=120)
    print(f"\n저장: advanced_summary.csv, quintile_spread.csv, advanced_top.png")

if __name__ == "__main__":
    main()
