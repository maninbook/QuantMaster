"""
US 03. 월간 백테스트 — 선형 팩터조합 vs LightGBM 랭킹 (OOS 분리)
 - 공통: 매월 상위 N종목 동일가중 롱, 거래비용 편도 10bp
 - 선형: 팩터 z-score 합성
 - LightGBM: 팩터로 다음달 수익 학습 → 점수. 확장창(expanding) 워크포워드로 OOS만 평가
 - 비교 기준: OOS 구간(기본 2017~) 에서 CAGR/Sharpe/MDD + 동일가중 벤치마크
출력: us/results/us_backtest.txt, us/results/us_equity.png
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "AppleGothic"; plt.rcParams["axes.unicode_minus"] = False
import lightgbm as lgb
ROOT = Path(__file__).resolve().parent
DATA, RES = ROOT / "data", ROOT / "results"
RES.mkdir(exist_ok=True)

INIT = 3_000_000
COST = 0.0010                      # 편도 10bp (미국 대형주)
TOPN = 50
OOS_START = "2017-01-01"
FEATURES = ["mom_12_1", "ret_6m", "ret_3m", "reversal_1m", "vol_3m", "vol_6m", "trend", "liq"]
SIGN = {"mom_12_1": 1, "ret_6m": 1, "ret_3m": 1, "reversal_1m": 1,
        "vol_3m": -1, "vol_6m": -1, "trend": 1, "liq": 0}

def zscore(s):
    s = s.astype(float); lo, hi = s.quantile(.01), s.quantile(.99); s = s.clip(lo, hi)
    sd = s.std(); return (s - s.mean()) / sd if sd > 0 else s * 0

def metrics(name, ret, eq):
    n = len(ret); yrs = n / 12
    cagr = (eq.iloc[-1] / INIT) ** (1 / yrs) - 1
    vol = ret.std() * np.sqrt(12); sharpe = (ret.mean() * 12 - 0.03) / vol if vol > 0 else np.nan
    mdd = (eq / eq.cummax() - 1).min()
    return dict(전략=name, 최종자산=int(eq.iloc[-1]), 연수익률=round(cagr * 100, 1),
                MDD=round(mdd * 100, 1), Sharpe=round(sharpe, 2),
                승률=round((ret > 0).mean(), 2), 월수=n)

def run_weights(panel, score_col, dates):
    rets, idx = [], []
    for d in dates:
        sub = panel[panel.date == d].dropna(subset=[score_col, "fwd_ret_1m"])
        if len(sub) < TOPN: continue
        picks = sub.nlargest(TOPN, score_col)
        rets.append(picks["fwd_ret_1m"].mean() - COST)   # 단순화: 매월 풀회전 비용 근사
        idx.append(d)
    r = pd.Series(rets, index=idx)
    return r

def main():
    out = []
    def log(*a): s = " ".join(str(x) for x in a); print(s); out.append(s)
    panel = pd.read_parquet(DATA / "us_panel.parquet")
    panel["date"] = pd.to_datetime(panel["date"])

    # 선형 점수
    def lin_score(g):
        sc = pd.Series(0.0, index=g.index); n = 0
        for f in FEATURES:
            if SIGN[f] == 0: continue
            sc = sc.add(zscore(g[f]) * SIGN[f], fill_value=0); n += 1
        return sc / n
    panel["lin"] = panel.groupby("date", group_keys=False).apply(lin_score)

    # LightGBM 워크포워드 (확장창, 매 12개월 재학습)
    panel = panel.sort_values("date").reset_index(drop=True)
    all_dates = sorted(panel.date.unique())
    oos = pd.Timestamp(OOS_START)
    panel["gbm"] = np.nan
    train_end_idxs = [d for d in all_dates if d >= oos]
    last_fit = None
    model = None
    for d in train_end_idxs:
        # 매 12개월마다 재학습 (그 이전 데이터만)
        if last_fit is None or (d - last_fit).days >= 365:
            tr = panel[(panel.date < d) & panel.fwd_ret_1m.notna()].dropna(subset=FEATURES)
            model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=31,
                                      subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
                                      verbose=-1)
            model.fit(tr[FEATURES], tr["fwd_ret_1m"])
            last_fit = d
        cur = panel[panel.date == d]
        m = cur.dropna(subset=FEATURES)
        panel.loc[m.index, "gbm"] = model.predict(m[FEATURES])

    oos_dates = [d for d in all_dates if d >= oos]
    # 벤치마크: 동일가중 전체
    bench = []
    for d in oos_dates:
        sub = panel[panel.date == d].dropna(subset=["fwd_ret_1m"])
        bench.append(sub["fwd_ret_1m"].mean())
    bench = pd.Series(bench, index=oos_dates).dropna()

    res, curves = [], {}
    for name, col in [("선형 팩터조합", "lin"), ("LightGBM 랭킹", "gbm")]:
        r = run_weights(panel, col, oos_dates)
        eq = (1 + r).cumprod() * INIT; curves[name] = eq
        res.append(metrics(name, r, eq))
    eqb = (1 + bench).cumprod() * INIT; curves["S&P500 동일가중"] = eqb
    res.append(metrics("S&P500 동일가중", bench, eqb))

    log(f"=== US S&P500 월간 백테스트 (OOS {OOS_START}~, Top{TOPN}, 비용 {COST*1e4:.0f}bp 편도) ===")
    summ = pd.DataFrame(res)
    log(summ.to_string(index=False))
    log("\n주의: 현재 S&P500 구성 기준이라 생존편향 있음(절대수익 과대). 모델 간 '상대 비교'가 핵심.")

    plt.figure(figsize=(11, 5.5))
    for k, eq in curves.items():
        plt.plot(eq.index, eq.values, lw=1.7, label=k)
    plt.axhline(INIT, color="gray", ls="--", lw=.8)
    plt.title(f"US 월간 전략 OOS 자산곡선 (시작 300만, {OOS_START}~)")
    plt.ylabel("평가금액(원)"); plt.legend(); plt.grid(alpha=.3); plt.yscale("log")
    plt.tight_layout(); plt.savefig(RES / "us_equity.png", dpi=120)
    Path(RES / "us_backtest.txt").write_text("\n".join(out), encoding="utf-8")
    log("\n저장: us/results/us_backtest.txt, us/results/us_equity.png")

if __name__ == "__main__":
    main()
