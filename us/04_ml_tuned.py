"""
US 04. ML 정공법 튜닝 + 포트폴리오 구성 개선
 - 타깃: 다음달 수익률의 '월별 백분위 순위'(rank) — 시장수준/이상치에 강건 (GKX식)
 - 섹터를 범주형 피처로 추가
 - 포트폴리오: 동일가중 vs 역변동성가중(낙폭 제어)
 - OOS 워크포워드(매12개월 재학습)로 선형 vs LightGBM 비교
출력: us/results/us_tuned.txt, us/results/us_tuned_equity.png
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

INIT, COST, TOPN, OOS_START = 3_000_000, 0.0010, 50, "2017-01-01"
FEATURES = ["mom_12_1", "ret_6m", "ret_3m", "reversal_1m", "vol_3m", "vol_6m", "trend", "liq"]
SIGN = {"mom_12_1": 1, "ret_6m": 1, "ret_3m": 1, "reversal_1m": 1, "vol_3m": -1, "vol_6m": -1, "trend": 1}

def zscore(s):
    s = s.astype(float); s = s.clip(s.quantile(.01), s.quantile(.99))
    sd = s.std(); return (s - s.mean()) / sd if sd > 0 else s * 0

def metrics(name, ret, eq):
    yrs = len(ret) / 12
    cagr = (eq.iloc[-1] / INIT) ** (1 / yrs) - 1
    vol = ret.std() * np.sqrt(12); sharpe = (ret.mean() * 12 - 0.03) / vol if vol > 0 else np.nan
    mdd = (eq / eq.cummax() - 1).min()
    return dict(전략=name, 연수익률=round(cagr * 100, 1), MDD=round(mdd * 100, 1),
                Sharpe=round(sharpe, 2), 최종자산=int(eq.iloc[-1]))

def portfolio(panel, score_col, dates, weight="equal"):
    rets, idx = [], []
    for d in dates:
        sub = panel[panel.date == d].dropna(subset=[score_col, "fwd_ret_1m", "vol_3m"])
        if len(sub) < TOPN: continue
        picks = sub.nlargest(TOPN, score_col)
        if weight == "invvol":
            w = 1 / picks["vol_3m"].clip(lower=0.005); w = w / w.sum()
        else:
            w = pd.Series(1 / len(picks), index=picks.index)
        rets.append(float((w.values * picks["fwd_ret_1m"].values).sum()) - COST)
        idx.append(d)
    return pd.Series(rets, index=idx)

def main():
    out = []
    def log(*a): s = " ".join(str(x) for x in a); print(s); out.append(s)
    panel = pd.read_parquet(DATA / "us_panel.parquet")
    panel["date"] = pd.to_datetime(panel["date"])
    panel["Sector"] = panel["Sector"].astype("category")
    panel = panel.sort_values("date").reset_index(drop=True)

    # 선형 점수
    def lin(g):
        sc = pd.Series(0.0, index=g.index); n = 0
        for f, s in SIGN.items():
            sc = sc.add(zscore(g[f]) * s, fill_value=0); n += 1
        return sc / n
    panel["lin"] = panel.groupby("date", group_keys=False).apply(lin)

    # 타깃: 월별 순위(rank)
    panel["y_rank"] = panel.groupby("date")["fwd_ret_1m"].rank(pct=True)

    # LightGBM 워크포워드 (rank 타깃 + 섹터 범주형)
    feats = FEATURES + ["Sector"]
    dates = sorted(panel.date.unique())
    oos = pd.Timestamp(OOS_START)
    panel["gbm"] = np.nan
    last_fit, model = None, None
    for d in [x for x in dates if x >= oos]:
        if last_fit is None or (d - last_fit).days >= 365:
            tr = panel[(panel.date < d) & panel.y_rank.notna()].dropna(subset=FEATURES)
            model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=31,
                                      subsample=0.8, colsample_bytree=0.8, min_child_samples=50, verbose=-1)
            model.fit(tr[feats], tr["y_rank"], categorical_feature=["Sector"])
            last_fit = d
        cur = panel[panel.date == d].dropna(subset=FEATURES)
        panel.loc[cur.index, "gbm"] = model.predict(cur[feats])

    oos_dates = [x for x in dates if x >= oos]
    bench = pd.Series({d: panel[panel.date == d]["fwd_ret_1m"].mean() for d in oos_dates}).dropna()

    res, curves = [], {}
    specs = [("선형·동일가중", "lin", "equal"), ("선형·역변동성", "lin", "invvol"),
             ("LightGBM(rank)·동일가중", "gbm", "equal"),
             ("LightGBM(rank+섹터)·역변동성", "gbm", "invvol")]
    for name, col, w in specs:
        r = portfolio(panel, col, oos_dates, w)
        eq = (1 + r).cumprod() * INIT; curves[name] = eq; res.append(metrics(name, r, eq))
    eqb = (1 + bench).cumprod() * INIT; curves["S&P500 동일가중"] = eqb
    res.append(metrics("S&P500 동일가중", bench, eqb))

    log(f"=== US 튜닝 백테스트 (OOS {OOS_START}~, Top{TOPN}, 10bp) — rank타깃·섹터·가중개선 ===")
    log(pd.DataFrame(res).to_string(index=False))

    plt.figure(figsize=(11, 5.5))
    for k, eq in curves.items():
        plt.plot(eq.index, eq.values, lw=1.6, label=k)
    plt.axhline(INIT, color="gray", ls="--", lw=.8)
    plt.title(f"US 튜닝 전략 OOS 자산곡선 (시작 300만, {OOS_START}~)")
    plt.ylabel("평가금액(원)"); plt.legend(fontsize=8); plt.grid(alpha=.3); plt.yscale("log")
    plt.tight_layout(); plt.savefig(RES / "us_tuned_equity.png", dpi=120)
    Path(RES / "us_tuned.txt").write_text("\n".join(out), encoding="utf-8")
    log("\n저장: us/results/us_tuned.txt, us/results/us_tuned_equity.png")

if __name__ == "__main__":
    main()
