"""
US 06. 재무 팩터 머지(공시일 as-of) + 백테스트
 - SEC 재무를 월말 시점 '공시된 최신값'으로 as-of 머지 (룩어헤드 없음)
 - 가치: earnings_yield=순이익/시총, bm=자본/시총 | 퀄리티: roe=순이익/자본
 - 비교: 가격팩터만(선형) vs 가격+재무(선형) vs 가격+재무(LightGBM) vs 벤치
출력: us/results/us_fund.txt, us/results/us_fund_equity.png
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
INIT, COST, TOPN, OOS = 3_000_000, 0.0010, 50, pd.Timestamp("2017-01-01")
PRICE_F = ["mom_12_1", "ret_6m", "ret_3m", "reversal_1m", "vol_3m", "vol_6m", "trend"]
SIGN = {"mom_12_1": 1, "ret_6m": 1, "ret_3m": 1, "reversal_1m": 1, "vol_3m": -1, "vol_6m": -1,
        "trend": 1, "earnings_yield": 1, "bm": 1, "roe": 1}
FUND_F = ["earnings_yield", "bm", "roe"]

def zscore(s):
    s = s.astype(float); s = s.clip(s.quantile(.01), s.quantile(.99))
    sd = s.std(); return (s - s.mean()) / sd if sd > 0 else s * 0

def metrics(name, ret, eq):
    cagr = (eq.iloc[-1] / INIT) ** (12 / len(ret)) - 1
    vol = ret.std() * np.sqrt(12); sh = (ret.mean() * 12 - 0.03) / vol if vol > 0 else np.nan
    return dict(전략=name, 연수익률=round(cagr * 100, 1), MDD=round((eq / eq.cummax() - 1).min() * 100, 1),
                Sharpe=round(sh, 2), 최종자산=int(eq.iloc[-1]))

def portfolio(panel, col, dates):
    rets, idx = [], []
    for d in dates:
        sub = panel[panel.date == d].dropna(subset=[col, "fwd_ret_1m"])
        if len(sub) < TOPN: continue
        rets.append(sub.nlargest(TOPN, col)["fwd_ret_1m"].mean() - COST); idx.append(d)
    return pd.Series(rets, index=idx)

def merge_fundamentals(panel):
    fund = pd.read_parquet(DATA / "fundamentals_raw.parquet")
    prices = pd.read_parquet(DATA / "us_prices.parquet")
    prices["Date"] = pd.to_datetime(prices["Date"])
    mprice = prices.pivot(index="Date", columns="Symbol", values="Close").resample("ME").last()
    me = sorted(panel.date.unique())
    mprice = mprice.reindex(me, method="ffill")

    def asof(sub):
        g = sub.sort_values("filed")[["filed", "val"]].rename(columns={"filed": "date"})
        return pd.merge_asof(pd.DataFrame({"date": me}), g, on="date")["val"].values

    recs = []
    for sym, gs in fund.groupby("symbol"):
        d = {"date": me, "sym": sym}
        for m in ("ni", "equity", "shares"):
            sm = gs[gs.metric == m]
            d[m] = asof(sm) if len(sm) else np.nan
        d["price"] = mprice[sym].values if sym in mprice.columns else np.nan
        recs.append(pd.DataFrame(d))
    f = pd.concat(recs, ignore_index=True)
    f["mktcap"] = f["price"] * f["shares"]
    f["earnings_yield"] = f["ni"] / f["mktcap"]
    f["bm"] = f["equity"] / f["mktcap"]
    f["roe"] = f["ni"] / f["equity"]
    return panel.merge(f[["date", "sym", "earnings_yield", "bm", "roe"]], on=["date", "sym"], how="left")

def main():
    out = []
    def log(*a): s = " ".join(str(x) for x in a); print(s); out.append(s)
    panel = pd.read_parquet(DATA / "us_panel.parquet"); panel["date"] = pd.to_datetime(panel["date"])
    panel = merge_fundamentals(panel)
    panel["Sector"] = panel["Sector"].astype("category")
    cov = panel.dropna(subset=FUND_F).date.value_counts().mean()
    log(f"=== US 재무팩터 백테스트 (OOS {OOS.date()}~, Top{TOPN}, 10bp) ===")
    log(f"재무 커버리지: 월평균 {cov:.0f}종목 / earnings_yield 결측 {panel.earnings_yield.isna().mean()*100:.0f}%\n")

    def lin(feats):
        def f(g):
            sc = pd.Series(0.0, index=g.index); n = 0
            for x in feats:
                sc = sc.add(zscore(g[x]) * SIGN[x], fill_value=0); n += 1
            return sc / n
        return f
    panel["lin_price"] = panel.groupby("date", group_keys=False).apply(lin(PRICE_F))
    panel["lin_full"] = panel.groupby("date", group_keys=False).apply(lin(PRICE_F + FUND_F))

    panel["y_rank"] = panel.groupby("date")["fwd_ret_1m"].rank(pct=True)
    feats = PRICE_F + FUND_F + ["Sector"]
    dates = sorted(panel.date.unique()); panel = panel.sort_values("date").reset_index(drop=True)
    panel["gbm_full"] = np.nan; last_fit, model = None, None
    for d in [x for x in dates if x >= OOS]:
        if last_fit is None or (d - last_fit).days >= 365:
            tr = panel[(panel.date < d) & panel.y_rank.notna()].dropna(subset=PRICE_F)
            model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=31,
                                      subsample=0.8, colsample_bytree=0.8, min_child_samples=50, verbose=-1)
            model.fit(tr[feats], tr["y_rank"], categorical_feature=["Sector"])
            last_fit = d
        cur = panel[panel.date == d].dropna(subset=PRICE_F)
        panel.loc[cur.index, "gbm_full"] = model.predict(cur[feats])

    oos_dates = [x for x in dates if x >= OOS]
    bench = pd.Series({d: panel[panel.date == d]["fwd_ret_1m"].mean() for d in oos_dates}).dropna()
    res, curves = [], {}
    for name, col in [("가격팩터(선형)", "lin_price"), ("가격+재무(선형)", "lin_full"),
                      ("가격+재무(LightGBM)", "gbm_full")]:
        r = portfolio(panel, col, oos_dates); eq = (1 + r).cumprod() * INIT
        curves[name] = eq; res.append(metrics(name, r, eq))
    eqb = (1 + bench).cumprod() * INIT; curves["S&P500 동일가중"] = eqb
    res.append(metrics("S&P500 동일가중", bench, eqb))
    log(pd.DataFrame(res).to_string(index=False))

    # 팩터 중요도
    if model is not None:
        imp = pd.Series(model.feature_importances_, index=feats).sort_values(ascending=False)
        log("\nLightGBM 팩터 중요도 Top:"); log(imp.head(8).to_string())

    plt.figure(figsize=(11, 5.5))
    for k, eq in curves.items(): plt.plot(eq.index, eq.values, lw=1.6, label=k)
    plt.axhline(INIT, color="gray", ls="--", lw=.8); plt.yscale("log")
    plt.title(f"US 가격 vs 가격+재무 OOS 자산곡선 (시작 300만, {OOS.date()}~)")
    plt.ylabel("평가금액(원)"); plt.legend(fontsize=8); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(RES / "us_fund_equity.png", dpi=120)
    Path(RES / "us_fund.txt").write_text("\n".join(out), encoding="utf-8")
    log("\n저장: us/results/us_fund.txt, us/results/us_fund_equity.png")

if __name__ == "__main__":
    main()
