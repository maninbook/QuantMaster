"""
04. 월별 팩터 패널 (point-in-time)
- 가격팩터: 모멘텀(1/3/6/12, 12-1), 변동성(3/6m), 단기반전, MA추세, 유동성, 시총프록시
- 재무팩터(공시지연 적용): PBR/PER/BM/이익수익률/배당수익률, ROE/ROA/부채비율/마진, 매출·이익성장
- 매크로: 금리/환율/지수 레짐 + 모멘텀
- 타깃: 다음달 수익률 fwd_ret_1m
출력: data/panel.parquet (long: date, Code, Name, fwd_ret_1m, <factors...>, <macro...>)
"""
import warnings; warnings.filterwarnings("ignore")
import sys
import numpy as np
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA

REPORT_LAG = pd.DateOffset(months=4)   # 회계연도말(12월) + 4개월 ≈ 익년 4월 공시 가정

def _winz_z(s):
    """윈저화 후 z-score (월별 횡단면)."""
    s = s.astype(float)
    if s.notna().sum() < 5:
        return s * np.nan
    lo, hi = s.quantile(0.01), s.quantile(0.99)
    s = s.clip(lo, hi)
    mu, sd = s.mean(), s.std()
    return (s - mu) / sd if sd and sd > 0 else s * 0.0

def load():
    me = pd.read_parquet(DATA / "prices_monthly.parquet")        # month-end close wide
    daily = pd.read_parquet(DATA / "prices_daily.parquet")
    fs = pd.read_parquet(DATA / "financials_raw.parquet")
    macro = pd.read_parquet(DATA / "macro_daily.parquet")
    uni = pd.read_csv(DATA / "universe.csv", dtype={"Code": str})
    uni["Code"] = uni["Code"].str.zfill(6)
    return me, daily, fs, macro, uni

def price_factors(me, daily):
    me = me.sort_index()
    mret = me.pct_change()
    feats = {}
    feats["ret_1m"]  = mret
    feats["ret_3m"]  = me.pct_change(3)
    feats["ret_6m"]  = me.pct_change(6)
    feats["ret_12m"] = me.pct_change(12)
    feats["mom_12_1"] = me.shift(1) / me.shift(12) - 1.0     # 12개월-최근1개월 모멘텀
    feats["reversal_1m"] = -mret
    # 추세: 종가/120일 이동평균 - 1  (일별로 계산 후 월말 샘플)
    dcl = daily.pivot(index="Date", columns="Code", values="Close").sort_index()
    ma120 = dcl.rolling(120, min_periods=60).mean()
    trend = (dcl / ma120 - 1.0)
    feats["trend_ma120"] = trend.reindex(me.index, method="ffill")
    # 변동성: 일별수익률 표준편차
    dret = dcl.pct_change()
    feats["vol_3m"] = dret.rolling(63, min_periods=40).std().reindex(me.index, method="ffill")
    feats["vol_6m"] = dret.rolling(126, min_periods=80).std().reindex(me.index, method="ffill")
    # 유동성: 거래대금 3개월 평균(로그)
    damt = daily.pivot(index="Date", columns="Code", values="Amount").sort_index()
    liq = damt.rolling(63, min_periods=40).mean().reindex(me.index, method="ffill")
    feats["liq_3m"] = liq
    # 타깃
    fwd = mret.shift(-1)
    return feats, fwd, me

def pit_financials(fs, reb_dates):
    fs = fs.copy()
    fs["avail_date"] = fs["fiscal_date"] + REPORT_LAG
    # 회계연도 순서로 성장률(YoY) 사전계산
    fs = fs.sort_values(["Code", "fiscal_date"])
    g = fs.groupby("Code")
    fs["rev_growth"] = g["매출액"].pct_change()
    fs["ni_growth"]  = g["당기순이익"].pct_change()
    fs["op_growth"]  = g["영업이익"].pct_change()
    keep = ["Code", "avail_date", "fiscal_date",
            "BPS(원)", "EPS(원)", "현금DPS(원)", "ROE(%)", "ROA(%)", "부채비율",
            "영업이익률", "순이익률", "FCF", "자본유보율", "발행주식수(보통주)",
            "rev_growth", "ni_growth", "op_growth", "매출액", "당기순이익"]
    fs = fs[keep].dropna(subset=["avail_date"]).sort_values("avail_date")

    # 각 종목 x 리밸런스일 -> 가장 최근에 '공시가능'한 재무
    left = (pd.MultiIndex.from_product([reb_dates, fs["Code"].unique()],
            names=["date", "Code"]).to_frame(index=False).sort_values("date"))
    out = pd.merge_asof(left, fs.sort_values("avail_date"),
                        by="Code", left_on="date", right_on="avail_date",
                        direction="backward")
    return out

def main():
    me, daily, fs, macro, uni = load()
    daily["Date"] = pd.to_datetime(daily["Date"])
    feats, fwd, me = price_factors(me, daily)
    reb_dates = list(me.index)

    # long 포맷으로 변환
    def melt(df, name):
        d = df.stack().rename(name)
        d.index.names = ["date", "Code"]
        return d
    panel = pd.concat([melt(v, k) for k, v in feats.items()], axis=1)
    panel["fwd_ret_1m"] = melt(fwd, "fwd_ret_1m")
    panel["close"] = melt(me, "close")
    panel = panel.reset_index()

    # 재무 PIT 머지
    pit = pit_financials(fs, reb_dates)
    panel = panel.merge(pit, on=["date", "Code"], how="left")

    # 밸류/배당 팩터: 시점가격으로 재계산 (스냅샷 PER/PBR 미사용)
    px = panel["close"]
    panel["pbr"] = px / panel["BPS(원)"]
    panel["bm"]  = panel["BPS(원)"] / px                  # book-to-market (높을수록 저평가)
    eps = panel["EPS(원)"]
    panel["per"] = np.where(eps > 0, px / eps, np.nan)
    panel["earnings_yield"] = eps / px                    # 이익수익률 (음수 허용)
    panel["div_yield"] = panel["현금DPS(원)"] / px
    panel["mktcap"] = px * panel["발행주식수(보통주)"]
    panel["roe"] = panel["ROE(%)"]
    panel["roa"] = panel["ROA(%)"]
    panel["debt_ratio"] = panel["부채비율"]
    panel["op_margin"] = panel["영업이익률"]
    panel["net_margin"] = panel["순이익률"]
    panel["fcf_yield"] = panel["FCF"] / panel["mktcap"]        # FCF 수익률
    panel["sales_yield"] = panel["매출액"] / panel["mktcap"]   # 매출 수익률

    # ---- 가치평가 점수(val_score): point-in-time 횡단면 점수 (미래참조 없음) ----
    # 각 월(date) 안에서만 z-score -> 그 시점까지 공시된 재무·가격만 사용
    def cs_z(col):
        return panel.groupby("date")[col].transform(_winz_z)
    value_pillar = pd.concat([
        cs_z("earnings_yield"), cs_z("bm"), cs_z("div_yield"),
        cs_z("fcf_yield"), cs_z("sales_yield"),
    ], axis=1).mean(axis=1)                                    # 쌀수록(저평가) ↑
    quality_pillar = pd.concat([
        cs_z("roe"), cs_z("op_margin"), -cs_z("debt_ratio"),
    ], axis=1).mean(axis=1)                                    # 우량할수록 ↑
    panel["value_pure"] = value_pillar                         # 순수 저평가 정도(z)
    raw = 0.7 * value_pillar + 0.3 * quality_pillar            # 퀄리티 조정 가치
    # 월별 백분위(0~100): 높을수록 '재무 대비 저평가·매력적'
    panel["val_score"] = panel.assign(_r=raw).groupby("date")["_r"] \
        .rank(pct=True).mul(100).round(1)

    # 매크로 월말 + 레짐
    m = macro.copy(); m.index = pd.to_datetime(m.index)
    mm = m.reindex(reb_dates, method="ffill")
    mm["kospi_mom_3m"] = mm["KOSPI"].pct_change(3)
    mm["kospi_mom_6m"] = mm["KOSPI"].pct_change(6)
    mm["kospi_above_ma6"] = (mm["KOSPI"] > mm["KOSPI"].rolling(6).mean()).astype(float)
    mm["usdkrw_mom_3m"] = mm["USDKRW"].pct_change(3)
    mm["us10y_chg_3m"] = mm["US10Y"].diff(3)
    mm["vix_level"] = mm["VIX"]
    mm["yield_spread"] = mm["US_10y2y"]
    mm = mm.reset_index().rename(columns={"index": "date", "Date": "date"})
    if "date" not in mm.columns:
        mm = mm.rename(columns={mm.columns[0]: "date"})
    panel = panel.merge(mm, on="date", how="left")

    panel = panel.merge(uni[["Code", "Name"]], on="Code", how="left")
    panel.to_parquet(DATA / "panel.parquet", index=False)
    print(f"[panel] rows={len(panel)} dates={panel['date'].nunique()} "
          f"codes={panel['Code'].nunique()} cols={panel.shape[1]}")
    print("date range:", panel["date"].min().date(), "~", panel["date"].max().date())
    cov = panel.dropna(subset=["bm"]).groupby("date")["Code"].count()
    print("재무 커버리지(월별 종목수) 평균:", int(cov.mean()))

if __name__ == "__main__":
    main()
