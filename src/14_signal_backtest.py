"""
14. 개장 결합신호 일중 백테스트 (호랑이 등 + 익절)
 진입: 신호일(갭>0 & 개장5분 거래량>평소1.5배 & 개장5분 양봉) 09:05 종가 진입
 청산: 분봉 경로로 +TP 익절 / -SL 손절 / 미발생시 종가청산. 단일봉 양방향 터치는 손절 우선(보수적)
 비용: 왕복 0.35%
 산출: TP/SL 조합별 건당기대수익·승률·자산곡선(신호일만 매매, 그날 신호 종목 동일가중)
출력: results/signal_backtest.txt, results/signal_equity.png
"""
import warnings; warnings.filterwarnings("ignore")
import sys, glob
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "AppleGothic"; plt.rcParams["axes.unicode_minus"] = False
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA, RESULTS, INIT_CAPITAL

RT_COST = 0.0035
EXIT_HM = "15:20"

def at(day, hm, col="close"):
    r = day[day["hm"] <= hm]
    return r[col].iloc[-1] if len(r) else np.nan

def load_days():
    fs = sorted(glob.glob(str(DATA / "minute" / "*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    df["date"] = df["datetime"].dt.normalize()
    df["hm"] = df["datetime"].dt.strftime("%H:%M")
    return df

def signal_table(df):
    """각 종목-일의 신호 여부 + 진입가(09:05) + 그날 분봉 보관."""
    recs = {}
    meta = []
    for code, g in df.groupby("code"):
        prev_close = None
        vols = []
        for d in sorted(g["date"].unique()):
            day = g[g["date"] == d].sort_values("datetime")
            if len(day) < 30:
                prev_close = day["close"].iloc[-1] if len(day) else prev_close; continue
            op, c0905 = day["open"].iloc[0], at(day, "09:05")
            vol5 = day[day["hm"] <= "09:05"]["volume"].sum()
            ma = np.mean(vols[-20:]) if len(vols) >= 5 else np.nan
            gap = (op / prev_close - 1) if prev_close else np.nan
            early5 = c0905 / op - 1
            ratio = vol5 / ma if ma and ma > 0 else np.nan
            sig = (gap > 0) and (ratio > 1.5) and (early5 > 0)
            if sig:
                recs[(code, d)] = (day, c0905)
                meta.append(dict(code=code, date=d, entry=c0905))
            vols.append(vol5); prev_close = day["close"].iloc[-1]
    return recs, pd.DataFrame(meta)

def simulate(day, entry, tp, sl):
    tp_px, sl_px = entry * (1 + tp), entry * (1 - sl)
    after = day[day["hm"] > "09:05"]
    for _, b in after.iterrows():
        if b["low"] <= sl_px and b["high"] >= tp_px:
            return -sl, "SL"
        if b["low"] <= sl_px:
            return -sl, "SL"
        if b["high"] >= tp_px:
            return tp, "TP"
    cl = after[after["hm"] <= EXIT_HM]
    px = cl["close"].iloc[-1] if len(cl) else after["close"].iloc[-1]
    return px / entry - 1, "CLOSE"

def backtest(recs, tp, sl):
    rows = []
    for (code, d), (day, entry) in recs.items():
        r, how = simulate(day, entry, tp, sl)
        rows.append(dict(date=d, code=code, ret=r - RT_COST, how=how))
    t = pd.DataFrame(rows)
    daily = t.groupby("date")["ret"].mean().sort_index()   # 그날 신호종목 동일가중
    eq = (1 + daily).cumprod() * INIT_CAPITAL
    return dict(
        tp=tp, sl=sl, n=len(t),
        TP율=(t.how == "TP").mean(), SL율=(t.how == "SL").mean(),
        승률=(t.ret > 0).mean(), 건당기대=t.ret.mean(),
        매매일수=len(daily), 누적수익=eq.iloc[-1] / INIT_CAPITAL - 1,
        최종자산=int(eq.iloc[-1]), eq=eq)

def main():
    out = []
    def log(*a):
        s = " ".join(str(x) for x in a); print(s); out.append(s)
    df = load_days()
    recs, meta = signal_table(df)
    nday = df["date"].nunique()
    log(f"=== 개장신호 일중 백테스트 (종목 {df.code.nunique()} × {nday}일, 신호 {len(meta)}건) ===")
    log(f"진입=신호일 09:05 종가 / 청산=TP·SL·종가 / 왕복비용 {RT_COST*100:.2f}% / 그날 신호종목 동일가중\n")
    log(f"{'TP/SL':>10} {'건수':>5} {'TP율':>6} {'SL율':>6} {'승률':>6} {'건당기대':>8} {'매매일':>6} {'누적수익':>8} {'최종자산':>11}")
    results = []
    for tp, sl in [(0.05, 0.02), (0.05, 0.03), (0.03, 0.02), (0.03, 0.015), (0.05, 0.99)]:
        r = backtest(recs, tp, sl); results.append(r)
        sltxt = "없음" if sl > 0.5 else f"{sl*100:.1f}%"
        log(f"{str(int(tp*100))+'%/'+sltxt:>10} {r['n']:>5} {r['TP율']*100:>5.1f}% {r['SL율']*100:>5.1f}% "
            f"{r['승률']*100:>5.1f}% {r['건당기대']*100:>+7.3f}% {r['매매일수']:>6} "
            f"{r['누적수익']*100:>+7.2f}% {r['최종자산']:>11,}")
    log(f"\n해석: 건당기대>0 이면 엣지. 표본 {len(meta)}건은 예비수준 — 200종목 수집완료 후 재검증 필요.")
    log("승률보다 '건당기대수익'과 손절규율이 핵심(소수의 TP가 다수 손절을 상쇄하는 구조).")

    # 자산곡선
    plt.figure(figsize=(11, 5.5))
    for r in results:
        sltxt = "노손절" if r["sl"] > 0.5 else f"SL{r['sl']*100:.1f}%"
        plt.plot(r["eq"].index, r["eq"].values, lw=1.6, label=f"TP{int(r['tp']*100)}%/{sltxt}")
    plt.axhline(INIT_CAPITAL, color="gray", ls="--", lw=0.8)
    plt.title("개장신호 일중전략 자산곡선 (신호일만 매매, 시작 300만원)")
    plt.ylabel("평가금액(원)"); plt.legend(fontsize=8); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(RESULTS / "signal_equity.png", dpi=120)
    Path(RESULTS / "signal_backtest.txt").write_text("\n".join(out), encoding="utf-8")
    log("\n저장: results/signal_backtest.txt, results/signal_equity.png")

if __name__ == "__main__":
    main()
