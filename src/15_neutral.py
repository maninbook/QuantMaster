"""
15. 개장신호 일중 — 하루 1종목(최강) + 시장중립(지수 헤지) 테스트
 - 하루 신호 중 '개장 거래량 폭발배율(vol5_ratio)' 최대 1종목만 진입
 - 청산: 익절없음 + -3% 손절 + 종가청산(15:20)
 - 시장중립: 같은 날 전종목 평균 09:05→종가 수익을 공매도(헤지)로 차감
 - 비용: 롱 왕복 0.35% + 헤지 왕복 0.10%
출력: results/neutral_summary.txt, results/neutral_equity.png
"""
import warnings; warnings.filterwarnings("ignore")
import sys, glob, importlib.util
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "AppleGothic"; plt.rcParams["axes.unicode_minus"] = False
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA, RESULTS, INIT_CAPITAL

spec = importlib.util.spec_from_file_location("sb", Path(__file__).resolve().parent / "14_signal_backtest.py")
sb = importlib.util.module_from_spec(spec); spec.loader.exec_module(sb)

LONG_COST, HEDGE_COST, SL = 0.0035, 0.0010, 0.03

def at(day, hm, col="close"):
    r = day[day["hm"] <= hm]
    return r[col].iloc[-1] if len(r) else np.nan

def build():
    df = sb.load_days()
    recs = []          # 신호 종목-일
    fwd_all = {}       # date -> [전종목 09:05→종가]
    for code, g in df.groupby("code"):
        prev_close, vols = None, []
        for d in sorted(g["date"].unique()):
            day = g[g["date"] == d].sort_values("datetime")
            if len(day) < 30:
                prev_close = day["close"].iloc[-1] if len(day) else prev_close; continue
            op, c0905, cl = day["open"].iloc[0], at(day, "09:05"), day["close"].iloc[-1]
            vol5 = day[day["hm"] <= "09:05"]["volume"].sum()
            ma = np.mean(vols[-20:]) if len(vols) >= 5 else np.nan
            fwd_all.setdefault(d, []).append(cl / c0905 - 1)         # 시장 프록시(전종목)
            ratio = vol5 / ma if ma and ma > 0 else np.nan
            sig = (prev_close and op > prev_close) and (ratio and ratio > 1.5) and (c0905 > op)
            if sig:
                recs.append(dict(code=code, date=d, ratio=ratio, day=day, entry=c0905))
            vols.append(vol5); prev_close = cl
    mkt = {d: np.mean(v) for d, v in fwd_all.items()}
    return pd.DataFrame(recs), mkt, df

def equity(daily):
    eq = (1 + daily.sort_index()).cumprod() * INIT_CAPITAL
    mdd = (eq / eq.cummax() - 1).min()
    return eq, mdd

def main():
    out = []
    def log(*a):
        s = " ".join(str(x) for x in a); print(s); out.append(s)
    sig, mkt, df = build()
    log(f"=== 1종목(최강)+시장중립 테스트 (종목 {df.code.nunique()} / {df.date.nunique()}일 / 신호 {len(sig)}건) ===")
    log(f"진입=하루 vol_ratio 최대 1종목 / 익절없음·SL-3%·종가청산 / 롱비용{LONG_COST*100:.2f}%+헤지{HEDGE_COST*100:.2f}%\n")

    # 하루 1종목(최강) 선택
    picks = sig.loc[sig.groupby("date")["ratio"].idxmax()].copy()
    rows = []
    for _, r in picks.iterrows():
        lr, how = sb.simulate(r["day"], r["entry"], 0.99, SL)   # 롱 실현수익
        m = mkt.get(r["date"], 0.0)
        rows.append(dict(date=r["date"], code=r["code"], how=how,
                         long=lr - LONG_COST,
                         neutral=(lr - m) - LONG_COST - HEDGE_COST,
                         mkt=m))
    t = pd.DataFrame(rows).sort_values("date")

    for col, lab in [("long", "① 1종목 롱온리(헤지無)"), ("neutral", "② 1종목 시장중립(헤지)")]:
        daily = t.set_index("date")[col]
        eq, mdd = equity(daily)
        log(f"{lab}")
        log(f"   거래 {len(t)}건 | 승률 {(t[col]>0).mean()*100:.1f}% | 건당기대 {t[col].mean()*100:+.3f}% | "
            f"누적 {eq.iloc[-1]/INIT_CAPITAL-1:+.2%} | MDD {mdd:+.1%} | 최종 {int(eq.iloc[-1]):,}원")

    # 참고: 시장중립 알파의 통계 유의성
    from scipy import stats
    tt, p = stats.ttest_1samp(t["neutral"], 0)
    log(f"\n시장중립 건당수익 평균 {t['neutral'].mean()*100:+.3f}% (t={tt:+.2f}, p={p:.3f})  "
        f"→ {'양(+) 유의' if p<0.05 and t['neutral'].mean()>0 else '유의하지 않음(≈0)'}")
    log(f"비교) 같은 날 시장(전종목) 평균수익 {t['mkt'].mean()*100:+.3f}%  "
        f"vs 최강신호 롱 {t['long'].mean()*100+LONG_COST*100:+.3f}%(비용전)")

    # 그래프
    plt.figure(figsize=(11, 5.5))
    for col, lab in [("long", "1종목 롱온리"), ("neutral", "1종목 시장중립")]:
        eq, _ = equity(t.set_index("date")[col])
        plt.plot(eq.index, eq.values, lw=1.7, label=lab)
    plt.axhline(INIT_CAPITAL, color="gray", ls="--", lw=0.8)
    plt.title("개장신호 — 하루1종목(최강) / 시장중립 (시작 300만원)")
    plt.ylabel("평가금액(원)"); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(RESULTS / "neutral_equity.png", dpi=120)
    Path(RESULTS / "neutral_summary.txt").write_text("\n".join(out), encoding="utf-8")
    log("\n저장: results/neutral_summary.txt, results/neutral_equity.png")

if __name__ == "__main__":
    main()
