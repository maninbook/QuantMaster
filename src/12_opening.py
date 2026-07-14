"""
12. 개장(09:00~) 신호의 그날 지속성 검증
세 가설을 '개장 시점에 관측 가능한 신호'로 정량화하고, 이후 종가까지의 지속성을 측정.
 H1 갭상승 지속:  gap = 시가/전일종가-1
 H2 개장 거래량 폭발: vol5_ratio = (09:00~09:05 거래량) / 직전20일 동시간대 평균
 H3 전일강세 지속:  prior_ret = 전일 종가수익
 H4 개장 5분 모멘텀: early5 = 09:05종가/시가-1
관측 시점 = 09:05 (개장 5분 관찰 후 진입 가정).
성과 = 09:05 → 종가 수익 (룩어헤드 없음: 신호는 09:05까지 정보만, 비용 0.35% 별도표시)
출력: results/opening_summary.txt
"""
import warnings; warnings.filterwarnings("ignore")
import sys, glob
import numpy as np
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA, RESULTS

RT_COST = 0.0035

def at(day, hm, col="close"):
    r = day[day["hm"] <= hm]
    return r[col].iloc[-1] if len(r) else np.nan

def build():
    fs = sorted(glob.glob(str(DATA / "minute" / "*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    df["date"] = df["datetime"].dt.normalize()
    df["hm"] = df["datetime"].dt.strftime("%H:%M")
    rows = []
    for code, g in df.groupby("code"):
        days = sorted(g["date"].unique())
        prev_close = prev_dret = None
        for d in days:
            day = g[g["date"] == d].sort_values("datetime")
            if len(day) < 30:
                prev_close = day["close"].iloc[-1] if len(day) else prev_close
                continue
            op = day["open"].iloc[0]
            c0905, c0930, cl = at(day, "09:05"), at(day, "09:30"), day["close"].iloc[-1]
            vol5 = day[day["hm"] <= "09:05"]["volume"].sum()
            rows.append(dict(
                code=code, date=d, open=op, c0905=c0905, c0930=c0930, close=cl, vol5=vol5,
                gap=(op / prev_close - 1) if prev_close else np.nan,
                prior_ret=prev_dret if prev_dret is not None else np.nan,
                early5=c0905 / op - 1,
                fwd0905=cl / c0905 - 1,           # 성과: 09:05→종가
                fwd0930=cl / c0930 - 1,           # 참고: 09:30→종가
                day=cl / op - 1,
            ))
            prev_close, prev_dret = cl, cl / op - 1
    t = pd.DataFrame(rows)
    # 개장5분 거래량의 직전20일 동종목 평균 대비 비율 (shift로 당일 제외)
    t = t.sort_values(["code", "date"])
    t["vol5_ma"] = t.groupby("code")["vol5"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    t["vol5_ratio"] = t["vol5"] / t["vol5_ma"]
    return t

def bucket_report(t, col, fwd, log, label, edges=None):
    s = t.replace([np.inf, -np.inf], np.nan).dropna(subset=[col, fwd])
    if edges:
        s = s.assign(b=pd.cut(s[col], edges))
    else:
        s = s.assign(b=pd.qcut(s[col].rank(method="first"), 5,
                               labels=["Q1(최저)", "Q2", "Q3", "Q4", "Q5(최고)"]))
    g = s.groupby("b").agg(forward평균=(fwd, "mean"), 상승확률=(fwd, lambda x: (x > 0).mean()),
                           n=(fwd, "size"))
    g["forward평균"] *= 100
    from scipy import stats
    r, p = stats.spearmanr(s[col], s[fwd])
    log(f"\n[{label}] '{col}' 5분위 → {fwd}(09:05→종가) 지속성  (순위상관 ρ={r:+.3f}, p={p:.1e})")
    log(g.round(3).to_string())
    return r

def main():
    out = []
    def log(*a):
        s = " ".join(str(x) for x in a); print(s); out.append(s)
    t = build()
    log(f"=== 개장신호 지속성 (종목 {t.code.nunique()} × 유효 종목-일 {t.fwd0905.notna().sum()}) ===")
    log("성과지표 fwd0905 = 09:05종가 대비 당일 종가 수익 (왕복비용 0.35% 별도)")

    bucket_report(t, "gap", "fwd0905", log, "H1 갭")
    bucket_report(t, "vol5_ratio", "fwd0905", log, "H2 개장거래량폭발")
    bucket_report(t, "prior_ret", "fwd0905", log, "H3 전일강세")
    bucket_report(t, "early5", "fwd0905", log, "H4 개장5분모멘텀")

    # 결합 신호: 갭상승 + 거래량폭발 + 개장5분 양봉
    log("\n[결합] 갭>0 & 거래량비율>1.5 & 개장5분>0  (호랑이 등 후보)")
    sig = t.replace([np.inf, -np.inf], np.nan).dropna(subset=["gap", "vol5_ratio", "early5", "fwd0905"])
    cond = (sig["gap"] > 0) & (sig["vol5_ratio"] > 1.5) & (sig["early5"] > 0)
    hit, base = sig[cond], sig
    log(f"   신호발생 {len(hit)}건 / 전체 {len(base)} ({len(hit)/len(base)*100:.1f}%)")
    if len(hit):
        log(f"   신호일 09:05→종가: 평균 {hit['fwd0905'].mean()*100:+.3f}% (비용후 {hit['fwd0905'].mean()*100-0.35:+.3f}%), "
            f"승률 {(hit['fwd0905']>0).mean()*100:.1f}%")
        log(f"   비신호일 평균: {base[~cond]['fwd0905'].mean()*100:+.3f}%  → 차이가 비용(0.35%)보다 커야 의미")

    # 전일강세 → 익일 갭(오버나잇) 점검
    from scipy import stats
    s2 = t.dropna(subset=["prior_ret", "gap"])
    r, _ = stats.pearsonr(s2["prior_ret"], s2["gap"])
    log(f"\n[오버나잇] 전일 종가수익 → 익일 시가갭 상관 r={r:+.3f} "
        f"({'전일강세가 익일 갭상승으로 이어짐' if r>0.1 else '약함'})")

    Path(RESULTS / "opening_summary.txt").write_text("\n".join(out), encoding="utf-8")
    log("\n저장: results/opening_summary.txt")

if __name__ == "__main__":
    main()
