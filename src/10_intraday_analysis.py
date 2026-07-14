"""
10. 장중(일중) 분석 — 가설: '아침 변동성 구간에서 그날의 승자가 결정된다'
검증:
 1) 시간대별 변동성/거래량 프로파일 (아침에 정말 집중되나)
 2) 아침 수익률(개장~09:30/10:00)이 '그날 나머지(→종가)'를 예측하나 (지속 vs 반전)
 3) 분위별 단조성, 회귀 베타, 적중률
 4) 오프닝레인지 돌파(ORB) → 종가까지 수익
 5) 횡단면: 아침 상승 상위 종목이 그날 승자가 되나 (가용 종목 한정)
출력: results/intraday_*.png, results/intraday_summary.txt
"""
import warnings; warnings.filterwarnings("ignore")
import sys, glob
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "AppleGothic"; plt.rcParams["axes.unicode_minus"] = False
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA, RESULTS

def load_minute():
    fs = sorted(glob.glob(str(DATA / "minute" / "*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    df["date"] = df["datetime"].dt.normalize()
    df["hm"] = df["datetime"].dt.strftime("%H:%M")
    df["ret1"] = df.groupby(["code", "date"])["close"].pct_change()
    return df

def at(day, hm, col="close"):
    r = day[day["hm"] <= hm]
    return r[col].iloc[-1] if len(r) else np.nan

def build_daystats(df):
    rows = []
    for (code, date), day in df.groupby(["code", "date"]):
        day = day.sort_values("datetime")
        if len(day) < 60:
            continue
        op = day["open"].iloc[0]
        p0930, p1000, pcl = at(day, "09:30"), at(day, "10:00"), day["close"].iloc[-1]
        mret30 = p0930 / op - 1
        mret60 = p1000 / op - 1
        rod30 = pcl / p0930 - 1                       # 09:30 이후 종가까지
        rod60 = pcl / p1000 - 1                       # 10:00 이후 종가까지
        dret = pcl / op - 1
        mvol = day[day["hm"] <= "09:30"]["ret1"].std()      # 아침 변동성
        dvol = day["ret1"].std()
        morn = day[day["hm"] <= "09:30"]
        orhi, orlo = morn["high"].max(), morn["low"].min()  # 오프닝레인지(첫30분)
        after = day[day["hm"] > "09:30"]
        brk_up = (after["high"] > orhi).any()
        # 돌파 시각 이후 종가까지
        bret = np.nan
        if brk_up:
            bt = after[after["high"] > orhi]["close"].iloc[0]
            bret = pcl / bt - 1
        mvshare = morn["volume"].sum() / day["volume"].sum()
        rows.append(dict(code=code, date=date, mret30=mret30, mret60=mret60,
                         rod30=rod30, rod60=rod60, dret=dret, mvol=mvol, dvol=dvol,
                         brk_up=brk_up, bret=bret, mvshare=mvshare))
    return pd.DataFrame(rows)

def main():
    out = []
    def log(*a):
        s = " ".join(str(x) for x in a); print(s); out.append(s)

    df = load_minute()
    nstk, nday = df["code"].nunique(), df["date"].nunique()
    log(f"=== 일중 분석 (가용 {nstk}종목 × {nday}일, 1분봉 {len(df):,}개) ===")

    # ---- 1) 시간대별 프로파일 ----
    prof = df.groupby("hm").agg(abs_ret=("ret1", lambda x: x.abs().mean()),
                                vol=("volume", "mean")).reset_index()
    prof = prof[(prof.hm >= "09:00") & (prof.hm <= "15:30")]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    ax[0].plot(prof.hm, prof.abs_ret * 100, color="crimson")
    ax[0].set_title("시간대별 평균 |1분 수익률| (%) — 변동성 프로파일")
    ax[1].plot(prof.hm, prof.vol, color="navy")
    ax[1].set_title("시간대별 평균 거래량")
    for a in ax:
        a.set_xticks(prof.hm[::30]); a.tick_params(axis="x", rotation=45); a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(RESULTS / "intraday_profile.png", dpi=120)
    mvol_share = prof[prof.hm <= "09:30"]["abs_ret"].sum() / prof["abs_ret"].sum()
    log(f"\n[1] 변동성 집중: 첫30분(09:00~09:30) 누적변동성이 하루의 {mvol_share*100:.1f}% 차지 "
        f"(시간균등 가정 8% 대비)")

    s = build_daystats(df)
    s = s.replace([np.inf, -np.inf], np.nan).dropna(subset=["mret30", "rod30", "dret"])
    log(f"    유효 종목-일 표본: {len(s):,}")

    # ---- 2) 아침수익률 -> 나머지수익률 예측 ----
    for mc, rc, lab in [("mret30", "rod30", "개장~09:30 → 09:30~종가"),
                        ("mret60", "rod60", "개장~10:00 → 10:00~종가")]:
        r, p = stats.pearsonr(s[mc], s[rc])
        rho, _ = stats.spearmanr(s[mc], s[rc])
        beta = np.polyfit(s[mc], s[rc], 1)[0]
        log(f"\n[2] {lab}")
        log(f"    상관 r={r:+.3f} (p={p:.1e}), Spearman={rho:+.3f}, 회귀기울기 β={beta:+.3f}")
        log(f"    해석: {'지속(아침↑→오후도↑)' if r>0.03 else '반전(아침↑→오후↓)' if r<-0.03 else '예측력 미미'}")

    # ---- 3) 아침수익 분위별 '나머지수익' ----
    s["q"] = pd.qcut(s["mret30"].rank(method="first"), 5, labels=["Q1(최약)", "Q2", "Q3", "Q4", "Q5(최강)"])
    qt = s.groupby("q").agg(나머지수익_평균=("rod30", "mean"), 종가까지_평균=("dret", "mean"),
                            상승확률=("rod30", lambda x: (x > 0).mean()), n=("rod30", "size"))
    qt[["나머지수익_평균", "종가까지_평균"]] *= 100
    log("\n[3] 아침(개장~09:30) 수익률 5분위별 이후 성과 (%)")
    log(qt.round(3).to_string())

    # ---- 4) 오프닝레인지 돌파 ----
    brk = s.dropna(subset=["bret"])
    log(f"\n[4] 오프닝레인지(첫30분 고가) 상향돌파 발생일 {s['brk_up'].mean()*100:.1f}%")
    log(f"    돌파시점→종가 평균수익 {brk['bret'].mean()*100:+.2f}%, 상승확률 {(brk['bret']>0).mean()*100:.1f}%")
    log(f"    (참고) 비돌파일 종가수익 평균 {s[~s['brk_up']]['dret'].mean()*100:+.2f}%, "
        f"돌파일 종가수익 평균 {s[s['brk_up']]['dret'].mean()*100:+.2f}%")

    # ---- 5) 아침 변동성 크기 -> 그날 |움직임| ----
    s5 = s.replace([np.inf, -np.inf], np.nan).dropna(subset=["mvol", "dret"])
    r2, _ = stats.pearsonr(s5["mvol"], s5["dret"].abs())
    log(f"\n[5] 아침변동성(09:30까지 분산) vs 그날 |종가수익| 상관 r={r2:+.3f} "
        f"→ {'아침 변동성 큰 날 종가변동도 큼' if r2>0.1 else '관계 약함'}")

    # ---- 6) 횡단면: 아침 상위가 그날 승자? ----
    daily = []
    for date, g in s.groupby("date"):
        if g["code"].nunique() >= 5:
            daily.append(stats.spearmanr(g["mret30"], g["dret"])[0])
    if daily:
        daily = pd.Series(daily).dropna()
        log(f"\n[6] 횡단면(같은 날 종목간) 아침수익 vs 종가수익 순위상관: "
            f"평균 {daily.mean():+.3f}, 양(+)인 날 {(daily>0).mean()*100:.0f}% "
            f"(표본 {len(daily)}일, 종목수 적어 참고용)")

    Path(RESULTS / "intraday_summary.txt").write_text("\n".join(out), encoding="utf-8")
    log("\n저장: intraday_profile.png, intraday_summary.txt")

if __name__ == "__main__":
    main()
