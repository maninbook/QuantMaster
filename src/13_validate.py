"""
13. 결합 개장신호 검증: (3) 시장보정 알파  (4) 신호일의 +5% 도달률
 - 시장보정: 같은 날 전 종목 평균 fwd0905를 빼서 공통 드리프트 제거 → 순수 횡단면 알파
 - 5% 도달률: 신호일이 평소보다 일중 +5%(/+3%) 더 자주 가는지
출력: results/validate_summary.txt
"""
import warnings; warnings.filterwarnings("ignore")
import sys, glob
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA, RESULTS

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
        prev_close = None
        for d in sorted(g["date"].unique()):
            day = g[g["date"] == d].sort_values("datetime")
            if len(day) < 30:
                prev_close = day["close"].iloc[-1] if len(day) else prev_close; continue
            op, c0905, cl = day["open"].iloc[0], at(day, "09:05"), day["close"].iloc[-1]
            vol5 = day[day["hm"] <= "09:05"]["volume"].sum()
            dmaxhi = day["high"].max()
            post = day[day["hm"] > "09:05"]
            post_maxhi = post["high"].max() if len(post) else cl
            rows.append(dict(code=code, date=d, gap=(op/prev_close-1) if prev_close else np.nan,
                             early5=c0905/op-1, vol5=vol5, fwd0905=cl/c0905-1,
                             reach5_open=(dmaxhi/op-1) >= 0.05, reach3_open=(dmaxhi/op-1) >= 0.03,
                             reach5_entry=(post_maxhi/c0905-1) >= 0.05))
            prev_close = cl
    t = pd.DataFrame(rows).sort_values(["code", "date"])
    t["vol5_ratio"] = t["vol5"] / t.groupby("code")["vol5"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    t["mkt"] = t.groupby("date")["fwd0905"].transform("mean")     # 그날 시장 드리프트
    t["adj"] = t["fwd0905"] - t["mkt"]                            # 시장보정 알파
    return t

def main():
    out = []
    def log(*a):
        s = " ".join(str(x) for x in a); print(s); out.append(s)
    t = build().replace([np.inf, -np.inf], np.nan)
    sig_mask = (t["gap"] > 0) & (t["vol5_ratio"] > 1.5) & (t["early5"] > 0)
    t = t.dropna(subset=["gap", "vol5_ratio", "early5", "fwd0905", "adj"])
    sig = t[(t["gap"] > 0) & (t["vol5_ratio"] > 1.5) & (t["early5"] > 0)]
    non = t[~((t["gap"] > 0) & (t["vol5_ratio"] > 1.5) & (t["early5"] > 0))]
    log(f"=== 결합 개장신호 검증 (종목 {t.code.nunique()} / 신호 {len(sig)}건 / 비신호 {len(non)}건) ===")

    # (3) 시장보정
    log("\n[3] 시장보정 알파 (같은 날 전종목 평균 차감, 09:05→종가)")
    log(f"   원시(raw)   : 신호일 {sig.fwd0905.mean()*100:+.3f}% vs 비신호 {non.fwd0905.mean()*100:+.3f}%")
    log(f"   시장보정(adj): 신호일 {sig.adj.mean()*100:+.3f}% vs 비신호 {non.adj.mean()*100:+.3f}%")
    tstat, p = stats.ttest_1samp(sig["adj"], 0)
    log(f"   신호일 보정알파 평균 {sig.adj.mean()*100:+.3f}% (t={tstat:+.2f}, p={p:.3f}, 승률 {(sig.adj>0).mean()*100:.1f}%)")
    log(f"   → 비용 0.35% 고려시 보정알파가 그보다 커야 실전 의미. "
        f"{'베타 제거 후에도 양(+)' if sig.adj.mean()>0 else '보정하니 사라짐(주로 베타였음)'}")

    # (4) 5% 도달률
    log("\n[4] 일중 +5%/+3% 도달률 — 신호일 vs 전체")
    log(f"   전체 종목-일: +5%(시가대비) {t.reach5_open.mean()*100:.1f}% / +3% {t.reach3_open.mean()*100:.1f}%")
    log(f"   신호일       : +5%(시가대비) {sig.reach5_open.mean()*100:.1f}% / +3% {sig.reach3_open.mean()*100:.1f}%")
    log(f"   신호일 09:05진입 기준 +5% 도달: {sig.reach5_entry.mean()*100:.1f}% "
        f"(전체 진입기준 {t.reach5_entry.mean()*100:.1f}%)")
    lift = sig.reach5_open.mean() / t.reach5_open.mean() if t.reach5_open.mean() else np.nan
    log(f"   → 신호일이 +5% 갈 확률이 평소의 {lift:.1f}배")

    Path(RESULTS / "validate_summary.txt").write_text("\n".join(out), encoding="utf-8")
    log("\n저장: results/validate_summary.txt")

if __name__ == "__main__":
    main()
