"""
11. '호랑이 등에 올라타기' 일중 익절 전략 검증
가설/목표: 강하게 가는 종목에 올라타 +5% 먹고 나온다.
검증:
 A) 천장 점검: 하루 중 시가 대비 +5%/+3% 도달 빈도 (익절 가능성의 상한)
 B) 전략: 오프닝레인지(첫30분 고가) 상향돌파 시 진입 → 분봉 경로를 따라
    +TP 익절 / -SL 손절 / 미발생시 종가청산. TP/SL/진입조건 스윕.
 - 비용: 왕복 0.35%(세금+수수료+슬리피지) 차감, 단일봉 양방향 터치는 손절 우선(보수적)
출력: results/tiger_summary.txt
"""
import warnings; warnings.filterwarnings("ignore")
import sys, glob
import numpy as np
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA, RESULTS, INIT_CAPITAL

RT_COST = 0.0035          # 왕복 거래비용
OR_END = "09:30"          # 오프닝레인지 종료
EXIT_HM = "15:20"         # 종가청산 기준(마감직전)

def load():
    fs = sorted(glob.glob(str(DATA / "minute" / "*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    df["date"] = df["datetime"].dt.normalize()
    df["hm"] = df["datetime"].dt.strftime("%H:%M")
    return df

def ceiling_stats(df, log):
    rows = []
    for (c, d), g in df.groupby(["code", "date"]):
        op = g["open"].iloc[0]
        hi = g["high"].max()
        rows.append((hi / op - 1))
    s = pd.Series(rows)
    log("[A] 천장 점검 — 하루 중 시가 대비 최고 도달폭 분포 (종목-일 %d개)" % len(s))
    for thr in (0.02, 0.03, 0.05, 0.07, 0.10):
        log(f"    시가대비 +{thr*100:.0f}% 이상 도달한 비율: {(s>=thr).mean()*100:5.1f}%")
    log(f"    일중 고점 도달폭 중앙값 {s.median()*100:.2f}%, 평균 {s.mean()*100:.2f}%")

def simulate_trade(g, entry_px, tp, sl):
    """진입 이후 분봉 경로로 TP/SL/종가 결과 반환 (왕복비용 차감 전 수익률)."""
    tp_px, sl_px = entry_px * (1 + tp), entry_px * (1 - sl)
    after = g[g["hm"] > OR_END]
    for _, b in after.iterrows():
        hit_sl = b["low"] <= sl_px
        hit_tp = b["high"] >= tp_px
        if hit_sl and hit_tp:
            return -sl, "SL(동시봉,보수)"        # 보수적: 손절 우선
        if hit_sl:
            return -sl, "SL"
        if hit_tp:
            return tp, "TP"
    # 종가청산
    cl = after[after["hm"] <= EXIT_HM]
    px = cl["close"].iloc[-1] if len(cl) else after["close"].iloc[-1]
    return px / entry_px - 1, "CLOSE"

def run_strategy(df, tp, sl, log):
    trades = []
    for (c, d), g in df.groupby(["code", "date"]):
        g = g.sort_values("datetime")
        morn = g[g["hm"] <= OR_END]
        if len(morn) < 10:
            continue
        or_hi = morn["high"].max()
        after = g[g["hm"] > OR_END]
        brk = after[after["high"] > or_hi]
        if not len(brk):
            continue
        entry_px = or_hi                      # 돌파 레벨에서 체결 가정
        ret, how = simulate_trade(g, entry_px, tp, sl)
        trades.append(dict(code=c, date=d, ret=ret - RT_COST, how=how))
    t = pd.DataFrame(trades)
    if not len(t):
        log("  거래 없음"); return None
    n = len(t)
    tp_rate = (t["how"] == "TP").mean()
    sl_rate = t["how"].str.startswith("SL").mean()
    win = (t["ret"] > 0).mean()
    exp = t["ret"].mean()
    # 일별 동일가중(그날 신호들 균등 배분) 수익 → 자산곡선
    daily = t.groupby("date")["ret"].mean().sort_index()
    eq = (1 + daily).cumprod() * INIT_CAPITAL
    cagr_d = daily.mean()
    log(f"  TP={tp*100:.0f}% SL={sl*100:.0f}%: 거래 {n}건 | TP적중 {tp_rate*100:.1f}% "
        f"SL {sl_rate*100:.1f}% 종가청산 {(1-tp_rate-sl_rate)*100:.1f}%")
    log(f"     승률 {win*100:.1f}% | 건당기대수익 {exp*100:+.3f}% | "
        f"일평균(동일가중) {cagr_d*100:+.3f}% | 최종자산 {int(eq.iloc[-1]):,}원(300만 시작)")
    return exp

def main():
    out = []
    def log(*a):
        s = " ".join(str(x) for x in a); print(s); out.append(s)
    df = load()
    log(f"=== '호랑이 등' 일중 익절전략 검증 (종목 {df.code.nunique()} × 일수 {df.date.nunique()}) ===\n")
    ceiling_stats(df, log)
    log("\n[B] 오프닝레인지 돌파 진입 → TP/SL 룰 (왕복비용 0.35% 반영)")
    for tp, sl in [(0.05, 0.02), (0.05, 0.03), (0.03, 0.02), (0.03, 0.015), (0.02, 0.01)]:
        run_strategy(df, tp, sl, log)
    log("\n해석: 건당기대수익이 0보다 확실히 커야 '먹는' 전략. "
        "+5% 익절은 도달 자체가 드물어(천장 참고) 종가청산·손절이 대부분을 차지하기 쉬움.")
    Path(RESULTS / "tiger_summary.txt").write_text("\n".join(out), encoding="utf-8")
    log("\n저장: results/tiger_summary.txt")

if __name__ == "__main__":
    main()
