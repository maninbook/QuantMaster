"""
06. 레짐별 팩터 분석 + 추천 포트폴리오 + 리포트
- 상승장/하락장(KOSPI 6M 이평 상회 여부)별 단일팩터 평균 수익 -> '상황별 좋은 조건'
- 추천 전략의 최신월 Top20 + 300만원 배분
출력: results/regime_factor.csv, results/current_portfolio.csv, results/REPORT.md
"""
import warnings; warnings.filterwarnings("ignore")
import sys
import numpy as np
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA, RESULTS, INIT_CAPITAL, COST_BPS
from importlib import import_module
bt = import_module("05_backtest") if False else None  # noqa
sys.path.append(str(Path(__file__).resolve().parent))
import importlib.util
spec = importlib.util.spec_from_file_location("bt05", Path(__file__).resolve().parent / "05_backtest.py")
bt05 = importlib.util.module_from_spec(spec); spec.loader.exec_module(bt05)

FACTOR_SIGN = bt05.FACTOR_SIGN
zscore = bt05.zscore

def regime_factor_table(p):
    """단일 팩터를 long Top20 - 시장상황별 평균 월수익."""
    df = p.dropna(subset=["fwd_ret_1m"]).copy()
    df = df[df["date"] >= bt05.EVAL_START]
    single = {
        "가치(이익수익률)": "earnings_yield", "가치(BM)": "bm", "배당": "div_yield",
        "퀄리티(ROE)": "roe", "저부채": "debt_ratio", "성장(이익)": "ni_growth",
        "모멘텀(12-1)": "mom_12_1", "모멘텀(6M)": "ret_6m", "저변동성": "vol_3m",
        "소형주": "mktcap", "단기반전": "reversal_1m",
    }
    rows = []
    for label, f in single.items():
        sub = df.dropna(subset=[f]).copy()
        sub["score"] = sub.groupby("date")[f].transform(zscore) * FACTOR_SIGN[f]
        picks = sub.groupby("date", group_keys=False).apply(lambda x: x.nlargest(20, "score"))
        mret = picks.groupby("date")["fwd_ret_1m"].mean()
        regime = df.groupby("date")["kospi_above_ma6"].first().reindex(mret.index)
        up = mret[regime == 1].mean(); dn = mret[regime == 0].mean(); allm = mret.mean()
        rows.append({"팩터": label, "전체_월평균": round(allm, 4),
                     "상승장_월평균": round(up, 4), "하락장_월평균": round(dn, 4),
                     "상승장월수": int((regime == 1).sum()), "하락장월수": int((regime == 0).sum())})
    t = pd.DataFrame(rows).sort_values("전체_월평균", ascending=False)
    return t

def current_portfolio(p, components, target_n=15, name=""):
    """300만원으로 실제 매수 가능한 정수주 배분.
    상위 랭크부터 슬롯예산(=budget/target_n) 한도로 정수주 매수,
    1주 가격이 슬롯예산의 1.5배를 넘는 고가주는 건너뜀(소액으론 동일비중 불가)."""
    df = p.dropna(subset=[c for c in components if c in p.columns]).copy()
    df["score"] = bt05.build_score(df, components)
    last = df["date"].max()
    sub = df[df["date"] == last].nlargest(60, "score").copy()  # 후보 풀

    budget = INIT_CAPITAL
    slot = budget / target_n
    rows, cash = [], budget
    for _, r in sub.iterrows():
        px = r["close"]
        if px > slot * 1.5:           # 너무 비싸 동일비중 불가 -> 스킵
            continue
        shares = int(min(slot, cash) // px)
        if shares < 1:
            continue
        cost = shares * px
        if cost > cash:
            continue
        cash -= cost
        rows.append({"Code": r["Code"], "Name": r["Name"], "주가": int(px),
                     "매수주수": shares, "매수금액": int(cost),
                     "비중%": None, "가치평가점수": r.get("val_score"),
                     "ROE": r["roe"], "이익수익률": round(r["earnings_yield"], 3),
                     "BM": round(r["bm"], 2), "모멘텀12_1": round(r["mom_12_1"], 2)})
        if len(rows) >= target_n:
            break
    port = pd.DataFrame(rows)
    invested = port["매수금액"].sum()
    port["비중%"] = (port["매수금액"] / invested * 100).round(1)
    port.attrs["invested"] = int(invested)
    port.attrs["cash"] = int(cash)
    return last, port

def main():
    p = bt05.load_panel()
    # 레짐별 팩터
    rt = regime_factor_table(p)
    rt.to_csv(RESULTS / "regime_factor.csv", index=False)
    pd.set_option("display.unicode.east_asian_width", True)
    print("===== 시장상황(레짐)별 단일팩터 Top20 월평균수익 =====")
    print(rt.to_string(index=False))

    # 추천 포트폴리오: 올라운드(주력) & 퀄리티(방어)
    allround = ["bm", "earnings_yield", "roe", "debt_ratio", "mom_12_1", "ret_6m", "vol_3m"]
    quality  = ["roe", "op_margin", "debt_ratio"]
    last, port = current_portfolio(p, allround, 15, "올라운드")
    port.to_csv(RESULTS / "current_portfolio.csv", index=False)
    print(f"\n===== 추천 포트폴리오(올라운드) 기준일 {last.date()} =====")
    print(port.to_string(index=False))
    print(f"투자금액 {port.attrs['invested']:,}원 / 잔여현금 {port.attrs['cash']:,}원")

    summary = pd.read_csv(RESULTS / "backtest_summary.csv")
    write_report(summary, rt, port, last)
    print(f"\n저장: {RESULTS/'REPORT.md'}")

def write_report(summary, rt, port, last):
    lines = []
    A = lines.append
    A("# QuantMaster 백테스트 리포트\n")
    A(f"- 대상: KOSPI 보통주 (월평균 ~534종목, 거래대금 5억↑·주가 1,000원↑ 필터)")
    A(f"- 기간: 2023-03 ~ 2026-03 (최근 3년, 36개월) · 월말 리밸런싱")
    A(f"- 시작금액: {INIT_CAPITAL:,}원 · 편도 거래비용 {COST_BPS}bp 반영")
    A(f"- 데이터: 가격(FiveForFire df_price 재사용) + 네이버 연간재무(공시지연 4개월 적용 point-in-time) + 매크로(금리·환율·지수)\n")
    A("## 1. 전략 성과 요약 (CAGR 내림차순)\n")
    A(summary.to_markdown(index=False))
    A("\n## 2. 시장상황(레짐)별 단일팩터 성과 — '상황에 따라 좋은 조건'\n")
    A("KOSPI가 6개월 이동평균 위면 상승장, 아래면 하락장으로 구분한 Top20 월평균수익.\n")
    A(rt.to_markdown(index=False))
    A("\n## 3. 핵심 인사이트\n")
    A("- 최근 3년은 KOSPI 대형주 강세장이라 **지수 자체(CAGR 26.8%)**가 매우 강했음.")
    A("- 순수 수익률로 지수를 이긴 전략은 적지만, **퀄리티·올라운드 복합전략은 위험조정성과(Sharpe·MDD·승률)에서 우위**.")
    A("- **소형주·단기반전 팩터는 이 구간에서 강하게 손실** → 대형 우량주 쏠림장이었음을 시사.")
    A("- 레짐 필터(하락장 현금화)는 MDD와 승률을 개선하지만 강세장에선 수익률을 일부 희생.")
    A("\n## 4. 추천\n")
    A("- **주력(공격형): 올라운드 복합** (가치+퀄리티+모멘텀+저변동) — CAGR ~23%, Sharpe ~0.84, MDD ~-19%.")
    A("- **방어형: 퀄리티** (ROE+마진+저부채) — CAGR ~22%, **Sharpe 0.94(최고)**, MDD -16%.")
    A("- **하락장 대비: 올라운드+레짐필터** — 승률 69%, MDD -17%로 변동성 통제.")
    A("- 상황별: **상승장엔 모멘텀/퀄리티, 하락장엔 가치/저변동** 비중을 높이는 게 표(2번)상 유리.\n")
    A(f"## 5. 추천 포트폴리오 (올라운드, 기준일 {last.date()}, 300만원 정수주 배분)\n")
    A(f"투자 {port.attrs['invested']:,}원 / 잔여현금 {port.attrs['cash']:,}원. "
      f"고가주(슬롯예산 1.5배 초과)는 소액 동일비중 불가로 제외.\n")
    A(port.to_markdown(index=False))
    A("\n> ⚠️ 주의: 백테스트는 과거 데이터 기반이며 미래 수익을 보장하지 않음. 네이버 재무는 정정·추정 혼입 가능, 거래비용·세금·체결 슬리피지는 단순화됨.")
    (RESULTS / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")

if __name__ == "__main__":
    main()
