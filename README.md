# QuantMaster — KOSPI · S&P500 팩터 백테스트

월 리밸런싱 팩터 전략(모멘텀·변동성·가치·퀄리티)의 백테스트 파이프라인.
Out-of-Sample walk-forward 검증, point-in-time 재무 처리로 look-ahead bias를
차단하고, 선형 팩터조합과 LightGBM을 동일 조건에서 비교한다. 국내(KOSPI)와
미국(S&P500) 두 시장에 각각 적용했다. 시작금액 300만원 기준.

## 핵심 결과

### 미국 S&P500 — 단순 선형 팩터조합이 ML을 이긴다

OOS 2017–2026(113개월), 상위 50종목 월간 동일가중, 편도 비용 10bp.

![US 자산곡선](us/results/us_fund_equity.png)

| 전략 | 연수익률 | MDD | Sharpe |
|---|---|---|---|
| 가격+재무 (선형) ★ | 21.8% | −20.8% | **1.08** |
| 가격팩터 (선형) | 21.3% | −18.8% | 1.04 |
| 가격+재무 (LightGBM) | 24.0% | −31.5% | 0.88 |
| S&P500 동일가중 (벤치) | 16.8% | −23.9% | 0.83 |

LightGBM은 연수익률이 가장 높지만 MDD가 선형모델의 약 2배(−31.5% vs −20.8%)라,
위험조정 성과(Sharpe)로는 선형 팩터조합에 뒤진다. rank 타깃·섹터 피처·역변동성
가중으로 튜닝해도 단순 선형을 넘지 못했다. ML의 추가수익은 "더 똑똑"이 아니라
"더 공격적(고위험)"이라는 것이 이 실험의 결론이다. 가장 강한 신호는 여전히
모멘텀·저변동성으로, 학계 결과(GKX 등)와 일치한다.

### 국내 KOSPI — 퀄리티·복합 전략의 위험조정 우위

최근 3년(2023-03~2026-03), 월 리밸런싱.

![KR 자산곡선](results/equity_top.png)

최근 3년은 KOSPI 대형주 강세장이라 지수 자체가 강했고, 그 안에서 **퀄리티
(ROE+마진+저부채, Sharpe 0.94)와 복합 전략**이 위험조정 성과에서 우위였다.
레짐별로는 상승장에서 가치·배당, 하락장에서 모멘텀·퀄리티가 유효했다.

## 방법론

- point-in-time 처리로 look-ahead bias 차단: 재무는 공시일(filed) 기준 as-of
  머지, 국내 네이버 연간 재무는 회계연도말+4개월 공시지연을 적용. PER/PBR은
  스냅샷가격이 아닌 시점가격으로 재계산.
- walk-forward Out-of-Sample 검증(매 12개월 재학습), 편도 거래비용 반영(KR 30bp,
  US 10bp).
- 생존편향 주의: 현재 구성종목 기준이라 절대수익은 과대. 벤치마크도 동일 편향을
  가지므로 "모델 간 상대 비교"를 핵심 결론으로 본다.

## 데이터 소스

- 국내 가격: 일봉 재사용(2022-01~2026-03), 재무: `fdr.SnapDataReader('NAVER/FINSTATE-Y/{code}')`,
  매크로: FDR(KOSPI·USDKRW·VIX 등) + FRED(국채금리).
- 미국 가격: FDR로 S&P500 499종목 일봉(2010~2026, 수정종가), 재무: SEC EDGAR
  companyfacts API(무료·공시일 포함 point-in-time)로 순이익·자본·주식수 수집.
- 원천 데이터(대용량·라이선스)는 저장소에 포함하지 않는다. 아래 파이프라인으로 재생성.

## 실행 순서

```bash
source .venv/bin/activate   # pandas 2.2.3 (시스템 pandas 3.0은 pykrx와 충돌하여 격리)

# 국내(KOSPI)
python src/01_collect_financials.py   # 연간 재무제표 수집
python src/02_collect_macro.py        # 금리/환율/지수
python src/03_build_prices.py         # 가격 패널
python src/04_build_panel.py          # 월별 팩터 패널 (point-in-time)
python src/05_backtest.py             # 전략 스윕 -> results/
python src/06_report.py               # 레짐분석 + 추천 포트폴리오

# 미국(S&P500)
python us/01_collect.py               # S&P500 일봉 수집
python us/02_panel.py                 # 월간 팩터 패널
python us/03_backtest.py              # 선형 vs LightGBM
python us/04_ml_tuned.py              # ML 튜닝 비교
python us/05_fundamentals.py          # SEC EDGAR 재무 (point-in-time)
python us/06_fund_backtest.py         # 가격 vs 가격+재무
```

KIS OpenAPI 자격증명(분봉 수집 `src/09_kis_minute.py` 전용)은 `.env`로 설정한다
(`.env.example` 참고).

## 구조

```
QuantMaster/
├── src/            국내(KOSPI) 파이프라인 (수집·패널·백테스트·리포트·분봉·일중전략)
├── us/             미국(S&P500) 파이프라인 (선형 vs LightGBM, SEC EDGAR 재무)
├── results/        성과 차트·요약·전략노트 (STRATEGY_NOTES.md)
├── config.py       공통 설정
└── .env.example    KIS 자격증명 템플릿
```

전체 전략 기록: `results/STRATEGY_NOTES.md`(국내), `us/US_STRATEGY_NOTES.md`(미국).

## 스택

Python · pandas · NumPy · scikit-learn · LightGBM · FinanceDataReader · matplotlib
