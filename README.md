# QuantMaster — KOSPI 퀀트 백테스트

KOSPI 보통주 대상 월 리밸런싱 팩터 백테스트. 시작금액 300만원, 최근 3년(2023-03~2026-03).

## 환경
```bash
source .venv/bin/activate   # pandas 2.2.3 (시스템 pandas 3.0은 pykrx와 충돌하여 격리)
```

## 실행 순서
```bash
python src/01_collect_financials.py   # 네이버 연간 재무제표 수집 -> data/financials_raw.parquet
python src/02_collect_macro.py        # 금리/환율/지수 (FDR+FRED) -> data/macro_daily.parquet
python src/03_build_prices.py         # 가격 패널(FiveForFire df_price 재사용) -> data/prices_*.parquet
python src/04_build_panel.py          # 월별 팩터 패널(point-in-time) -> data/panel.parquet
python src/05_backtest.py             # 전략 스윕 -> results/backtest_summary.csv, equity_top.png
python src/06_report.py               # 레짐분석+추천포트 -> results/REPORT.md
```

## 데이터 소스 / 주의
- **가격**: FiveForFire `df_price.csv` 재사용(읽기전용). 2022-01~2026-03.
- **재무**: `fdr.SnapDataReader('NAVER/FINSTATE-Y/{code}')` 연간 재무제표.
  미래 추정치(E)가 섞여 있어 **회계연도말+4개월 공시지연**을 적용해 point-in-time 처리(룩어헤드 방지).
- **매크로**: FDR(KOSPI/KOSDAQ/USDKRW/DXY/VIX/WTI/GOLD) + FRED(미·한 국채금리).
- **KRX 직접 엔드포인트(전종목 PER/PBR 스냅샷)는 이 환경에서 차단**됨 → 위 우회 경로 사용.
- PER/PBR/배당수익률은 스냅샷가격이 아닌 **시점가격으로 재계산**.

## 핵심 결과
`results/REPORT.md` 참고. 최근 3년 KOSPI 대형주 강세장이라 지수가 강했고,
**퀄리티/올라운드 복합전략이 위험조정성과에서 우위**. 상황별로 상승장=가치/배당, 하락장=모멘텀/퀄리티가 유효.
