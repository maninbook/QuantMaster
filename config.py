"""QuantMaster 공통 설정"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
DATA.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

# 원천 가격 데이터 경로 (환경변수로 지정, 기본은 data/df_price.csv)
FIVE_PRICE = Path(os.getenv("FIVE_PRICE", str(DATA / "df_price.csv")))

# 백테스트 기간 (최근 3년)
BT_START = "2023-03-01"
BT_END   = "2026-03-31"
WARMUP_START = "2022-01-01"   # 모멘텀/변동성 워밍업용

INIT_CAPITAL = 3_000_000      # 시작 금액 300만원
COST_BPS = 30                 # 편도 거래비용 (수수료+세금+슬리피지) 30bp 가정
