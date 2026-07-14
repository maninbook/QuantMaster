"""
02. 매크로/파생변수 수집 (FDR + FRED)
출력: data/macro_daily.parquet  (일별, 컬럼=지표)
"""
import warnings; warnings.filterwarnings("ignore")
import sys
import pandas as pd
import FinanceDataReader as fdr
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA, WARMUP_START, BT_END

# (심볼, 컬럼명, 사용할 필드)
SERIES = [
    ("KS11", "KOSPI", "Close"),
    ("KQ11", "KOSDAQ", "Close"),
    ("KS200", "KOSPI200", "Close"),
    ("USD/KRW", "USDKRW", "Close"),
    ("DX-Y.NYB", "DXY", "Close"),
    ("VIX", "VIX", "Close"),
    ("CL=F", "WTI", "Close"),
    ("GC=F", "GOLD", "Close"),
    ("FRED:DGS10", "US10Y", None),
    ("FRED:DGS2", "US2Y", None),
    ("FRED:DGS3MO", "US3M", None),
    ("FRED:T10Y2Y", "US_10y2y", None),
    ("FRED:IRLTLT01KRM156N", "KR10Y", None),  # 한국 장기국채(월별)
    ("FRED:INTDSRKRM193N", "KR_policy", None), # 한국 정책/재할인율(월별)
]

def main():
    start = "2021-06-01"  # 워밍업 여유
    end = BT_END
    cols = {}
    for sym, name, field in SERIES:
        try:
            df = fdr.DataReader(sym, start, end)
            if df is None or df.empty:
                print(f"[skip] {name} ({sym}) empty"); continue
            s = df[field] if (field and field in df.columns) else df.iloc[:, 0]
            cols[name] = s
            print(f"[ok] {name:10} rows={len(s)} last={float(s.dropna().iloc[-1]):.2f}")
        except Exception as e:
            print(f"[err] {name:10} {str(e)[:60]}")
    macro = pd.DataFrame(cols).sort_index()
    macro.index.name = "Date"
    # 월별 시리즈(금리)는 forward-fill 로 일별화
    macro = macro.ffill()
    macro.to_parquet(DATA / "macro_daily.parquet")
    print(f"[done] macro_daily.parquet shape={macro.shape} range={macro.index.min().date()}~{macro.index.max().date()}")

if __name__ == "__main__":
    main()
