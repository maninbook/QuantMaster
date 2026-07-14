"""
01. 재무데이터 수집
- 유니버스: FiveForFire df_price.csv 에 존재하는 KOSPI 종목 (보통주)
- 재무: fdr.SnapDataReader('NAVER/FINSTATE-Y/{code}')  연간 재무제표
- 주의: 네이버 재무제표에는 미래 추정치(E)가 섞여 있음 -> 수집 단계에선 그대로 저장하고
        패널 구성 단계(03)에서 '실제 보고연도 + 공시지연' 으로 point-in-time 처리한다.
출력: data/financials_raw.parquet  (long format)
"""
import warnings; warnings.filterwarnings("ignore")
import sys, time
import pandas as pd
import FinanceDataReader as fdr
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA, FIVE_PRICE

def build_universe():
    # 가격데이터에 존재하는 종목 = 거래 이력이 있는 종목
    px = pd.read_csv(FIVE_PRICE, usecols=["Code", "Name"], dtype={"Code": str})
    px["Code"] = px["Code"].str.zfill(6)
    uni = px.drop_duplicates("Code")[["Code", "Name"]].reset_index(drop=True)
    # KOSPI 상장 보통주만 (FDR listing 교차)
    try:
        lst = fdr.StockListing("KOSPI")
        lst["Code"] = lst["Code"].astype(str).str.zfill(6)
        kospi = set(lst["Code"])
        uni = uni[uni["Code"].isin(kospi)].copy()
    except Exception as e:
        print("[warn] KOSPI listing 실패, 전체 종목 사용:", e)
    # 우선주/스팩/리츠 제외
    bad = uni["Name"].str.contains(r"우$|우[A-Z]$|스팩|리츠", regex=True, na=False)
    uni = uni[~bad].reset_index(drop=True)
    return uni

def fetch_one(code):
    df = fdr.SnapDataReader(f"NAVER/FINSTATE-Y/{code}")
    if df is None or df.empty:
        return None
    df = df.reset_index().rename(columns={df.index.name or "index": "fiscal_date"})
    # index 컬럼명이 '날짜' 인 경우 대응
    if "fiscal_date" not in df.columns:
        df = df.rename(columns={df.columns[0]: "fiscal_date"})
    df["Code"] = code
    return df

def main():
    uni = build_universe()
    print(f"[universe] {len(uni)} KOSPI 보통주")
    uni.to_csv(DATA / "universe.csv", index=False)

    out, fail = [], []
    t0 = time.time()
    for i, code in enumerate(uni["Code"]):
        try:
            df = fetch_one(code)
            if df is not None:
                out.append(df)
            else:
                fail.append(code)
        except Exception:
            fail.append(code)
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(uni)}  ok={len(out)} fail={len(fail)}  {time.time()-t0:.0f}s")
        time.sleep(0.05)

    if not out:
        print("[error] 재무데이터 수집 실패")
        return
    fs = pd.concat(out, ignore_index=True)
    fs["fiscal_date"] = pd.to_datetime(fs["fiscal_date"], errors="coerce")
    fs = fs.merge(uni, on="Code", how="left")
    fs.to_parquet(DATA / "financials_raw.parquet", index=False)
    print(f"[done] financials_raw.parquet  rows={len(fs)}  codes={fs['Code'].nunique()}  fail={len(fail)}  {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
