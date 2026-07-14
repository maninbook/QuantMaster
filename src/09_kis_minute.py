"""
09. KIS API 분봉 수집기 (최근 ~120일, 종목 리스트 단위)
- inquire-time-dailychartprice(FHKST03010230): 날짜별 1분봉, 호출당 120봉
- 풀세션(09:00~15:30, 391분)은 시각 역방향 페이징으로 수집
- 관심종목 리스트용. 전종목은 호출량 때문에 비현실적.
사용: python src/09_kis_minute.py 005930,000660,005380 120
출력: data/minute/{code}.parquet, data/minute_bars.parquet
"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, time, signal, glob, datetime as dt
import requests
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA
import mojito
from dotenv import load_dotenv

load_dotenv()  # .env 에서 KIS_KEY / KIS_SECRET / KIS_ACC_NO 로드
KEY, SEC, ACC = os.getenv("KIS_KEY"), os.getenv("KIS_SECRET"), os.getenv("KIS_ACC_NO")
BASE = "https://openapi.koreainvestment.com:9443"
URL = BASE + "/uapi/domestic-stock/v1/quotations/inquire-time-dailychartprice"
MINUTE_DIR = DATA / "minute"; MINUTE_DIR.mkdir(exist_ok=True)
THROTTLE = 0.12   # 초당 ~8회 (안전)

def headers(token):
    return {"content-type": "application/json",
            "authorization": token if token.startswith("Bearer") else "Bearer " + token,
            "appkey": KEY, "appsecret": SEC, "tr_id": "FHKST03010230", "custtype": "P"}

def fetch_day(code, date, H):
    """한 거래일의 전체 분봉을 시각 역방향 페이징으로 수집."""
    bars, hour = [], "153000"
    seen = set()
    for _ in range(6):                      # 391분 / 120 ≈ 4page, 여유 6
        p = {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": code,
             "FID_INPUT_HOUR_1": hour, "FID_INPUT_DATE_1": date,
             "FID_PW_DATA_INCU_YN": "Y", "FID_FAKE_TICK_INCU_YN": "N"}
        try:
            j = requests.get(URL, headers=H, params=p, timeout=10).json()
        except Exception:
            time.sleep(0.5); continue
        if j.get("rt_cd") != "0":
            if "초당" in j.get("msg1", ""):      # rate limit → backoff
                time.sleep(0.6); continue
            break
        o2 = j.get("output2", [])
        if not o2:
            break
        new = [b for b in o2 if b.get("stck_cntg_hour") not in seen and b.get("stck_bsop_date") == date]
        for b in new:
            seen.add(b["stck_cntg_hour"])
        bars += new
        earliest = min(b["stck_cntg_hour"] for b in o2)
        if earliest <= "090100" or not new:
            break
        hour = (dt.datetime.strptime(earliest, "%H%M%S") - dt.timedelta(minutes=1)).strftime("%H%M%S")
        time.sleep(THROTTLE)
    return bars

def collect(code, days, H):
    cache = MINUTE_DIR / f"{code}.parquet"
    if cache.exists():
        print(f"  [{code}] 캐시 사용"); return pd.read_parquet(cache)
    today = dt.datetime.now()
    rows = []
    got_days = 0
    d = today
    tries = 0
    while got_days < days and tries < days * 2 + 20:
        tries += 1
        if d.weekday() < 5:                              # 평일만
            date = d.strftime("%Y%m%d")
            bars = fetch_day(code, date, H)
            if bars:
                rows += bars; got_days += 1
            time.sleep(THROTTLE)
        d -= dt.timedelta(days=1)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["datetime"] = pd.to_datetime(df["stck_bsop_date"] + df["stck_cntg_hour"], format="%Y%m%d%H%M%S")
    df = df.rename(columns={"stck_oprc": "open", "stck_hgpr": "high", "stck_lwpr": "low",
                            "stck_prpr": "close", "cntg_vol": "volume"})
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["code"] = code
    df = df[["datetime", "code", "open", "high", "low", "close", "volume"]] \
        .drop_duplicates("datetime").sort_values("datetime").reset_index(drop=True)
    df.to_parquet(cache, index=False)
    return df

def to_period(df1, rule):
    """1분봉 -> rule(예 '5min') OHLCV 리샘플."""
    out = []
    for code, g in df1.groupby("code"):
        r = (g.set_index("datetime")
               .resample(rule, label="left", closed="left")
               .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                    close=("close", "last"), volume=("volume", "sum"))
               .dropna(subset=["open"]))
        r["code"] = code
        out.append(r.reset_index())
    return pd.concat(out, ignore_index=True)[
        ["datetime", "code", "open", "high", "low", "close", "volume"]]

def _resolve_codes(arg):
    p = Path(arg)
    if p.exists():
        return [c for c in p.read_text().strip().replace("\n", ",").split(",") if c]
    return arg.split(",")

def cached_codes():
    return {Path(f).stem for f in glob.glob(str(MINUTE_DIR / "*.parquet"))}

def combine_caches(period="1m"):
    """현재까지 받아둔 종목 캐시를 모두 통합 저장 (언제든 호출 가능, 부분 데이터도 사용 가능)."""
    fs = sorted(glob.glob(str(MINUTE_DIR / "*.parquet")))
    if not fs:
        print("캐시 없음"); return
    out = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    if period != "1m":
        out = to_period(out, {"5m": "5min", "1m": "1min"}[period])
    fn = DATA / (f"minute_bars_{period}.parquet" if period != "1m" else "minute_bars.parquet")
    out.to_parquet(fn, index=False)
    print(f"통합 저장: {fn.name} ({len(out):,}봉, {out.code.nunique()}종목)")

def show_status(codes):
    done = cached_codes() & set(codes)
    remain = [c for c in codes if c not in done]
    print(f"진행상황: {len(done)}/{len(codes)} 완료, 남은 {len(remain)}종목")
    if remain:
        print("남은 종목(앞 10):", ",".join(remain[:10]), "..." if len(remain) > 10 else "")

def main():
    # 보조 모드: --status / --combine
    if len(sys.argv) > 1 and sys.argv[1] in ("--status", "--combine"):
        uni = sys.argv[2] if len(sys.argv) > 2 else str(DATA / "universe_top200_codes.txt")
        codes = _resolve_codes(uni)
        if sys.argv[1] == "--status":
            show_status(codes)
        else:
            combine_caches(sys.argv[3] if len(sys.argv) > 3 else "1m")
        return

    codes = (_resolve_codes(sys.argv[1]) if len(sys.argv) > 1
             else ["005930", "000660", "005380"])
    days = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    period = sys.argv[3] if len(sys.argv) > 3 else "1m"     # 1m | 5m

    # 종료 시그널(SIGTERM)을 KeyboardInterrupt로 변환 → 안전 종료 경로 사용
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))

    done = cached_codes()
    todo = [c for c in codes if c not in done]
    print(f"KIS 분봉 수집: 전체 {len(codes)}종목 중 완료 {len(done & set(codes))}, "
          f"이번에 받을 {len(todo)}종목 × 최근 {days}거래일 (출력 {period})", flush=True)
    interrupted = False
    try:
        for i, code in enumerate(todo, 1):
            t = time.time()
            try:
                df = collect(code, days, H_GLOBAL["H"])    # 종목 끝나면 캐시 저장(재개 단위)
            except KeyboardInterrupt:
                interrupted = True; print("\n[중단 요청] 현재 종목까지 정리 후 종료합니다."); break
            except Exception as e:
                print(f"  [{i}/{len(todo)} {code}] 실패 {str(e)[:60]}", flush=True); continue
            if len(df):
                nd = df["datetime"].dt.normalize().nunique()
                print(f"  [{i}/{len(todo)} {code}] 1m {len(df):,}봉 / {nd}일 ({time.time()-t:.0f}s)", flush=True)
            else:
                print(f"  [{i}/{len(todo)} {code}] 데이터 없음", flush=True)
    except KeyboardInterrupt:
        interrupted = True; print("\n[중단 요청] 종료합니다.")
    finally:
        combine_caches(period)        # 캐시 기준으로 통합 → 부분 진행분도 항상 사용 가능
        remaining = [c for c in codes if c not in cached_codes()]
        if interrupted or remaining:
            print(f"남은 {len(remaining)}종목. 다음에 같은 명령(또는 ./resume_minute.sh)으로 이어서 받으면 됩니다.")
        else:
            print("전 종목 수집 완료 ✅")

if __name__ == "__main__":
    # 브로커/토큰은 실제 수집 모드에서만 발급(보조모드는 네트워크 불필요)
    H_GLOBAL = {}
    if not (len(sys.argv) > 1 and sys.argv[1] in ("--status", "--combine")):
        broker = mojito.KoreaInvestment(api_key=KEY, api_secret=SEC, acc_no=ACC, mock=False)
        H_GLOBAL["H"] = headers(broker.access_token)
    main()
