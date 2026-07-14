#!/bin/bash
# 분봉 수집 재개 (완료된 종목은 자동 건너뜀). 중단돼도 다시 실행하면 이어받음.
cd "$(dirname "$0")"
source .venv/bin/activate
python -W ignore src/09_kis_minute.py data/universe_top200_codes.txt 120 1m
