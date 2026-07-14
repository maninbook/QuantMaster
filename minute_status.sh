#!/bin/bash
# 수집 진행상황 확인
cd "$(dirname "$0")"
source .venv/bin/activate
python -W ignore src/09_kis_minute.py --status data/universe_top200_codes.txt
echo "--- 통합파일 새로고침(현재까지) ---"
python -W ignore src/09_kis_minute.py --combine data/universe_top200_codes.txt 1m
