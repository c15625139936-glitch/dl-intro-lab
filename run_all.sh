#!/usr/bin/env bash
# 一键跑完 10 个 lab。任何一个 gate 红掉就整体退出码非 0。
# 用法：bash run_all.sh            全部跑
#       bash run_all.sh 3 8        只跑 E03 和 E08
set -u
cd "$(dirname "$0")"

SCRIPTS=(
  scripts/e01_when_ml.py
  scripts/e02_architectures.py
  scripts/e03_sentiment.py
  scripts/e04_recsys.py
  scripts/e05_data_prep.py
  scripts/e06_drone_tracking.py
  scripts/e07_stock.py
  scripts/e08_style_transfer.py
  scripts/e09_music.py
  scripts/e10_poetry.py
)

pick=("$@")
fail=0
touch out/.keep 2>/dev/null || { mkdir -p out; touch out/.keep; }

printf '%-32s %-8s %s\n' "LAB" "GATES" "TIME"
printf '%.0s-' {1..60}; echo
for f in "${SCRIPTS[@]}"; do
  n=$(basename "$f" | sed -E 's/^e([0-9]+)_.*/\1/' | sed 's/^0//')
  if [ ${#pick[@]} -gt 0 ]; then
    hit=0
    for p in "${pick[@]}"; do [ "$p" = "$n" ] && hit=1; done
    [ $hit -eq 0 ] && continue
  fi
  t0=$(date +%s)
  out=$(python3 "$f" 2>&1)
  rc=$?
  t1=$(date +%s)
  line=$(echo "$out" | grep -E "PASS$|PASS " | grep -oE "[0-9]+/[0-9]+ PASS" | tail -1)
  [ -z "$line" ] && line="$(echo "$out" | tail -1)"
  printf '%-32s %-8s %ss\n' "$(basename "$f")" "${line:-ERR}" "$((t1-t0))"
  if [ $rc -ne 0 ]; then
    fail=1
    echo "$out" | sed -n '/红的分支/,$p' | sed 's/^/    /'
  fi
done

echo
if [ $fail -eq 0 ]; then
  echo "ALL PASS"
else
  echo "SOME GATES FAILED"
fi
exit $fail
