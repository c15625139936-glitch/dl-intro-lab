#!/usr/bin/env bash
# 一键跑完 10 个 lab。任何一个 gate 红掉就整体退出码非 0。
# 用法：bash run_all.sh            全部跑
#       bash run_all.sh 3 8        只跑 E03 和 E08
#
# 兼容性说明：macOS 自带的 bash 是 3.2，在 `set -u` 下展开空数组会报
# "unbound variable"。所以这里不写 set -u，改成用 $# 判断有没有传参数。
cd "$(dirname "$0")" || exit 1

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

n_pick=$#
fail=0
[ -d out ] || mkdir -p out
[ -f out/.keep ] || touch out/.keep

printf '%-32s %-8s %s\n' "LAB" "GATES" "TIME"
printf '%.0s-' {1..60}; echo
for f in "${SCRIPTS[@]}"; do
  n=$(basename "$f" | sed -E 's/^e([0-9]+)_.*/\1/' | sed 's/^0//')
  if [ "$n_pick" -gt 0 ]; then
    hit=0
    for p in "$@"; do
      if [ "$p" = "$n" ]; then hit=1; fi
    done
    if [ "$hit" -eq 0 ]; then continue; fi
  fi
  t0=$(date +%s)
  out=$(python3 "$f" 2>&1)
  rc=$?
  t1=$(date +%s)
  line=$(echo "$out" | grep -E "PASS" | grep -oE "[0-9]+/[0-9]+ PASS" | tail -1)
  if [ -z "$line" ]; then line=$(echo "$out" | tail -1); fi
  printf '%-32s %-8s %ss\n' "$(basename "$f")" "$line" "$((t1-t0))"
  if [ "$rc" -ne 0 ]; then
    fail=1
    echo "$out" | sed -n '/红的分支/,$p' | sed 's/^/    /'
  fi
done

echo
if [ "$fail" -eq 0 ]; then
  echo "ALL PASS"
else
  echo "SOME GATES FAILED"
fi
exit "$fail"
