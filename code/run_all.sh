#!/usr/bin/env bash
# Run every companion program and report pass/fail.
# Usage: code/run_all.sh [chapter-dir ...]   e.g. code/run_all.sh ch09 ch19
set -u
cd "$(dirname "$0")"
BUILD=$(mktemp -d)
trap 'rm -rf "$BUILD"' EXIT

dirs=("$@")
[ ${#dirs[@]} -eq 0 ] && dirs=(ch?? appB)

pass=0; fail=0; failed=()
for d in "${dirs[@]}"; do
  for f in "$d"/*.py "$d"/*.c; do
    [ -e "$f" ] || continue
    start=$(date +%s.%N)
    if [[ $f == *.c ]]; then
      exe="$BUILD/$(basename "${f%.c}")"
      gcc -std=c11 -Wall -Wextra -Werror -O2 "$f" -o "$exe" -lm >"$BUILD/log" 2>&1 \
        && "$exe" >>"$BUILD/log" 2>&1
    else
      PYTHONDONTWRITEBYTECODE=1 python3 "$f" >"$BUILD/log" 2>&1
    fi
    rc=$?
    t=$(printf '%.1f' "$(echo "$(date +%s.%N) - $start" | bc)")
    if [ $rc -eq 0 ]; then
      pass=$((pass + 1)); printf 'PASS %6ss  %s\n' "$t" "$f"
    else
      fail=$((fail + 1)); failed+=("$f"); printf 'FAIL %6ss  %s\n' "$t" "$f"
      tail -5 "$BUILD/log" | sed 's/^/      /'
    fi
  done
done
echo "----"
echo "passed: $pass  failed: $fail"
[ $fail -eq 0 ] || { printf '  %s\n' "${failed[@]}"; exit 1; }
