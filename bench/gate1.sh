#!/bin/sh
# bench/gate1.sh - the Phase 1 sweep (design doc §22, §26).
#
# Runs llama-bench across the quants and u-batch sizes that matter and writes one
# CSV row per test point, with that run's memory floor, hottest thermal zone, and
# the bytes the benchmark process itself read from and wrote to storage (from
# /proc/<pid>/io - attributable to the run, unlike whole-disk counters, which on
# a live phone are mostly other processes' logs and fsyncs).
#
# Run it on the phone:
#   adb push bench/gate1.sh /data/local/tmp/
#   adb push llama-arm64 /data/local/tmp/llama
#   adb shell chmod -R 755 /data/local/tmp/llama/bin /data/local/tmp/gate1.sh
#   adb shell 'export LD_LIBRARY_PATH=/data/local/tmp/llama/lib
#              sh /data/local/tmp/gate1.sh \
#                -m /data/models/qwen4-35b-a3b-UD-IQ2_XXS.gguf \
#                -m /data/models/qwen4-35b-a3b-UD-Q2_K_XL.gguf \
#                -t 6 -ub "128 512" -o /data/local/tmp/gate1.csv'
#
# Flags:
#   -m MODEL     repeatable; every model is swept with the same grid
#   -t THREADS   default 6 (4 mid + 2 prime is the plan; measure it, do not assume)
#   -ub "A B"    u-batch values, default "128 512"
#   -o FILE      CSV output, default gate1.csv in the current directory
#   -r N         repetitions per point, default 3 (llama-bench averages them)
#   -p N         prompt tokens for the pp test, default 512
#   -n N         generated tokens for the tg test, default 128
#   --dry-run    print the commands and exit, writing nothing
#
# Environment:
#   LLAMA_BENCH  path to llama-bench (default: found on PATH)
#   GATE1_EXTRA  extra arguments appended to every run, e.g.
#                GATE1_EXTRA="--spec-type draft-mtp --spec-draft-n-max 2"
#                These are split on whitespace, so no argument may contain a
#                space. Check the flag names against `llama-bench --help` on the
#                phone first: this build keeps the bench logic in
#                libllama-bench-impl.so, so they cannot be verified on a host.
#
# Exit: 0 sweep completed, 1 setup error, 2 a run failed, 3 llama-bench produced
#       a CSV this script cannot read (no test/avg_ts column).
#
# This script measures; it does not decide. The tok/s thresholds that turn the
# table into a go/no-go live in §22 so there is one place to change them. Do not
# read a speed as a diagnosis either: tok/s alone cannot tell you whether bytes
# came from flash, page cache or a resident expert.

set -u

WORK=$(mktemp -d 2>/dev/null || echo "/tmp/gate1.$$")
mkdir -p "$WORK" 2>/dev/null
trap 'rm -rf "$WORK"' EXIT INT TERM

# Models go to a file, one path per line. In a shell variable they would be
# re-split on whitespace, so a model path containing a space becomes two models.
MODELS="$WORK/models"
: > "$MODELS"

THREADS=6
UB_LIST="128 512"
OUT="gate1.csv"
REPS=3
NPROMPT=512
NGEN=128
DRY=0

while [ $# -gt 0 ]; do
  case "$1" in
    -m) printf '%s\n' "$2" >> "$MODELS"; shift 2 ;;
    -t) THREADS="$2"; shift 2 ;;
    -ub) UB_LIST="$2"; shift 2 ;;
    -o) OUT="$2"; shift 2 ;;
    -r) REPS="$2"; shift 2 ;;
    -p) NPROMPT="$2"; shift 2 ;;
    -n) NGEN="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) awk 'NR > 1 { if ($0 == "") exit; sub(/^# ?/, ""); print }' "$0"; exit 0 ;;
    *) echo "gate1: unknown argument $1" >&2; exit 1 ;;
  esac
done

if [ ! -s "$MODELS" ]; then
  echo "gate1: give at least one -m MODEL" >&2
  exit 1
fi

BENCH="${LLAMA_BENCH:-}"
[ -n "$BENCH" ] || BENCH=$(command -v llama-bench 2>/dev/null || true)

if [ "$DRY" = 0 ]; then
  if [ -z "$BENCH" ]; then
    echo "gate1: no llama-bench found; set LLAMA_BENCH=/path/to/llama-bench" >&2
    exit 1
  fi
  [ -e "$BENCH" ] || { echo "gate1: $BENCH does not exist" >&2; exit 1; }
  [ -x "$BENCH" ] || { echo "gate1: $BENCH is not executable; chmod +x it" >&2; exit 1; }
  while IFS= read -r m; do
    [ -f "$m" ] || { echo "gate1: model not found: $m" >&2; exit 1; }
  done < "$MODELS"
fi
BENCH="${BENCH:-llama-bench}"
EXTRA="${GATE1_EXTRA:-}"

if [ "$DRY" = 1 ]; then
  while IFS= read -r m; do
    for ub in $UB_LIST; do
      echo "== $BENCH -m $m -t $THREADS -p $NPROMPT -n $NGEN -ub $ub -r $REPS -o csv $EXTRA"
    done
  done < "$MODELS"
  echo
  echo "== dry run: nothing executed, no CSV written"
  exit 0
fi

# One line per second while the benchmark lives: MemAvailable, hottest thermal
# zone, then the process's own read/write byte counters. It exits by itself when
# the process does, so nothing has to be reaped.
sample_loop() {
  pid=$1
  sf=$2
  while kill -0 "$pid" 2>/dev/null; do
    mem=$(awk '/^MemAvailable:/ {print $2; exit}' /proc/meminfo 2>/dev/null)
    temp=$(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null |
           awk '{ if ($1 > m) m = $1 } END { if (m > 1000) m = int(m / 1000); print m + 0 }')
    io=$(awk '$1 == "read_bytes:" {r = $2} $1 == "write_bytes:" {w = $2}
              END { print r + 0, w + 0 }' "/proc/$pid/io" 2>/dev/null)
    [ -n "$io" ] || io="0 0"
    printf '%s %s %s\n' "${mem:-0}" "${temp:-0}" "$io" >> "$sf"
    sleep 1
  done
}

printf 'model,ubatch,threads,test,avg_ts,mem_min_kb,temp_max_c,read_mb,write_kb\n' > "$OUT"
ROWS=0
FAILED=0

while IFS= read -r m; do
  for ub in $UB_LIST; do
    echo "== $BENCH -m $m -t $THREADS -p $NPROMPT -n $NGEN -ub $ub -r $REPS"
    set -- "$BENCH" -m "$m" -t "$THREADS" -p "$NPROMPT" -n "$NGEN" -ub "$ub" -r "$REPS" -o csv
    # GATE1_EXTRA is split on purpose: it is a list of separate arguments.
    [ -n "$EXTRA" ] && set -- "$@" $EXTRA

    : > "$WORK/samples"
    "$@" > "$WORK/out" 2> "$WORK/err" &
    bpid=$!
    sample_loop "$bpid" "$WORK/samples" &
    spid=$!
    wait "$bpid"; status=$?
    kill "$spid" 2>/dev/null
    wait "$spid" 2>/dev/null

    if [ "$status" -ne 0 ]; then
      echo "!! run failed (exit $status); last lines of stderr:" >&2
      tail -5 "$WORK/err" >&2
      FAILED=2
      continue
    fi

    # Fold the sampler's file in and emit rows in one pass, so the run's memory,
    # thermal and io figures are attached to its own rows rather than a global
    # window. Columns are found by header name: llama-bench adds them between
    # versions.
    rows=$(awk -F',' -v model="$(basename "$m")" -v ub="$ub" -v th="$THREADS" \
                -v sf="$WORK/samples" '
      BEGIN {
        n = 0
        while ((getline l < sf) > 0) {
          split(l, f, " ")
          if (n == 0 || f[1] + 0 < mem) mem = f[1] + 0
          if (f[2] + 0 > tmx) tmx = f[2] + 0
          if (f[3] + 0 > rdb) rdb = f[3] + 0
          if (f[4] + 0 > wrb) wrb = f[4] + 0
          n++
        }
        close(sf)
      }
      NR == 1 {
        for (i = 1; i <= NF; i++) { k = $i; gsub(/"/, "", k); h[k] = i }
        if (!h["test"] || !h["avg_ts"]) {
          print "gate1: llama-bench CSV header has no test/avg_ts column" > "/dev/stderr"
          bad = 1
          exit 3
        }
        next
      }
      h["test"] && $h["test"] ~ /^(pp|tg)/ {
        t = $h["test"]; gsub(/"/, "", t)
        a = $h["avg_ts"]; gsub(/"/, "", a)
        printf "%s,%s,%s,%s,%s,%d,%d,%d,%d\n", model, ub, th, t, a,
               mem, tmx, rdb / 1048576, wrb / 1024
        rows++
      }
      END {
        if (!bad) {
          printf "   mem floor %d MB, max %d C, %d MB read, %d kB written\n",
                 mem / 1024, tmx, rdb / 1048576, wrb / 1024 > "/dev/stderr"
        }
        exit (bad ? 3 : 0)
      }' "$WORK/out")
    ast=$?

    if [ "$ast" -eq 3 ]; then
      echo "!! cannot read llama-bench's CSV; stopping" >&2
      FAILED=3
      continue
    fi
    if [ -z "$rows" ]; then
      echo "!! run succeeded but yielded no pp/tg rows; check -o csv by hand:" >&2
      head -2 "$WORK/out" | cut -c1-200 >&2
      FAILED=2
      continue
    fi
    printf '%s\n' "$rows" >> "$OUT"
    n_rows=$(printf '%s\n' "$rows" | grep -c .)
    ROWS=$(( ROWS + n_rows ))
    echo "   $n_rows row(s)"
  done
done < "$MODELS"

echo
echo "== results: $OUT ($ROWS rows)"

# Summary only. §22 holds the thresholds.
awk -F',' '
  NR > 1 && $4 ~ /^tg/ {
    n++; s += $5
    if (best == "" || $5 + 0 > best) { best = $5 + 0; row = $0 }
  }
  END {
    if (n == 0) { print "== no tg* rows in the CSV - nothing to summarise"; exit }
    printf "== tg across %d point(s): best %.2f tok/s, mean %.2f tok/s\n", n, best, s / n
    split(row, f, ",")
    printf "== best: %s ubatch=%s threads=%s %s, mem floor %.0f MB, max %.0f C, %d MB read, %d kB written\n",
           f[1], f[2], f[3], f[4], f[6] / 1024, f[7], f[8], f[9]
    print "== compare against the §22 thresholds; this run measured, it did not diagnose."
  }' "$OUT"

if [ "$FAILED" != 0 ]; then
  echo "!! at least one run failed; the CSV holds the runs that completed" >&2
  exit "$FAILED"
fi
exit 0
