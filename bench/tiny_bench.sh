#!/bin/sh
# Run the tiny synthetic Qwen4 prefill (fresh 1,008-token prompt) and decode
# with the same flags as the real prefill bench, and print per-type GMAC/s.
#
# Local mode (Fedora or any machine with the binary and model):
#   bench/tiny_bench.sh [--model PATH] [--bin PATH] [--threads 4]
#                       [--tokens 1008] [--decode 8]
#
# Phone mode (adb; kills any qwen4_stack server and waits until thermal zones
# 0 and 1 are below 39 C before the run):
#   bench/tiny_bench.sh --phone [--adb ADB] [--serial 192.168.1.147:5555]
#                       [--no-push] [--threads 4] [--tokens 1008] [--decode 8]
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
MODE=local
MODEL=""
BIN=""
THREADS=4
TOKENS=1008
DECODE=8
REPEAT=1
ADB=${ADB:-adb}
SERIAL=${SERIAL:-192.168.1.147:5555}
PUSH=1

while [ $# -gt 0 ]; do
    case "$1" in
        --phone) MODE=phone; shift ;;
        --model) MODEL=$2; shift 2 ;;
        --bin) BIN=$2; shift 2 ;;
        --threads) THREADS=$2; shift 2 ;;
        --tokens) TOKENS=$2; shift 2 ;;
        --decode) DECODE=$2; shift 2 ;;
        --repeat) REPEAT=$2; shift 2 ;;
        --adb) ADB=$2; shift 2 ;;
        --serial) SERIAL=$2; shift 2 ;;
        --no-push) PUSH=0; shift ;;
        -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
        *) echo "tiny_bench.sh: bad argument $1" >&2; exit 2 ;;
    esac
done

if [ "$MODE" = phone ]; then
    PHONE_DIR=/data/local/tmp/tiny_qwen4
    if [ -z "$MODEL" ]; then MODEL="$HERE/out/tiny_qwen4.gguf"; fi
    if [ -z "$BIN" ]; then
        for cand in "$HERE/bin/tiny_qwen4_android" "$ROOT/bin/tiny_qwen4_android" "$ROOT/blood/bin/tiny_qwen4_android"; do
            if [ -f "$cand" ]; then BIN="$cand"; break; fi
        done
    fi
    if [ ! -f "$MODEL" ]; then echo "tiny_bench.sh: model not found: $MODEL" >&2; exit 1; fi
    if [ ! -f "$BIN" ]; then echo "tiny_bench.sh: binary not found: $BIN" >&2; exit 1; fi
    ADBQ="$ADB -s $SERIAL"
    $ADBQ shell "mkdir -p $PHONE_DIR" >/dev/null
    if [ "$PUSH" = 1 ]; then
        $ADBQ push "$MODEL" "$PHONE_DIR/tiny_qwen4.gguf" >/dev/null
        $ADBQ push "$BIN" "$PHONE_DIR/tiny_qwen4_android" >/dev/null
        $ADBQ shell "chmod 755 $PHONE_DIR/tiny_qwen4_android"
    fi
    echo "tiny_qwen4 phone: serial=$SERIAL threads=$THREADS tokens=$TOKENS decode=$DECODE"
    # Kill any running model server; the rule is kill between runs.
    $ADBQ shell 'for p in $(pidof qwen4_stack_128k qwen4_stack_android qwen4_stack qwen4_stack_bin 2>/dev/null); do kill $p 2>/dev/null; done; true' >/dev/null
    # Wait for zones 1 and 2 below 39 C.
    i=0
    COOL=0
    while [ $i -lt 80 ]; do
        T=$($ADBQ shell 'cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null; echo; cat /sys/class/thermal/thermal_zone1/temp 2>/dev/null' 2>/dev/null | tr '\n' ' ')
        Z1=$(echo $T | awk '{print $1}')
        Z2=$(echo $T | awk '{print $2}')
        if [ -n "${Z1:-}" ] && [ -n "${Z2:-}" ] && [ "$Z1" -lt 39000 ] && [ "$Z2" -lt 39000 ]; then
            echo "thermal before: zones=$Z1,$Z2 (uC)"
            COOL=1
            break
        fi
        echo "waiting for cool: zones=${Z1:-?},${Z2:-?} (uC)"
        sleep 15
        i=$((i + 1))
    done
    if [ "$COOL" != 1 ]; then echo "tiny_bench.sh: thermal zones did not cool below 39000 uC" >&2; exit 1; fi
    CMD="cd $PHONE_DIR && env Q4_THREADS=$THREADS Q4_EXPERT_CACHE=0 Q4_ACCEL=off Q4_PREFILL_BATCH=1024 Q4_PROFILE=1 taskset ff ./tiny_qwen4_android ./tiny_qwen4.gguf --tokens $TOKENS --decode $DECODE --repeat $REPEAT"
    $ADBQ shell "$CMD" 2>&1
    RC=$?
    $ADBQ shell 'for p in $(pidof qwen4_stack_128k qwen4_stack_android qwen4_stack qwen4_stack_bin 2>/dev/null); do kill $p 2>/dev/null; done; true' >/dev/null
    exit $RC
fi

if [ -z "$MODEL" ]; then MODEL="$HERE/out/tiny_qwen4.gguf"; fi
if [ -z "$BIN" ]; then
    for cand in "$HERE/bin/tiny_qwen4" "$ROOT/bin/tiny_qwen4" "$ROOT/blood/bin/tiny_qwen4" "$HERE/out/tiny_qwen4"; do
        if [ -x "$cand" ]; then BIN="$cand"; break; fi
    done
fi
if [ ! -f "$MODEL" ]; then echo "tiny_bench.sh: model not found: $MODEL (run bench/mk_tiny_qwen4.py)" >&2; exit 1; fi
if [ -z "$BIN" ] || [ ! -x "$BIN" ]; then echo "tiny_bench.sh: binary not found (use --bin PATH)" >&2; exit 1; fi
echo "tiny_qwen4: bin=$BIN model=$MODEL threads=$THREADS tokens=$TOKENS decode=$DECODE"
Q4_THREADS=$THREADS Q4_EXPERT_CACHE=0 Q4_ACCEL=off Q4_PREFILL_BATCH=1024 Q4_PROFILE=1 \
    "$BIN" "$MODEL" --tokens "$TOKENS" --decode "$DECODE" --repeat "$REPEAT" 2>&1
