#!/bin/sh
cd /tmp
run() {
  NAME=$1; CACHE=$2; POLICY=$3; THREADS=$4; NREP=$5; TOKENS=$6; EXTRA=$7
  echo "=== $NAME n=$NREP tokens=$TOKENS"
  python3 /tmp/quiet_run.py "$NAME" "$CACHE" "$POLICY" "$THREADS" "$NREP" "$TOKENS" "$EXTRA" 47
  echo "RC=$?"
}
run long64_lru 2500 lru 4 5 64 "LLAMA_EXPERT_PAGER_DEBUG=1"
run long128_lru 2500 lru 4 5 128 "LLAMA_EXPERT_PAGER_DEBUG=1"
echo BATCH4_DONE
