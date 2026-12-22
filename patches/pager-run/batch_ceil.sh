#!/bin/sh
cd /tmp
echo "=== ceil5_t4"
python3 /tmp/quiet_run.py ceil5_t4 1500 lru 4 5 16 "LLAMA_EXPERT_PAGER_DEBUG=1 LLAMA_EXPERT_PAGER_NOREAD=1" 47
echo "RC=$?"
echo CEIL_DONE
