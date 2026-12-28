#!/bin/bash
# Run a command with at most $1 of memory: it is killed alone if it needs more
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
m=$1; shift
exec systemd-run --user --scope -q -p MemoryMax=$m -p MemorySwapMax=0 nice -n 10 "$@"
