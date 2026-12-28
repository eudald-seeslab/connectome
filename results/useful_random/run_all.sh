#!/bin/bash
# Full comparison, launched on 27 December 2026
cd /home/eudald/Escriptori/doctorat/connectome || exit 1
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
for t in numerosity shapes; do
  echo "=== $t start $(date '+%F %T')"
  nice -n 10 .venv/bin/python random_networks/compare_useful_random.py --images paper_2026-12/$t --strategies binned_rewired conn_pruned unconstrained --workers 12 > results/useful_random/$t.log 2>&1
  echo "=== $t exit $? $(date '+%F %T')"
done
echo ALLDONE
