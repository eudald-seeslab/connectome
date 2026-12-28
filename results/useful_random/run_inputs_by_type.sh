#!/bin/bash
# Random graphs with other photoreceptors of the same types, launched on 27 December 2026
cd /home/eudald/Escriptori/doctorat/connectome || exit 1
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
for t in numerosity shapes; do
  echo "=== $t start $(date '+%F %T')"
  nice -n 10 .venv/bin/python random_networks/compare_useful_random.py --images paper_2026-12/$t --kinds inputs_by_type --graphs 20 --seeds 2 --bio-seeds 0 --name results_inputs_by_type --workers 12 > results/useful_random/${t}_inputs_by_type.log 2>&1
  code=$?
  echo "=== $t exit $code $(date '+%F %T')"
  [ $code -eq 0 ] || { echo FAILED; exit $code; }
done
echo ALLDONE
