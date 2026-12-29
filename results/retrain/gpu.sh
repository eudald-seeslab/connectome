#!/bin/bash
# First the ensembles of the paper with the MBONs, then what is left of fly-world, then the ensembles with the mean
cd /home/eudald/Escriptori/doctorat/connectome; W=$PWD/../fly-world
stage() {  # done only once
  [ -e results/retrain/done_$1 ] && return 0
  name=$1; shift; echo "$name $(date '+%F %T')"; flock $W/runs/agents.lock "$@" > results/retrain/$name.log 2>&1; r=$?; echo "$name exit $r $(date '+%F %T')"; [ $r = 0 ] && touch results/retrain/done_$name; return $r; }
ensembles() { stage "ensembles_$1" env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 EYE_CACHE=$PWD/results/eye_scramble/cache_straight .venv/bin/python -W ignore random_networks/retrain_paper.py run --device cuda --workers 3 --bio-seeds 0 --graphs 0 --ensembles unconstrained conn_pruned binned_rewired --readouts $1 --output results/retrain/ensembles_$1.csv; }
{
ensembles mbon
stage threshold_ancestor env -C $W $W/.venv/bin/python scripts/fit_ancestor.py --device cuda --brain-model threshold --out calibration/ancestor_threshold.pt
B=$PWD/../fly-world-brain; P=$B/src:$PWD/../train-your-fly-brain/src
stage brain_scales env -C $B PYTHONPATH=$P $W/.venv/bin/python scripts/calibrate_scales.py --device cuda --iterations 6 --ticks 500 --out calibration/scales.pt &&
  stage brain_fit env -C $B PYTHONPATH=$P $W/.venv/bin/python scripts/fit_ancestor.py --device cuda --out calibration/ancestor.pt
ensembles mean
} >> results/retrain/gpu.log 2>&1
