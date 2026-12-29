#!/bin/bash
# On the CPU: graphs with as many useful connections as the connectome
cd /home/eudald/Escriptori/doctorat/connectome; export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 EYE_CACHE=/home/eudald/Escriptori/doctorat/connectome/results/eye_scramble/cache_straight
run() { nice -n 10 .venv/bin/python -W ignore random_networks/retrain_paper.py run --workers 10 --ensembles binned neuron_binned "$@"; }
run --readouts mbon --graphs 10 --bio-seeds 10 --output results/retrain/useful_mbon.csv >> results/retrain/useful_mbon.log 2>&1
run --readouts mean --graphs 10 --bio-seeds 10 --output results/retrain/useful_mean.csv >> results/retrain/useful_mean.log 2>&1
run --readouts mean --signs free --graphs 10 --bio-seeds 10 --output results/retrain/useful_free.csv >> results/retrain/useful_free.log 2>&1
run --tasks colours --graphs 0 --bio-seeds 3 --signs neuron free --output results/retrain/colours.csv >> results/retrain/colours.log 2>&1
