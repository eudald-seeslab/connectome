#!/bin/bash
# After free.sh: the readouts, with fixed signs, the image normalisation and the rate chosen
export EYE_CACHE=$PWD/results/eye_scramble/cache_corrected
results/eye_scramble/limited.sh 6G .venv/bin/python random_networks/normalization.py --workers 4 --seeds 1 --epochs 10 --signs neuron --tasks shapes --normalizations image --rate 3e-3 --readouts kenyon mbon_fixed mbon_gain mbon_edges --output results/normalization/try_readouts.csv || exit 1
while pgrep -f "normalization/free.sh" > /dev/null; do sleep 3; done
results/eye_scramble/limited.sh 9G .venv/bin/python random_networks/normalization.py --workers 8 --seeds 3 --signs neuron --tasks shapes numerosity --normalizations image --rate 3e-3 --readouts kenyon mbon_fixed mbon_gain mbon_edges --output results/normalization/readouts.csv
