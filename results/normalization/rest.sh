#!/bin/bash
export EYE_CACHE=$PWD/results/eye_scramble/cache_corrected
run() { results/eye_scramble/limited.sh 9G .venv/bin/python random_networks/normalization.py --workers 8 --tasks shapes numerosity --normalizations image "$@"; }
rm -f results/normalization/try_readouts.csv
run --seeds 1 --epochs 10 --signs neuron --rate 1e-2 --readouts mean kenyon mbon_fixed mbon_gain mbon_edges --output results/normalization/try_readouts.csv || exit 1
for rate in 3e-3 1e-2 3e-2; do run --seeds 3 --signs neuron free --rate $rate --output results/normalization/chosen_$rate.csv || exit 1; done
run --seeds 3 --signs neuron --rate 1e-2 --readouts kenyon mbon_fixed mbon_gain mbon_edges --output results/normalization/readouts.csv
