#!/bin/bash
# After runs.csv: can a higher learning rate make up for the fixed signs?
export EYE_CACHE=$PWD/results/eye_scramble/cache_corrected
while pgrep -f "normalization.py --workers 8" > /dev/null; do sleep 3; done
for rate in 3e-3 3e-2; do
  results/eye_scramble/limited.sh 8G .venv/bin/python random_networks/normalization.py --workers 8 --seeds 1 --signs neuron --tasks shapes numerosity --normalizations batch image --rate $rate --output results/normalization/rate_$rate.csv
done
