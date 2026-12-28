#!/bin/bash
# After rate.sh: free signs at the higher rate, and more seeds of the choice
export EYE_CACHE=$PWD/results/eye_scramble/cache_corrected
while pgrep -f "normalization/rate.sh" > /dev/null; do sleep 3; done
results/eye_scramble/limited.sh 8G .venv/bin/python random_networks/normalization.py --workers 8 --seeds 4 --signs neuron free --tasks shapes numerosity --normalizations image --rate 3e-3 --output results/normalization/chosen.csv
