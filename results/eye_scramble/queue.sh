#!/bin/bash
cd /home/eudald/Escriptori/doctorat/connectome
while pgrep -f "output results/eye_scramble/fixed.csv" > /dev/null; do sleep 5; done
L="results/eye_scramble/limited.sh 8G .venv/bin/python random_networks/eye_scramble.py"
$L --eye eye_repaired --seeds 0 5 --kinds scramble per_image --passes 4 5 --output results/eye_scramble/repaired.csv > results/eye_scramble/repaired.log 2>&1
$L --retina --seeds 0 2 --kinds scramble per_image --output results/eye_scramble/retina.csv > results/eye_scramble/retina.log 2>&1
