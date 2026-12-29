#!/bin/bash
# Everything that is left for the night: the CPU part and the GPU part at the same time. It can be stopped
# (systemctl --user stop night-cpu night-gpu) and started again: what is finished is kept.
cd /home/eudald/Escriptori/doctorat/connectome || exit 1
systemctl --user reset-failed night-cpu night-gpu 2> /dev/null
systemd-run --user --unit=night-cpu -p MemoryMax=8G -p MemorySwapMax=0 $PWD/results/retrain/useful.sh
systemd-run --user --unit=night-gpu -p MemoryMax=10G -p MemorySwapMax=0 systemd-inhibit --what=sleep:idle --why="Retraining the model of the article" $PWD/results/retrain/gpu.sh
