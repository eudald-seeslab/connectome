"""One sign per neuron: make ``connections_refined*.csv`` from ``connections*.csv``.

    python data_processing/neuron_signs.py <connections file> <new file>

The first file is ``connections.csv`` or one of the random connectomes made from it.
Every connection keeps all its synapses and gets the sign of the main
transmitter of its presynaptic neuron (``top_nt`` in ``neuron_annotations.tsv``): negative
for GABA and glutamate, positive for the rest. Photoreceptors are inhibitory: they release
histamine, which opens chloride channels (Hardie 1989) and which FlyWire does not predict.
Same rule as ``neuron_signs`` in ``random_networks/fixed_weights.py``.
"""
import os
import sys

import numpy as np
import pandas as pd

from paths import PROJECT_ROOT

INHIBITORY = ["gaba", "glutamate"]
PHOTORECEPTORS = ["R1-6", "R7", "R8"]

if __name__ == "__main__":
    folder = os.path.join(PROJECT_ROOT, "new_data")
    pairs = pd.read_csv(sys.argv[1]).groupby(
        ["pre_root_id", "post_root_id"], as_index=False)["syn_count"].sum()
    annotations = pd.read_csv(os.path.join(folder, "neuron_annotations.tsv"), sep="\t", usecols=["root_id", "top_nt"])
    transmitter = annotations.drop_duplicates("root_id").set_index("root_id")["top_nt"]
    neurons = pd.read_csv(os.path.join(folder, "classification.csv"), usecols=["root_id", "cell_type"])
    photoreceptors = neurons.loc[neurons["cell_type"].isin(PHOTORECEPTORS), "root_id"]

    assert pairs["pre_root_id"].isin(transmitter.index).all(), "some neurons are not annotated"
    inhibitory = pairs["pre_root_id"].map(transmitter).isin(INHIBITORY) | pairs["pre_root_id"].isin(photoreceptors)
    pairs["syn_count"] = np.where(inhibitory, -pairs["syn_count"], pairs["syn_count"])
    pairs.to_csv(sys.argv[2], index=False)
    print(f"{len(pairs)} connections, {inhibitory.mean():.1%} inhibitory")
