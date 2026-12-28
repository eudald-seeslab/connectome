"""Make the photoreceptors inhibitory in ``connections_refined.csv``.

    python data_processing/photoreceptor_signs.py <old connections_refined.csv> <new file>

Photoreceptors release histamine, which opens chloride channels (Hardie 1989). FlyWire's
predictor does not include it and labels them as cholinergic, glutamatergic or gabaergic,
so 56% of their connections were excitatory. All the other signs stay the same.
"""
import os
import sys

import numpy as np
import pandas as pd

from paths import PROJECT_ROOT

if __name__ == "__main__":
    folder = os.path.join(PROJECT_ROOT, "new_data")
    signed = pd.read_csv(sys.argv[1])
    total = pd.read_csv(os.path.join(folder, "connections.csv")).groupby(["pre_root_id", "post_root_id"], as_index=False)["syn_count"].sum()
    neurons = pd.read_csv(os.path.join(folder, "classification.csv"))
    photoreceptors = neurons.loc[neurons["cell_type"].isin(["R1-6", "R7", "R8"]), "root_id"]
    both = signed.merge(total, on=["pre_root_id", "post_root_id"], how="left", suffixes=("", "_total"), validate="1:1")
    assert both["syn_count_total"].notna().all() and len(both) == len(signed)
    rows = both["pre_root_id"].isin(photoreceptors).to_numpy()
    print(f"{rows.sum()} connections of photoreceptors, {(both.loc[rows, 'syn_count'] >= 0).mean():.0%} were not inhibitory")
    signed["syn_count"] = np.where(rows, -both["syn_count_total"], both["syn_count"]).astype(int)
    signed.to_csv(sys.argv[2], index=False)
