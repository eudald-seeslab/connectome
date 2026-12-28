"""Are the inputs of T4 and T5 displaced in space, as in the real fly?

Gives each columnar neuron a position in the visual field of the model eye, from the
photoreceptors upwards, and measures how far the inputs of each T4/T5 are from each other.
"""
import os

import numpy as np
import pandas as pd

from paths import PROJECT_ROOT
from random_networks.fixed_weights import load_graph

# Each type takes its position from the main column inputs of the types before it
CHAIN = [
    ("L1", ["R1-6"]), ("L2", ["R1-6"]), ("L3", ["R1-6"]), ("L5", ["L1"]), ("Mi1", ["L1"]),
    ("Tm3", ["L1", "Mi1"]), ("C3", ["L1"]), ("Mi4", ["L5"]), ("Mi9", ["L3"]), ("Tm1", ["L2"]),
    ("Tm2", ["L2"]), ("Tm4", ["L2"]), ("Tm9", ["L3"]),
]


def photoreceptor_positions(graph):
    table = pd.read_csv(os.path.join(PROJECT_ROOT, "new_data/right_visual_positions_all_neurons.csv"))
    table = table.drop_duplicates("root_id").set_index("root_id")
    return table.reindex(graph["root_id"])[["x_axis", "y_axis"]].to_numpy()


def visual_positions(graph):
    position = photoreceptor_positions(graph)
    spread = {}
    types, src, dst, count = graph["cell_type"], graph["src"], graph["dst"], graph["count"]
    for name, sources in CHAIN:
        use = (types == name)[dst] & np.isin(types, sources)[src] & ~np.isnan(position[src, 0])
        use &= (graph["side"] == "right")[dst]
        w = np.bincount(dst[use], count[use], len(types))
        mean = np.stack([np.bincount(dst[use], count[use] * position[src[use], i], len(types)) for i in (0, 1)], 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean /= w[:, None]
        d = ((position[src[use]] - mean[dst[use]]) ** 2).sum(1)
        spread[name] = np.sqrt(np.average(d, weights=count[use]))
        here = (types == name) & (w > 0)
        position[here] = mean[here]
    return position, spread


def input_positions(graph, position, target, source):
    """Mean position of the *source* neurons that contact each *target* neuron."""
    types, src, dst, count = graph["cell_type"], graph["src"], graph["dst"], graph["count"]
    use = (types == target)[dst] & (types == source)[src] & ~np.isnan(position[src, 0]) & ((graph["side"] == "right")[dst])
    w = np.bincount(dst[use], count[use], len(types))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.stack([np.bincount(dst[use], count[use] * position[src[use], i], len(types)) / w for i in (0, 1)], 1)


if __name__ == "__main__":
    graph = load_graph()
    position, spread = visual_positions(graph)
    print("spread of the inputs of each neuron (px):", {k: round(v, 1) for k, v in spread.items()})
    r7 = position[(graph["cell_type"] == "R7") & (graph["side"] == "right")]
    from scipy.spatial import cKDTree
    print("distance between neighbouring R7 (px):", np.median(cKDTree(r7).query(r7, 2)[0][:, 1]).round(1))
    l1 = position[(graph["cell_type"] == "L1") & (graph["side"] == "right")]; l1 = l1[~np.isnan(l1[:, 0])]
    print("distance between neighbouring L1 (px):", np.median(cKDTree(l1).query(l1, 2)[0][:, 1]).round(1))
    for family, centre, others in (("T4", "Mi1", ["Tm3", "Mi4", "Mi9", "C3"]), ("T5", "Tm1", ["Tm2", "Tm4", "Tm9"])):
        for sub in "abcd":
            c = input_positions(graph, position, family + sub, centre)
            for other in others:
                d = input_positions(graph, position, family + sub, other) - c
                d = d[~np.isnan(d[:, 0])]
                m, r = np.median(d, 0), np.hypot(*d.T)
                unit = d[r > 0] / r[r > 0, None]
                print(f"{family}{sub} {other} - {centre}: n={len(d)} median shift=({m[0]:6.1f},{m[1]:6.1f}) px "
                      f"angle={np.degrees(np.arctan2(*unit.mean(0)[::-1])):5.0f} consistency={np.hypot(*unit.mean(0)):.2f}")
