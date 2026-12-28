"""Where are the R7 and R8 of the model eye, and where should they be?

    python random_networks/eye_repair.py

R1-6 give a position to the lamina neurons (L1-L3) they contact, and these to the columnar
neurons of the medulla. The mean position of the medulla neurons that an R7 or R8 contacts
is the place of the image it should see. Neurons without enough synapses take their place from
a smooth map of the anatomical coordinates, fitted on the others.
Writes the repaired eye to results/eye_scramble/cache/eye_repaired.npz.
"""
import os

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from paths import PROJECT_ROOT
from random_networks.eye_scramble_prepare import CACHE
from random_networks.fixed_weights import load_graph

LAMINA = ("L1", "L2", "L3")


def mean_position(matrix, position, known, wanted, least=5):
    """Mean position of the *known* partners of each *wanted* neuron, weighted by synapses."""
    part = matrix[:, known]
    total = np.asarray(part.sum(1)).ravel()
    result = np.full(position.shape, np.nan)
    rows = wanted & (total >= least)
    result[rows] = (part @ position[known])[rows] / total[rows, None]
    return result


def smooth_map(raw, target, degree):
    """Least-squares polynomial from the anatomical coordinates to the image."""
    mean, std = raw.mean(0), raw.std(0)

    def terms(x):
        z = (x - mean) / std
        powers = [p for p in np.ndindex(*[degree + 1] * 3) if sum(p) <= degree]
        return np.stack([np.prod(z ** np.array(p), 1) for p in powers], 1)

    weights = np.linalg.lstsq(terms(raw), target, rcond=None)[0]
    return lambda x: terms(x) @ weights


def main():
    graph = load_graph()
    types, n = graph["cell_type"], len(graph["root_id"])
    right = graph["side"] == "right"
    inputs_of = csr_matrix((graph["count"], (graph["dst"], graph["src"])), shape=(n, n))
    outputs_of = inputs_of.T.tocsr()
    table = pd.read_csv(os.path.join(PROJECT_ROOT, "new_data/right_visual_positions_all_neurons.csv"))
    table = table.drop_duplicates("root_id").set_index("root_id").reindex(graph["root_id"])
    model = table[["x_axis", "y_axis"]].to_numpy(float)
    raw = table[["x", "y", "z"]].to_numpy(float)
    placed = ~np.isnan(model[:, 0])

    lamina = mean_position(inputs_of, model, placed & (types == "R1-6"), right & np.isin(types, LAMINA))
    both = lamina.copy()
    neurons = right & ~np.isin(types, ("R1-6", "R7", "R8"))
    for _ in range(3):  # add neurons whose inputs come from a small part of the eye
        known = ~np.isnan(both[:, 0])
        mean = mean_position(inputs_of, both, known, neurons & ~known, 10)
        square = mean_position(inputs_of, both**2, known, neurons & ~known, 10)
        small = np.sqrt(np.maximum(square - mean**2, 0).sum(1)) < 40
        both[small] = mean[small]
        print("neurons with a place:", int((~np.isnan(both[:, 0])).sum()))
    # Two halves of the partners give two estimates: their distance measures the error of the method
    known, half = ~np.isnan(both[:, 0]), np.random.default_rng(1).random(n) < 0.5
    photoreceptors = placed & np.isin(types, ("R7", "R8"))
    one, two = (mean_position(outputs_of, both, known & h, photoreceptors) for h in (half, ~half))
    print(f"distance between estimates from two halves of the partners: {np.nanmedian(np.hypot(*(one - two).T)):.0f} px")
    target = mean_position(outputs_of, both, known, photoreceptors)

    rng = np.random.default_rng(0)
    new = np.full((n, 2), np.nan)
    for name in ("R7", "R8"):
        seen = (types == name) & ~np.isnan(target[:, 0])
        error = np.hypot(*(model[seen] - target[seen]).T)
        shuffled = [np.median(np.hypot(*(rng.permutation(model[seen]) - target[seen]).T)) for _ in range(500)]
        print(f"{name}: {seen.sum()} of {(placed & (types == name)).sum()} with a place from connections; "
              f"distance to the model's place {np.median(error):.0f} px, if shuffled {np.mean(shuffled):.0f} px")
    seen = np.isin(types, ("R7", "R8")) & ~np.isnan(target[:, 0])
    everyone = np.isin(types, ("R7", "R8")) & placed
    best = None
    for degree in (1, 2, 3):
        fold = rng.permutation(seen.sum()) % 10
        guess = np.empty((seen.sum(), 2))
        for f in range(10):
            guess[fold == f] = smooth_map(raw[seen][fold != f], target[seen][fold != f], degree)(raw[seen][fold == f])
        error = np.median(np.hypot(*(guess - target[seen]).T))
        print(f"map of degree {degree}: error in neurons not used to fit it {error:.0f} px",
              "correlations", [round(np.corrcoef(guess[:, i], target[seen][:, i])[0, 1], 2) for i in (0, 1)])
        if best is None or error < best[0]:
            best = (error, smooth_map(raw[seen], target[seen], degree))
    new[everyone] = best[1](raw[everyone])

    new[seen] = target[seen]

    eye = dict(np.load(os.path.join(CACHE, "eye.npz")))
    centres = eye["centres"]
    moved = everyone[eye["inputs"]]
    cell = eye["cell"].copy()
    cell[moved] = cKDTree(centres).query(new[eye["inputs"][moved]])[1]
    print("cells with some R7/R8 after the repair:", len(np.unique(cell[moved])), "of", len(centres))
    print("their spread, px (repaired, all cells):", new[everyone].std(0).round(), centres.std(0).round())
    np.savez(os.path.join(CACHE, "eye_repaired.npz"), **(eye | {"cell": cell}))


if __name__ == "__main__":
    main()
