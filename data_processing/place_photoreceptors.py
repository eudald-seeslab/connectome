"""Correct the places of the photoreceptors in the image, for both eyes.

    python data_processing/place_photoreceptors.py <folder with the files of fix_coordinates.Rmd> <output folder>

Two errors of ``fix_coordinates.Rmd`` are corrected in ``{side}_visual_positions_*_neurons.csv``:

1. R7 and R8 were matched to the ommatidia with coordinates in other units, which left them
   almost at random. Their anatomical coordinates cannot place them: FlyWire gives one point
   per neuron, anywhere along an axon that crosses the optic chiasm, where front and back swap.
   Their connections do. R1-6, which were right, give a place to the lamina neurons they contact
   (L1-L3); these, to the neurons that take their inputs from a small part of the eye; and each
   R7 and R8 goes to the mean place of the neurons it contacts. Those with fewer than 5 such
   synapses take the mean place of their anatomical neighbours. Then each R8 joins an R7, near it
   and if possible in contact with it, because an ommatidium has one of each.
2. The sign of a principal component is arbitrary. Dorsal is now up (large ``y_axis``) in both
   eyes, and the front of the fly is left in the right eye and right in the left eye.

``x``, ``y``, ``z``, ``PC1`` and ``PC2`` do not change. The new column ``placed_by`` says where the
place comes from: ``pca``, ``connections`` or ``neighbours``.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from paths import PROJECT_ROOT

FRAME = 512
SPACING = 5  # px, smallest distance between ommatidia
AXES = ["x_axis", "y_axis"]
VOXEL = [4, 4, 40]  # nm


def mean_place(matrix, place, wanted, least):
    """Mean place of the partners (columns) of each *wanted* neuron, weighted by synapses, and its spread."""
    known = ~np.isnan(place[:, 0])
    part = matrix[:, known]
    total = np.asarray(part.sum(1)).ravel()
    rows = wanted & (total >= least)
    mean, square = np.full(place.shape, np.nan), np.full(place.shape, np.nan)
    mean[rows] = (part @ place[known])[rows] / total[rows, None]
    square[rows] = (part @ place[known] ** 2)[rows] / total[rows, None]
    return mean, np.sqrt(np.maximum(square - mean**2, 0).sum(1))


def place_r7_r8(place, types, eye, neurons, inputs_of):
    """*place*: that of the R1-6, NaN for all the other neurons. *eye*: photoreceptors of this eye."""
    r7_r8 = eye & np.isin(types, ("R7", "R8"))
    place = place.copy()
    lamina, _ = mean_place(inputs_of, place, neurons & np.isin(types, ("L1", "L2", "L3")), 5)
    place = lamina
    for _ in range(3):
        mean, spread = mean_place(inputs_of, place, neurons & np.isnan(place[:, 0]), 10)
        small = spread < 40
        place[small] = mean[small]
    outputs_of = inputs_of.T.tocsr()
    result, _ = mean_place(outputs_of, place, r7_r8, 5)

    rng = np.random.default_rng(1)
    halves = [np.where((rng.random(len(place)) < 0.5)[:, None] == half, place, np.nan) for half in (True, False)]
    one, two = (mean_place(outputs_of, h, r7_r8, 5)[0] for h in halves)
    print(f"  two halves of the partners agree within {np.nanmedian(np.hypot(*(one - two).T)):.0f} px")
    return result


def same_ommatidium(place, r7, r8, contacts, node):
    """Pair the R7 with the R8, one to one: near each other, and rather if they are in contact."""
    distance = np.hypot(*(place[r7][:, None] - place[r8][None]).transpose(2, 0, 1))
    touch = np.zeros(distance.shape, dtype=bool)
    a, b = ~np.isnan(node[r7]), ~np.isnan(node[r8])
    touch[np.ix_(a, b)] = contacts[node[r7[a]].astype(int)][:, node[r8[b]].astype(int)].toarray() >= 5
    first, second = linear_sum_assignment(distance - 50 * touch)
    return r7[first], r8[second]


def separate(points):
    """Push apart the points closer than SPACING, so that every Voronoi cell has some pixels."""
    points = points + np.random.default_rng(0).normal(0, 1e-3, points.shape)  # some coincide
    for _ in range(500):
        close = cKDTree(points).query_pairs(SPACING, output_type="ndarray")
        if not len(close):
            break
        gap = points[close[:, 0]] - points[close[:, 1]]
        size = np.hypot(*gap.T)[:, None]
        push = gap / size * (SPACING * 1.05 - size) / 2
        np.add.at(points, close[:, 0], push)
        np.add.at(points, close[:, 1], -push)
        points = points.clip(0, FRAME)
    return points


def correct(table, side, graph):
    types, sides, inputs_of, root_id = graph
    index = pd.Series(np.arange(len(root_id)), index=root_id)
    table = table.copy()
    node = index.reindex(table["root_id"])
    r1_6 = (table["cell_type"] == "R1-6").to_numpy()
    in_graph = node.notna().to_numpy()

    place, eye = np.full((len(root_id), 2), np.nan), np.zeros(len(root_id), bool)
    use = r1_6 & in_graph
    place[node[use].astype(int)] = table.loc[use, AXES].to_numpy()
    eye[node[in_graph].astype(int)] = True
    neurons = (sides == side) & ~np.isin(types, ("R1-6", "R7", "R8"))
    found = place_r7_r8(place, types, eye, neurons, inputs_of)

    new = np.full((len(table), 2), np.nan)
    source = np.full(len(table), "", dtype=object)
    new[in_graph] = found[node[in_graph].astype(int)]
    source[~np.isnan(new[:, 0])] = "connections"
    seen = source == "connections"

    # Independent checks: neither contacts between R7 and R8 nor anatomy were used above
    raw = table[["x", "y", "z"]].to_numpy(float) * VOXEL
    near = cKDTree(raw[seen]).query(raw[seen], 8)[1][:, 1:]
    guess = np.median(new[seen][near], 1)
    print(f"  distance to the median place of the 7 anatomical neighbours: {np.median(np.hypot(*(guess - new[seen]).T)):.0f} px")
    contacts = inputs_of + inputs_of.T
    here = np.flatnonzero(~r1_6 & in_graph)
    nodes = node.iloc[here].astype(int).to_numpy()
    block = contacts[nodes][:, nodes].toarray()
    kind = table["cell_type"].to_numpy()[here]
    block[kind[:, None] == kind[None]] = 0  # only R7 with R8
    partner, strength = here[block.argmax(1)], block.max(1)
    pair = (strength >= 5) & seen[here] & seen[partner]
    rng = np.random.default_rng(0)
    for name, other in (("the R7 and R8 that contact each other", partner[pair]), ("R7 and R8 at random", rng.permutation(partner[pair]))):
        print(f"  distance between {name}: {np.median(np.hypot(*(new[here[pair]] - new[other]).T)):.0f} px ({pair.sum()})")
    old = table[AXES].to_numpy()
    print(f"  the previous places were {np.median(np.hypot(*(old[seen] - new[seen]).T)):.0f} px away")

    rest = ~r1_6 & np.isnan(new[:, 0])
    distance, near = cKDTree(raw[seen]).query(raw[rest], 7)
    weight = 1 / (distance + 1)[..., None]
    new[rest] = (new[seen][near] * weight).sum(1) / weight.sum(1)
    source[rest] = "neighbours"
    r7, r8 = (np.flatnonzero(table["cell_type"] == name) for name in ("R7", "R8"))
    pair_r7, pair_r8 = same_ommatidium(new, r7, r8, contacts, node.to_numpy())
    print(f"  each R8 moves {np.median(np.hypot(*(new[pair_r7] - new[pair_r8]).T)):.0f} px to join its R7")
    # The place of the ommatidium comes from the member with connections, or from both
    known = np.isin(np.arange(len(table)), np.flatnonzero(source == "connections"))
    weight = np.where(known[pair_r8] & ~known[pair_r7], 1.0, np.where(known[pair_r7] & ~known[pair_r8], 0.0, 0.5))
    new[pair_r7] += weight[:, None] * (new[pair_r8] - new[pair_r7])
    before = new[r7].copy()
    new[r7] = separate(new[r7])
    moved = np.hypot(*(new[r7] - before).T)
    print(f"  R7 moved to keep them {SPACING} px apart: {(moved > 0.1).sum()}, by {moved.max():.0f} px at most")
    new[pair_r8] = new[pair_r7]
    new[r1_6], source[r1_6] = old[r1_6], "pca"

    # FlyWire: y grows towards ventral, z towards posterior
    for axis, reference, sign in ((1, "y", -1), (0, "z", 1 if side == "right" else -1)):
        relation = np.corrcoef(new[r1_6, axis], table.loc[r1_6, reference])[0, 1]
        flip = np.sign(relation) != sign
        print(f"  {AXES[axis]} against {reference}: {relation:.2f}", "-> flipped" if flip else "-> kept")
        if flip:
            new[:, axis] = FRAME - new[:, axis]
    table[AXES] = new
    table["placed_by"] = source
    print(" ", table.loc[~r1_6, "placed_by"].value_counts().to_dict())
    centres = table[table["cell_type"] == "R7"]
    assert not centres.duplicated(AXES).any(), "two R7 in the same place would share a Voronoi cell"
    return table


def load_graph():
    """Cell types, sides, synapse counts ``[post, pre]`` and identifiers of all the neurons."""
    folder = os.path.join(PROJECT_ROOT, "new_data")
    neurons = pd.read_csv(os.path.join(folder, "classification.csv"))
    index = pd.Series(np.arange(len(neurons)), index=neurons["root_id"])
    pairs = pd.read_csv(os.path.join(folder, "connections.csv"))
    pre, post = index.reindex(pairs["pre_root_id"]).to_numpy(), index.reindex(pairs["post_root_id"]).to_numpy()
    ok = ~np.isnan(pre) & ~np.isnan(post)
    matrix = csr_matrix(
        (pairs["syn_count"].to_numpy(float)[ok], (post[ok].astype(int), pre[ok].astype(int))), shape=(len(neurons),) * 2
    )
    return neurons["cell_type"].fillna("").to_numpy(str), neurons["side"].fillna("").to_numpy(str), matrix, neurons["root_id"].to_numpy()


def main(source, output):
    graph = load_graph()
    for side in ("right", "left"):
        print(side)
        old = pd.read_csv(os.path.join(source, f"{side}_visual_positions_all_neurons.csv"))
        new = correct(old, side, graph)
        new.to_csv(os.path.join(output, f"{side}_visual_positions_all_neurons.csv"), index=False)

        # Centre of the eye: the same rectangle as before, stretched to the frame
        selected = pd.read_csv(os.path.join(source, f"{side}_visual_positions_selected_neurons.csv"))
        kept = new[new["root_id"].isin(selected.loc[selected["cell_type"] == "R1-6", "root_id"])][AXES]
        low, high = kept.min(), kept.max()
        inside = ((new[AXES] >= low) & (new[AXES] <= high)).all(axis=1)
        part = new[inside].copy()
        part[AXES] = (part[AXES] - low) / (high - low) * FRAME
        part.to_csv(os.path.join(output, f"{side}_visual_positions_selected_neurons.csv"), index=False)
        print("  selected:", part["cell_type"].value_counts().to_dict())


if __name__ == "__main__":
    main(*sys.argv[1:3])
