"""Correct the places of the photoreceptors in the image, for both eyes.

    python data_processing/place_photoreceptors.py <folder with the files of fix_coordinates.Rmd> <output folder>

Four errors of ``fix_coordinates.Rmd`` are corrected in ``{side}_visual_positions_*_neurons.csv``:

1. R7 and R8 were matched to the ommatidia with coordinates in other units, which left them
   almost at random. Their anatomical coordinates cannot place them: FlyWire gives one point
   per neuron, anywhere along an axon that crosses the optic chiasm, where front and back swap.
   Their connections do. R1-6, which were right, give a place to the lamina neurons they contact
   (L1-L3); these, to the neurons that take their inputs from a small part of the eye; and each
   R7 and R8 goes to the mean place of the neurons it contacts.
2. In the left eye the R1-6 of the ventral half contact pieces of lamina neurons that FlyWire
   has not joined, so they cannot place anything. There the Mi1 have the direction that Zhao et
   al. (2025) give to their column (``new_data/left_columns_zhao.csv``, made by
   ``results/zhao/columns.py``), brought to the image with the lamina neurons of the dorsal half.
3. The sign of a principal component is arbitrary. Dorsal is now up (large ``y_axis``) in both
   eyes, and the front of the fly is left in the right eye and right in the left eye.
4. The principal components are not the horizon and the vertical: the image is turned by TILT.

An ommatidium has one R7 and one R8, so they are paired. Those with fewer than 5 useful synapses
take the place of their partner (``ommatidium``) or, if it has none either, that of an ommatidium
that is missing (``gap``).

``x``, ``y``, ``z``, ``PC1`` and ``PC2`` do not change. The new column ``placed_by`` says where the
place comes from: ``pca``, ``connections``, ``ommatidium`` or ``gap``.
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


# Tilt of the image, degrees: how much the horizon goes down to the right. See results/zhao
TILT = {"right": 14, "left": 33}


def straighten(points, side):
    """Turn the image so that the horizon of the fly is horizontal."""
    angle = np.radians(TILT[side])
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return (points - FRAME / 2) @ turn.T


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


def columns_in_image(columns, lamina, inputs_of, laminar):
    """Places in the image of the Mi1 in *columns* and of the lamina neurons that contact them."""
    of_lamina, spread = mean_place(inputs_of.T.tocsr(), columns, laminar, 5)
    both = ~np.isnan(of_lamina[:, 0]) & ~np.isnan(lamina[:, 0]) & (spread < 14)
    x, y, keep = np.c_[of_lamina[both], np.ones(both.sum())], lamina[both], np.ones(both.sum(), bool)
    for _ in range(8):
        turn = np.linalg.lstsq(x[keep], y[keep], rcond=None)[0]
        error = np.hypot(*(x @ turn - y).T)
        keep = error < 3 * np.median(error)
    print(f"  map of Zhao to the image: {both.sum()} lamina neurons, {np.median(error):.0f} px")
    result = np.full(lamina.shape, np.nan)
    known = ~np.isnan(columns[:, 0])
    result[known] = np.c_[columns[known], np.ones(known.sum())] @ turn
    also = ~np.isnan(of_lamina[:, 0]) & (spread < 14)
    result[also] = np.c_[of_lamina[also], np.ones(also.sum())] @ turn
    return result


def place_r7_r8(place, types, eye, neurons, inputs_of, columns=None):
    """*place*: that of the R1-6, NaN for all the other neurons. *eye*: photoreceptors of this eye.

    *columns*: places of the Mi1 in the map of Zhao et al. (degrees), used instead of the R1-6.
    """
    r7_r8 = eye & np.isin(types, ("R7", "R8"))
    place = place.copy()
    laminar = neurons & np.isin(types, ("L1", "L2", "L3"))
    lamina, _ = mean_place(inputs_of, place, laminar, 5)
    if columns is not None:
        lamina = columns_in_image(columns, lamina, inputs_of, laminar)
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


def pair_ommatidia(place, r7, r8, contacts, node):
    """One R7 and one R8 in each ommatidium, both in the same place.

    First the R7 with the R8 near it, and rather if they are in contact. Those that are left
    alone get a partner without a known place, which takes theirs. The R7 and R8 that remain
    have hardly any synapse: what matters is that they mark an ommatidium, so they go where
    the R1-6 have none near.
    """
    known = ~np.isnan(place[:, 0])
    touch = np.zeros((len(r7), len(r8)), dtype=bool)
    a, b = ~np.isnan(node[r7]), ~np.isnan(node[r8])
    touch[np.ix_(a, b)] = contacts[node[r7[a]].astype(int)][:, node[r8[b]].astype(int)].toarray() >= 5
    distance = np.hypot(*(np.nan_to_num(place[r7])[:, None] - np.nan_to_num(place[r8])[None]).transpose(2, 0, 1))
    both = known[r7][:, None] & known[r8][None]
    one = known[r7][:, None] ^ known[r8][None]
    # near pairs, then one with a place and one without, then two without; never two far apart
    cost = np.where(both, np.where(distance - 50 * touch < 40, distance - 50 * touch, 1e4), np.where(one, 100.0 - 50 * touch, 200.0))
    first, second = linear_sum_assignment(cost)
    good = cost[first, second] < 1e4
    print(f"  R7 and R8 with a known place that share an ommatidium: {(both[first, second] & good).sum()}, {np.median(distance[first, second][both[first, second] & good]):.0f} px apart")
    return r7[first[good]], r8[second[good]]


def fill_gaps(points, centres, count):
    """The *count* points that are farthest from all the *centres*, one after another."""
    chosen, distance = [], cKDTree(centres).query(points)[0]
    for _ in range(count):
        chosen.append(points[distance.argmax()])
        distance = np.minimum(distance, np.hypot(*(points - chosen[-1]).T))
    return np.array(chosen).reshape(-1, 2)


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


def correct(table, side, graph, zhao=None):
    types, sides, inputs_of, root_id = graph
    index = pd.Series(np.arange(len(root_id)), index=root_id)
    table = table.copy()
    node = index.reindex(table["root_id"])
    r1_6 = (table["cell_type"] == "R1-6").to_numpy()

    # FlyWire: y grows towards ventral, z towards posterior
    for axis, reference, sign in ((1, "y", -1), (0, "z", 1 if side == "right" else -1)):
        relation = np.corrcoef(table.loc[r1_6, AXES[axis]], table.loc[r1_6, reference])[0, 1]
        flip = np.sign(relation) != sign
        print(f"  {AXES[axis]} against {reference}: {relation:.2f}", "-> flipped" if flip else "-> kept")
        if flip:
            table[AXES[axis]] = FRAME - table[AXES[axis]]
    turned = straighten(table[AXES].to_numpy(), side)
    low, high = turned[r1_6].min(0), turned[r1_6].max(0)
    print("  size of the straight eye:", (high - low).round())
    table[AXES] = (turned - low) / (high - low) * FRAME
    in_graph = node.notna().to_numpy()

    place, eye = np.full((len(root_id), 2), np.nan), np.zeros(len(root_id), bool)
    use = r1_6 & in_graph
    place[node[use].astype(int)] = table.loc[use, AXES].to_numpy()
    eye[node[in_graph].astype(int)] = True
    neurons = (sides == side) & ~np.isin(types, ("R1-6", "R7", "R8"))
    columns = None
    if zhao is not None:
        columns = np.full((len(root_id), 2), np.nan)
        columns[index[zhao["root_id"]]] = zhao[["towards_front", "up"]]
    found = place_r7_r8(place, types, eye, neurons, inputs_of, columns)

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

    r7, r8 = (np.flatnonzero(table["cell_type"] == name) for name in ("R7", "R8"))
    pair_r7, pair_r8 = pair_ommatidia(new, r7, r8, contacts, node.to_numpy())
    centre = np.nanmean([new[pair_r7], new[pair_r8]], axis=0) if len(pair_r7) else new[pair_r7]
    for members in (pair_r7, pair_r8):
        source[members[~seen[members]]] = "ommatidium"
        new[members] = centre
    lost = np.isnan(new[r7, 0])
    new[r7[lost]] = fill_gaps(old[r1_6], new[r7[~lost]], lost.sum())
    source[r7[lost]] = "gap"
    lost_r8 = np.isnan(new[r8, 0])
    partner = dict(zip(pair_r8, pair_r7))
    free = [p for p in r7 if p not in set(pair_r7)]
    for p in r8[lost_r8]:
        q = partner.get(p) if partner.get(p) is not None else (free.pop() if free else r7[0])
        partner[p] = q
        source[p] = "gap"
    before = new[r7].copy()
    new[r7] = separate(new[r7].clip(0, FRAME))
    moved = np.hypot(*(new[r7] - before).T)
    print(f"  R7 moved to keep them {SPACING} px apart: {(moved > 0.1).sum()}, by {moved.max():.0f} px at most")
    for p, q in partner.items():
        new[p] = new[q]
    new = new.clip(0, FRAME)
    new[r1_6], source[r1_6] = old[r1_6], "pca"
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
    zhao = pd.read_csv(os.path.join(PROJECT_ROOT, "new_data", "left_columns_zhao.csv"))
    for side in ("right", "left"):
        print(side)
        old = pd.read_csv(os.path.join(source, f"{side}_visual_positions_all_neurons.csv"))
        new = correct(old, side, graph, zhao if side == "left" else None)
        new.to_csv(os.path.join(output, f"{side}_visual_positions_all_neurons.csv"), index=False)

        # Centre of the eye: a rectangle as large as before around the same R1-6, stretched to the frame
        selected = pd.read_csv(os.path.join(source, f"{side}_visual_positions_selected_neurons.csv"))
        kept = new[new["root_id"].isin(selected.loc[selected["cell_type"] == "R1-6", "root_id"])][AXES]
        size = selected.loc[selected["cell_type"] == "R1-6"].merge(old, on="root_id")[[a + "_y" for a in AXES]]
        half = (size.max() - size.min()).to_numpy() / 2
        low, high = kept.mean() - half, kept.mean() + half
        inside = ((new[AXES] >= low) & (new[AXES] <= high)).all(axis=1)
        part = new[inside].copy()
        part[AXES] = (part[AXES] - low) / (high - low) * FRAME
        part.to_csv(os.path.join(output, f"{side}_visual_positions_selected_neurons.csv"), index=False)
        print("  selected:", part["cell_type"].value_counts().to_dict())


if __name__ == "__main__":
    main(*sys.argv[1:3])
