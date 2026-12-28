"""Direction selectivity of T4 and T5 with the connectome's weights, none of them trained.

    python random_networks/motion.py --output results/motion/biological.csv --graphs 0

Every neuron is a leaky unit, ``tau dv/dt = -v + gain * sum(w r)``, where ``w`` is the signed
synapse count divided by the synapses that the neuron receives, and ``r`` its change of rate
from rest. Bright (ON) and dark (OFF) bars cross the eye in 12 directions. The direction
selectivity of a cell is the length of the vector sum of its peak responses divided by
their sum. Angles are in the image frame of the model: x to the right, y upwards.

``--tau uniform``: all neurons equally fast, only the wiring can create delays.
``--tau slow<ms>``: Mi4, Mi9, Tm9 and CT1 slower than the other neurons (20 ms). Recordings
say which ones are slow and sustained (Mi4, Mi9, Tm9: Arenz et al. 2017), and calcium filters
of Tm9 are 2 to 5 times slower than those of Tm1, Tm2 and Tm4. The values used are not measured.

``--tau control|raw|cdm``: filters fitted to recordings (Arenz et al. 2017, tables S1 and S2).
Mi1, Tm3, Tm1, Tm2 and Tm4 are band-pass (a high-pass and a low-pass filter), Mi4, Mi9 and Tm9
low-pass. ``control`` and ``cdm`` (octopamine agonist, active state) are corrected for the
calcium indicator (350 ms); ``raw`` is control without that correction. The filters describe
the whole path from the stimulus to the cell, here they are applied to the cell alone, so the
neurons before it add some delay. The other neurons, CT1 included, were not recorded: ``--rest``
and ``--ct1``. CT1 is one cell per side with independent terminals, but one unit in this model.
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
import torch

from paths import PROJECT_ROOT
from random_networks.fixed_weights import DEVICE, edge_weights, load_graph, torch_graph
from random_networks.fixed_weights_random import KINDS, exchange_targets, target_groups
from trainyourfly.eye_models.voronoi_cells import VoronoiCells

SLOW = ("Mi4", "Mi9", "Tm9", "CT1")
# (high-pass, low-pass) time constants in ms
MEASURED = {
    "control": {"Mi1": (318, 54), "Tm3": (260, 27), "Mi4": (None, 38), "Mi9": (None, 77),
                "Tm1": (296, 44), "Tm2": (153, 14), "Tm4": (249, 24), "Tm9": (None, 17)},
    "raw": {"Mi1": (1078, 266), "Tm3": (1769, 158), "Mi4": (None, 519), "Mi9": (None, 546),
            "Tm1": (632, 271), "Tm2": (962, 113), "Tm4": (788, 186), "Tm9": (None, 462)},
    "cdm": {"Mi1": (75, 75), "Tm3": (44, 44), "Mi4": (None, 28), "Mi9": (None, 43),
            "Tm1": (32, 32), "Tm2": (18, 18), "Tm4": (86, 15), "Tm9": (None, 8)},
}
# Known preferred directions: front-to-back, back-to-front, up and down (T4c and T5c, up:
# Shinomiya et al. 2019). In the image of the right eye the front is left and dorsal is up.
EXPECTED = {"a": 0, "b": 180, "c": 90, "d": -90}
SUBTYPES = [f + s for f in ("T4", "T5") for s in "abcd"]
CONTROLS = ["L1", "L2", "L3", "Mi1", "Tm3", "Tm1", "Tm2", "Tm9"]
ANGLES = np.arange(0, 360, 30)


def time_constants(name, types, rest, ct1):
    """Low-pass and high-pass time constants (ms) of each neuron; no high-pass is infinite."""
    low, high = np.full(len(types), 40.0 if name == "uniform" else rest), np.full(len(types), np.inf)
    if name in MEASURED:
        for cell_type, (hp, lp) in MEASURED[name].items():
            low[types == cell_type] = lp
            high[types == cell_type] = hp or np.inf
        low[types == "CT1"] = ct1
    elif name != "uniform":
        low[np.isin(types, SLOW)] = float(name[4:])
    return low, high


def eye_input(graph, width, seeing):
    """Function from the front of the bar to the photoreceptors ``[n_inputs, n_stimuli]``."""
    voronoi = VoronoiCells(os.path.join(PROJECT_ROOT, "new_data"), eye="right", neurons="all", voronoi_criteria="R7")
    neurons = voronoi.get_tesselated_neurons().drop_duplicates("root_id").set_index("root_id")
    cell = neurons["voronoi_indices"].reindex(graph["root_id"][graph["inputs"]]).to_numpy()
    assert not np.isnan(cell).any()
    cell = torch.as_tensor(cell.astype(int), device=DEVICE)
    pixels = torch.as_tensor(voronoi.get_image_indices(), device=DEVICE)
    where = torch.as_tensor(voronoi.img_coords - 255.5, device=DEVICE, dtype=torch.float32)
    counts = torch.bincount(pixels, minlength=len(voronoi.centers)).clamp_min(1)
    angles = torch.as_tensor(np.radians(ANGLES), device=DEVICE, dtype=torch.float32)
    along = where @ torch.stack([angles.cos(), angles.sin()])  # position of each pixel along each direction

    sees = np.isin(graph["cell_type"][graph["inputs"]], seeing).astype(np.float32)
    sees = torch.as_tensor(sees, device=DEVICE)[:, None]

    def bar(front):
        inside = (front - along).clamp(0, 1) * (along - front + width).clamp(0, 1)
        mean = torch.zeros(len(counts), len(ANGLES), device=DEVICE).index_add_(0, pixels, inside) / counts[:, None]
        return torch.cat([mean, -mean], 1)[cell] * sees  # ON, OFF

    return bar


@torch.no_grad()
def respond(matrix, edge, inputs, cells, tau, gain, activation, speed, dt):
    """Peak change of rate of *cells* for each bar, ``[n_cells, 2, 12]``."""
    n = matrix.shape[0]
    inputs = torch.as_tensor(inputs, device=DEVICE)
    cells = torch.as_tensor(cells, device=DEVICE)
    low, high = (torch.as_tensor(dt / t, device=DEVICE, dtype=torch.float32)[:, None] for t in tau)
    slow_drive = torch.zeros(n, 2 * len(ANGLES), device=DEVICE)  # what the high-pass filter removes
    v = torch.zeros(n, 2 * len(ANGLES), device=DEVICE)
    peak = torch.zeros(len(cells), v.shape[1], device=DEVICE)
    for front in np.arange(-370, 460, speed * dt / 10):
        r = v if activation == "linear" else v.clamp_min(-1) if activation == "rectified" else torch.tanh(v)
        drive = gain * (matrix @ r)
        drive[inputs] += edge(front)
        slow_drive = slow_drive + high * (drive - slow_drive)
        v = v + low * (drive - slow_drive - v)
        peak = torch.maximum(peak, v[cells])
    return peak.view(len(cells), 2, len(ANGLES)).cpu().numpy()


def selectivity(peak):
    """Selectivity index and preferred direction (degrees) for ``[n_cells, 12]``."""
    total = peak.sum(1)
    vector = peak @ np.exp(1j * np.radians(ANGLES))
    with np.errstate(invalid="ignore", divide="ignore"):
        index = np.where(total > 0, np.abs(vector) / total, np.nan)
    return index, np.angle(vector, deg=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True)
    parser.add_argument("--graphs", type=int, default=10)
    parser.add_argument("--kinds", nargs="*", default=KINDS, choices=KINDS)
    parser.add_argument("--tau", nargs="*", default=("uniform", "slow60", "slow150"))
    parser.add_argument("--gain", type=float, nargs="*", default=(0.9,))
    parser.add_argument("--activation", nargs="*", default=("rectified",))
    parser.add_argument("--speed", type=float, default=1.0, help="pixels per 10 ms; a column is 9 px")
    parser.add_argument("--dt", type=float, default=10.0, help="ms; use 5 with the measured filters")
    parser.add_argument("--rest", type=float, default=20.0, help="time constant of the neurons not recorded, ms")
    parser.add_argument("--ct1", type=float, default=20.0, help="time constant of CT1 with the measured filters, ms")
    parser.add_argument("--photoreceptors", nargs="*", default=("R1-6", "R7", "R8"), help="those that see the bars")
    parser.add_argument("--width", type=float, default=27.0, help="width of the bar, in pixels")
    parser.add_argument("--signs", default="neuron", choices=("neuron", "known"), help="known: known_nt over top_nt")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message="Sparse CSR")
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    graph = load_graph()
    types, n = graph["cell_type"], len(graph["root_id"])
    cells = np.flatnonzero(np.isin(types, SUBTYPES + CONTROLS) & (graph["side"] == "right"))
    weights = edge_weights(graph, args.signs)
    taus = {t: time_constants(t, types, args.rest, args.ct1) for t in args.tau}
    edge = eye_input(graph, args.width, args.photoreceptors)
    rows = []

    def evaluate(kind, seed, dst):
        start = time.time()
        matrix = torch_graph(graph["src"], dst, weights, n, True)
        for tau in args.tau:
            for activation in args.activation:
                for gain in args.gain:
                    peak = respond(matrix, edge, graph["inputs"], cells, taus[tau], gain, activation, args.speed, args.dt)
                    for name in SUBTYPES + CONTROLS:
                        # T4 is measured with bright bars and T5 with dark ones, as in the fly
                        for polarity in (0, 1):
                            here = peak[types[cells] == name, polarity]
                            index, angle = selectivity(here)
                            ok = ~np.isnan(index)
                            unit = np.exp(1j * np.radians(angle[ok]))
                            mean = unit.mean() if ok.any() else np.nan
                            row = dict(kind=kind, seed=seed, tau=tau, activation=activation, gain=gain, cell_type=name,
                                       edge=("ON", "OFF")[polarity], cells=int(ok.sum()), dsi=np.mean(index[ok]),
                                       agreement=np.abs(mean), direction=np.angle(mean, deg=True),
                                       response=here.max(1).mean())
                            if name in SUBTYPES:
                                off = np.radians(angle[ok] - EXPECTED[name[-1]])
                                row |= dict(alignment=np.cos(off).mean(), correct=(np.cos(off) > np.cos(np.pi / 4)).mean(),
                                            score=(index[ok] * np.cos(off)).mean())
                            rows.append(row)
        pd.DataFrame(rows).to_csv(args.output, index=False)
        print(kind, seed, f"{time.time() - start:.0f}s", flush=True)

    evaluate("biological", 0, graph["dst"])
    for kind in args.kinds if args.graphs else ():
        group = target_groups(graph, kind)
        for seed in range(args.graphs):
            evaluate(kind, seed, exchange_targets(graph["dst"], group, seed))
        del group


if __name__ == "__main__":
    main()
