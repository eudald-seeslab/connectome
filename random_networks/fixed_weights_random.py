"""Is the biological wiring special when no connection is trained?

    python random_networks/fixed_weights_random.py --seeds 0 10 --activation rectified

Compares it with random graphs that keep more and more of its properties. In all of them
connections exchange their targets, so every neuron keeps its number of inputs and outputs,
its transmitter, and the synapse counts of its outputs:

``degree``      targets exchanged in the whole brain
``place``       only between target neurons in the same cube of 20 um
``type``        only between connections with the same types (and sides) of source and target
``type_place``  both restrictions
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
import torch

from random_networks.fixed_weights import (
    DEVICE, SPLITS, edge_weights, load_graph, load_images, ridge, simulate, torch_graph,
)

KINDS = ("degree", "place", "type", "type_place")
CUBE = 20_000  # nm


def target_groups(graph, kind):
    """Connections of the same group can exchange their targets."""
    n = len(graph["root_id"])
    cube = np.unique(np.floor(graph["position"] / CUBE).astype(int), axis=0, return_inverse=True)[1].ravel()
    names = pd.Series(graph["cell_type"]).where(graph["cell_type"] != "Unknown", graph["super_class"])
    kinds = pd.factorize(names + "_" + graph["side"])[0].astype(np.int64)
    src, dst = graph["src"], graph["dst"]
    group = np.zeros(len(src), dtype=np.int64)
    if "place" in kind:
        group = cube[dst].astype(np.int64)
    if "type" in kind:
        pair = np.unique(kinds[src] * n + kinds[dst], return_inverse=True)[1]
        group = np.unique(pair * (cube.max() + 1) + group, return_inverse=True)[1]
    return group


def exchange_targets(dst, group, seed):
    generator = torch.Generator(DEVICE).manual_seed(seed)
    group = torch.as_tensor(group, device=DEVICE, dtype=torch.float64)
    before = torch.argsort(group)
    after = torch.argsort(group + torch.rand(len(group), generator=generator, device=DEVICE, dtype=torch.float64))
    new = torch.empty(len(dst), dtype=torch.int64, device=DEVICE)
    new[before] = torch.as_tensor(dst, device=DEVICE, dtype=torch.int64)[after]
    return new.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs=2, default=(0, 10))
    parser.add_argument("--kinds", nargs="*", default=KINDS, choices=KINDS)
    parser.add_argument("--activation", default="rectified", choices=("linear", "tanh", "rectified"))
    parser.add_argument("--signs", default="neuron", choices=("none", "neuron"))
    parser.add_argument("--passes", type=int, default=6)
    parser.add_argument("--tasks", nargs="*", default=("shapes", "numerosity"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message="Sparse CSR")

    graph = load_graph()
    n, src, dst = len(graph["root_id"]), graph["src"], graph["dst"]
    weights = edge_weights(graph, args.signs)
    images = {task: load_images(task, dtype=torch.float32) for task in args.tasks}
    position = graph["position"]
    rows = []

    def evaluate(kind, seed, targets):
        start = time.time()
        length = np.linalg.norm(position[src] - position[targets], axis=1)
        info = {
            "kind": kind, "seed": seed, "unchanged": float((targets == dst).mean()),
            "length_um": float(np.average(length, weights=graph["count"]) / 1000),
        }
        matrix = torch_graph(src, targets, weights, n, True)
        for task, (x, y, equalized) in images.items():
            activity = {
                s: simulate(matrix, x[s], graph["inputs"], graph["readout"], args.passes, args.activation)
                for s in SPLITS
            }
            for k in range(3, args.passes + 1):
                f = {s: a[:, k - 1].to(DEVICE, torch.float64) for s, a in activity.items()}
                for noise in (0, 0.1):
                    rows.append(info | {"task": task, "passes": k, "noise": noise, "activation": args.activation,
                                        "signs": args.signs} | ridge(f, y, equalized, noise=noise))
        pd.DataFrame(rows).to_csv(args.output, index=False)
        print(kind, seed, f"{time.time() - start:.0f}s", info, flush=True)

    evaluate("biological", 0, dst.astype(np.int64))
    groups = {kind: target_groups(graph, kind) for kind in args.kinds}
    for seed in range(*args.seeds):
        for kind in args.kinds:
            evaluate(kind, seed, exchange_targets(dst, groups[kind], seed))


if __name__ == "__main__":
    main()
