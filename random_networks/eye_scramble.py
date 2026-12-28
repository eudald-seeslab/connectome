"""Does the wiring need the image in the right place? Fixed weights, with the eye scrambled.

    python random_networks/eye_scramble.py --seeds 0 10 --output results/eye_scramble/fixed.csv

Each ommatidium receives the colour of another Voronoi cell of the image. Its photoreceptors
stay together, with their own spectral sensitivity, and the connectome does not change.

``real``           the eye model of the paper
``flip_*, turn_*`` image flipped: cells change but neighbours are still neighbours
``local_<s>``      cells exchanged inside squares of <s> pixels (of 512)
``scramble``       cells exchanged in the whole eye, in the same way for all the images
``per_image``      cells exchanged in the whole eye, differently in each image
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
import torch

from random_networks.eye_scramble_prepare import CACHE, ORIENTATIONS
from random_networks.fixed_weights import (
    DEVICE, SPLITS, edge_weights, load_graph, load_images, ridge, simulate, torch_graph,
)


def permutation(kind, seed, centres):
    """Cell of the image that each cell of the eye receives."""
    rng = np.random.default_rng(seed)
    if not kind.startswith("local"):
        return rng.permutation(len(centres))
    side = int(kind.split("_")[1])
    corner = rng.uniform(0, side, 2)  # the borders of the squares move with the seed
    square = np.unique((centres + corner) // side, axis=0, return_inverse=True)[1].ravel()
    source = np.empty(len(centres), dtype=int)
    source[np.argsort(square, kind="stable")] = np.lexsort((rng.random(len(centres)), square))
    return source


def photoreceptors(cells, eye, kind, seed, split):
    """Activations ``[images, photoreceptors]`` under one condition. *cells*: memory map."""
    orientation = ORIENTATIONS.index(kind) if kind in ORIENTATIONS else 0
    x = torch.as_tensor(np.array(cells[:, orientation]), device=DEVICE)
    x = torch.cat([x, x.mean(-1, keepdim=True)], -1)
    if kind == "per_image":
        g = torch.Generator(DEVICE).manual_seed(10 * seed + SPLITS.index(split))
        order = torch.rand(x.shape[:2], generator=g, device=DEVICE).argsort(1)
        x = x.gather(1, order[..., None].expand_as(x))
    elif kind not in ORIENTATIONS:
        x = x[:, torch.as_tensor(permutation(kind, seed, eye["centres"]), device=DEVICE)]
    return x[:, torch.as_tensor(eye["cell"], device=DEVICE), torch.as_tensor(eye["channel"], device=DEVICE)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs=2, default=(0, 10))
    parser.add_argument("--kinds", nargs="*", default=("local_64", "local_128", "local_256", "scramble", "per_image"))
    parser.add_argument("--tasks", nargs="*", default=("colours", "shapes", "numerosity"))
    parser.add_argument("--passes", type=int, nargs="*", default=(3, 4, 5, 6))
    parser.add_argument("--retina", action="store_true", help="readout of the photoreceptors, without the brain")
    parser.add_argument("--activation", default="rectified")
    parser.add_argument("--eye", default="eye", help="eye, or eye_repaired (see eye_repair.py)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message="Sparse CSR")
    assert not os.path.exists(args.output), "choose another output"

    eye = dict(np.load(os.path.join(CACHE, args.eye + ".npz")))
    graph = load_graph()
    assert np.array_equal(graph["inputs"], eye["inputs"])
    matrix = torch_graph(graph["src"], graph["dst"], edge_weights(graph, "neuron"), len(graph["root_id"]), True)
    labels = {}
    for task in args.tasks:
        labels[task] = load_images(task, device="cpu", dtype=torch.float32)[1:]
    rows = []
    jobs = [(k, 0) for k in ORIENTATIONS] + [(k, s) for s in range(*args.seeds) for k in args.kinds]
    for kind, seed in jobs:
        start = time.time()
        for task, (y, equalized) in labels.items():
            features = {}
            for split in SPLITS:
                cells = np.load(os.path.join(CACHE, f"cells_{task}_{split}.npy"), mmap_mode="r")
                x = photoreceptors(cells, eye, kind, seed, split)
                if args.retina:
                    features[split] = x.double()[:, None]
                else:
                    features[split] = simulate(matrix, x, graph["inputs"], graph["readout"], max(args.passes), args.activation)
            for k in (0,) if args.retina else args.passes:
                f = {s: a[:, max(k - 1, 0)].to(DEVICE, torch.float64) for s, a in features.items()}
                for noise in (0, 0.1):
                    rows.append({"kind": kind, "seed": seed, "task": task, "passes": k, "noise": noise}
                                | ridge(f, y, equalized, noise=noise, seed=seed))
            del features, f
        pd.DataFrame(rows).to_csv(args.output, index=False)
        print(kind, seed, f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
