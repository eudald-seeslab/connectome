"""How much can be read with the connectome untouched (3 linear passes, one sign per neuron)?

    EYE_CACHE=results/eye_scramble/cache_corrected python random_networks/readout_ridge.py

Ridge on the standardised activity of the 916 Kenyon cells, or of the 82 output neurons that they
reach, with the penalty chosen on the validation images. Run normalization.py first: it makes the files.
Noise: a fraction of the standard deviation of each neuron.
"""
import os

import numpy as np
import pandas as pd
import torch

from random_networks.compare_useful_random import build_model
from random_networks.eye_scramble_trained import SOURCE
from random_networks.fixed_weights import load_images
from random_networks.normalization import NODES, load_x


def ridge(x, y):
    mean, std = x["train"].mean(0), x["train"].std(0).clamp_min(1e-30)
    z = {s: (v - mean) / std for s, v in x.items()}
    target = {s: 2.0 * v.double() - 1 for s, v in y.items()}
    values, vectors = torch.linalg.eigh(z["train"].T @ z["train"])
    projected = vectors.T @ (z["train"].T @ target["train"])
    best = (0, 0)
    for penalty in 10.0 ** torch.arange(-4, 7):
        w = vectors @ (projected / (values.clamp_min(0) + penalty))
        score = {s: ((z[s] @ w > 0) == (target[s] > 0)).double().mean().item() for s in ("validation", "test")}
        best = max(best, (score["validation"], score["test"]))
    return best[1]


if __name__ == "__main__":
    torch.set_num_threads(8)
    data, graph, nodes = (dict(np.load(p)) for p in (
        os.path.join(SOURCE, "data.npz"), os.path.join(SOURCE, "graph_biological.npz"), NODES))
    count = (graph["count"] * nodes["sign"][graph["src"]]).astype(np.float32)
    model = build_model(graph["src"], graph["dst"], count, data, 3, 0, "cpu")
    model.edge_activation_func = torch.ones_like
    model.double()
    to_mbon = torch.zeros(916, len(nodes["avoid"]), dtype=torch.float64)
    to_mbon[nodes["source"], nodes["target"]] = torch.as_tensor(nodes["synapses"], dtype=torch.float64)
    rows = []
    for task in ("shapes", "numerosity"):
        _, y, _ = load_images(task, device="cpu", dtype=torch.float32)
        y = {s: torch.as_tensor(v) for s, v in y.items()}
        kenyon = {}
        with torch.no_grad():
            for split in y:
                x = load_x(task, split, None).double()
                kenyon[split] = torch.cat([model.propagate(part) for part in x.split(1000)])
        activity = {"kenyon": kenyon, "mbon": {s: v @ to_mbon for s, v in kenyon.items()}}
        for name, x in activity.items():
            x = {s: v / v.abs().mean(1, keepdim=True) for s, v in x.items()}
            for noise in (0, 0.1):
                g = torch.Generator().manual_seed(0)
                std = x["train"].std(0)
                noisy = {s: v + noise * std * torch.randn(v.shape, generator=g, dtype=v.dtype) for s, v in x.items()}
                rows.append({"task": task, "readout": name, "noise": noise, "test": ridge(noisy, y)})
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv("results/normalization/ridge.csv", index=False)
