"""How to normalise the output of the paper's model, and one sign per neuron. Corrected eye.

    EYE_CACHE=results/eye_scramble/cache_corrected python random_networks/normalization.py --output results/normalization/runs.csv

Same protocol as compare_useful_random.py, without early stopping. Test accuracy every 10 epochs.

Normalisation of the mean activity of the Kenyon cells:
``batch``  divided by the norm over the batch of 8 images, as in the paper
``fixed``  divided by a constant: its mean absolute value over the training images at the start
``image``  divided by the mean absolute activity of the Kenyon cells in the same image
Readout (``--readouts``), always with the ``image`` normalisation when it is not ``mean``:
``mean``        mean of the 916 Kenyon cells: 2 weights and 2 biases
``kenyon``      one free weight per Kenyon cell and class
``mbon_fixed``  their real connections to the output neurons (MBONs), as they are; the answer is the
                mean of the approach MBONs (GABA, acetylcholine) minus the avoidance ones (glutamate, MBON01 to 07; Aso 2014)
``mbon_gain``   the same with one trained gain per MBON (0 to 1)
``mbon_edges``  the same with one trained gain per connection (0 to 1)
Signs: ``free`` (each connection learns its own, gain in [-1, 1]) or ``neuron`` (that of its transmitter, gain in [0, 1])
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch

from random_networks.eye_scramble_prepare import CACHE
from random_networks.eye_scramble_trained import SOURCE
from random_networks.compare_useful_random import BATCH, LEARNING_RATE, build_model
from random_networks.fixed_weights import load_images, neuron_signs
from paths import PROJECT_ROOT


NODES = os.path.join(PROJECT_ROOT, "results/normalization/nodes.npz")


def save_nodes():
    """The little that the jobs need of the whole graph: loading it all in each one takes too much memory."""
    kenyon = np.sort(np.load(os.path.join(SOURCE, "data.npz"))["readout"])
    with np.load(os.path.join(PROJECT_ROOT, "results/fixed_weights/cache/graph.npz")) as g:
        types, transmitter = g["cell_type"], g["top_nt"]
        pre, post, synapses = g["src"], g["dst"], g["count"]
    used = np.isin(pre, kenyon) & np.char.startswith(types.astype(str), "MBON")[post]
    mbon, target = np.unique(post[used], return_inverse=True)
    np.savez(NODES, sign=neuron_signs({"top_nt": transmitter, "cell_type": types}), source=np.searchsorted(kenyon, pre[used]),
             target=target, synapses=synapses[used], avoid=np.isin(types[mbon], [f"MBON0{i}" for i in range(1, 8)]))


def load_x(task, split, columns):
    """Activations of the useful photoreceptors, in a file that all the jobs share in memory."""
    from random_networks import eye_scramble

    path = os.path.join(CACHE, f"useful_{task}_{split}.npy")
    if not os.path.exists(path):
        eye_scramble.DEVICE = "cpu"
        eye = dict(np.load(os.path.join(CACHE, "eye.npz")))
        cells = np.load(os.path.join(CACHE, f"cells_{task}_{split}.npy"), mmap_mode="r")
        x = np.lib.format.open_memmap(path + ".part", "w+", np.float32, (len(cells), len(columns)))
        for i in range(0, len(cells), 500):
            x[i : i + 500] = eye_scramble.photoreceptors(cells[i : i + 500], eye, "real", 0, split)[:, columns].numpy()
        x.flush()
        os.rename(path + ".part", path)
    return torch.from_numpy(np.load(path, mmap_mode="c"))


def save_x(tasks):
    """Once, before the jobs."""
    data, graph = np.load(os.path.join(SOURCE, "data.npz")), np.load(os.path.join(SOURCE, "graph_biological.npz"))
    model = build_model(graph["src"], graph["dst"], graph["count"], data, 3, 0, "cpu")
    for task in tasks:
        for split in ("train", "validation", "test"):
            load_x(task, split, np.searchsorted(data["inputs"], model.input_nodes))


def job(task, normalization, signs, seed, epochs, rate=LEARNING_RATE, readout="mean", frozen=False):
    torch.set_num_threads(1)
    start = time.time()
    data = dict(np.load(os.path.join(SOURCE, "data.npz")))
    graph = np.load(os.path.join(SOURCE, "graph_biological.npz"))
    count = graph["count"].astype(np.float32)
    if signs == "neuron":
        count = count * np.load(NODES)["sign"][graph["src"]].astype(np.float32)
    model = build_model(graph["src"], graph["dst"], count, data, 3, seed, "cpu")
    if signs == "neuron":
        model.edge_activation_func = torch.sigmoid
    if frozen:  # the connectome as it is, with the same gain everywhere: only the readout learns
        torch.nn.init.zeros_(model.edge_weight_multiplier)
        model.edge_weight_multiplier.requires_grad_(False)
    columns = np.searchsorted(data["inputs"], model.input_nodes)
    x = {s: load_x(task, s, columns) for s in ("train", "validation", "test")}
    _, labels, equalized = load_images(task, device="cpu", dtype=torch.float32)
    y = {s: torch.as_tensor(labels[s]) for s in x}
    with torch.no_grad():
        constant = (x["train"] @ model.input_weights()).abs().mean()

    extra = []
    if readout == "kenyon":
        # Starts as the mean. A single vector: with two classes only the difference counts
        weights = torch.nn.Parameter(torch.full((916,), 1 / 916))
        extra = [weights]
    elif readout.startswith("mbon"):
        nodes = np.load(NODES)
        source, target, synapses, avoid = (torch.as_tensor(nodes["source"]), torch.as_tensor(nodes["target"]),
                                           nodes["synapses"], nodes["avoid"])
        # Synapses as a fraction of those the MBON receives from these cells
        total = np.bincount(target, synapses)
        share = torch.as_tensor(synapses / total[target], dtype=torch.float32)
        # Each group weighs by the synapses its MBONs receive
        side = torch.as_tensor(np.where(avoid, -total / total[avoid].sum(), total / total[~avoid].sum()), dtype=torch.float32)
        size = {"mbon_fixed": 0, "mbon_gain": len(avoid), "mbon_edges": len(share)}[readout]
        gains = torch.nn.Parameter(torch.zeros(size))  # sigmoid(0) = 0.5
        extra = [gains] if size else []

    def kenyon_weights():
        if readout == "kenyon":
            return weights
        gain = 0.5 if readout == "mbon_fixed" else torch.sigmoid(gains)[target if readout == "mbon_gain" else slice(None)]
        return torch.zeros(916).index_add(0, source, share * gain * side[target])

    def forward(images):
        if readout != "mean":
            activity = model.propagate(images)
            activity = activity / activity.abs().mean(1, keepdim=True).clamp_min(1e-30)
            return model.final_fc((activity @ kenyon_weights())[:, None])
        mean = images @ model.input_weights()
        if normalization == "batch":
            mean = mean / mean.norm()
        elif normalization == "fixed":
            mean = mean / constant
        else:
            mean = mean / model.propagate(images).abs().mean(1).clamp_min(1e-30)
        return model.final_fc(mean[:, None])

    order = torch.randperm(10000, generator=torch.Generator().manual_seed(0))

    @torch.no_grad()
    def test(split):
        hit = torch.zeros(10000, dtype=torch.bool)
        for rows in order.split(BATCH if normalization == "batch" else 500):
            hit[rows] = forward(x[split][rows]).argmax(1) == y[split][rows]
        controlled = np.asarray(equalized[split])
        return hit.float().mean().item(), hit.numpy()[controlled].mean() if controlled.any() else np.nan

    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW([p for p in [*model.parameters(), *extra] if p.requires_grad], lr=rate)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=rate, total_steps=10000 // BATCH * epochs)
    rows_out = []
    for epoch in range(1, epochs + 1):
        hits = 0
        for rows in torch.randperm(10000, generator=generator).split(BATCH):
            optimizer.zero_grad()
            output = forward(x["train"][rows])
            torch.nn.functional.cross_entropy(output, y["train"][rows]).backward()
            optimizer.step()
            scheduler.step()
            hits += (output.argmax(1) == y["train"][rows]).sum().item()
        if epoch % 10 == 0:
            overall, controlled = test("test")
            rows_out.append({"task": task, "normalization": normalization, "signs": signs, "seed": seed, "rate": rate, "readout": readout, "frozen": frozen, "parameters": sum(p.numel() for p in extra), "epoch": epoch,
                             "train": hits / 10000, "validation": test("validation")[0], "test": overall, "test_equalized": controlled, "seconds": time.time() - start})
    return rows_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--tasks", nargs="*", default=["shapes", "numerosity", "colours"])
    parser.add_argument("--normalizations", nargs="*", default=["batch", "fixed", "image"])
    parser.add_argument("--signs", nargs="*", default=["free", "neuron"])
    parser.add_argument("--readouts", nargs="*", default=["mean"])
    parser.add_argument("--frozen", action="store_true", help="train only the readout")
    parser.add_argument("--rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    save_nodes()
    save_x(args.tasks)
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(job, t, n, g, s, args.epochs, args.rate, r, args.frozen) for s in range(args.seeds) for t in args.tasks
                for r in args.readouts for n in args.normalizations for g in args.signs]
        for future in as_completed(jobs):
            rows += future.result()
            pd.DataFrame(rows).to_csv(args.output, index=False)
            print(rows[-1], flush=True)
