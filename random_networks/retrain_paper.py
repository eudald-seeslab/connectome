"""The paper's model again, with the corrected eye: the connectome against random ones.

    EYE_CACHE=results/eye_scramble/cache_straight python random_networks/retrain_paper.py prepare
    EYE_CACHE=... python random_networks/retrain_paper.py run --output results/retrain/useful.csv --graphs 10
    EYE_CACHE=... python random_networks/retrain_paper.py run --output results/retrain/ensembles.csv --ensembles unconstrained conn_pruned binned_rewired --graphs 0 --bio-seeds 0 --device cuda --workers 3

Three passes, linear, AdamW with a one-cycle rate, batches of 8, 100 epochs, the images of
paper_2026-12. Every image is normalised on its own. Test accuracy at the end, without early stopping.

Graphs: the connectome; the ensembles of the paper (``new_data/connections_refined_random_*.csv``,
one graph of each and several training seeds); and random graphs with as many useful connections as the
connectome (``connectome/randomizers/useful_connections.py``, another graph for each seed).
Signs: ``neuron`` (that of its transmitter, gain in [0, 1]) or ``free`` (gain in [-1, 1], the paper's case).
Readout: ``mbon`` (the real connections of the Kenyon cells to the output neurons, not trained, the same in
all the graphs) or ``mean`` (of the Kenyon cells, the paper's case).
"""
import argparse
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch

from connectome.randomizers.useful_connections import randomize_useful_connections
from paths import PROJECT_ROOT
from random_networks import eye_scramble
from random_networks.compare_useful_random import BATCH, build_model, save_graph
from random_networks.eye_scramble_prepare import CACHE
from random_networks.eye_scramble_trained import SOURCE
from random_networks.fixed_weights import CACHE as LABELS
from random_networks.normalization import NODES

PASSES = 3
GRAPHS = os.path.join(PROJECT_ROOT, "results/retrain/cache")
ENSEMBLES = ("unconstrained", "conn_pruned", "binned_rewired", "binned", "neuron_binned")
MODES = ("degree", "uniform", "inputs", "inputs_by_type")
SPLITS = ("train", "validation", "test")


def load_labels(task, split):
    path = os.path.join(LABELS, f"y_{task}_{split}.npz")
    if os.path.exists(path):
        labels = np.load(path)
        return labels["y"], labels["equalized"]
    labels = np.load(os.path.join(PROJECT_ROOT, "results/useful_random", f"paper_2026-12_{task}", "cache/data.npz"))
    return labels[f"y_{split}"], labels[f"equalized_{split}"]


def prepare(tasks):
    """Activations of all the photoreceptors, and the useful part of the graphs of the paper."""
    eye_scramble.DEVICE = "cpu"
    eye = dict(np.load(os.path.join(CACHE, "eye.npz")))
    data = dict(np.load(os.path.join(SOURCE, "data.npz")))
    assert (eye["inputs"] == data["inputs"]).all()
    for task in tasks:
        for split in SPLITS:
            path = os.path.join(CACHE, f"x_{task}_{split}.npy")
            if os.path.exists(path):
                continue
            cells = np.load(os.path.join(CACHE, f"cells_{task}_{split}.npy"), mmap_mode="r")
            x = np.lib.format.open_memmap(path + ".part", "w+", np.float32, (len(cells), len(data["inputs"])))
            for i in range(0, len(cells), 500):
                x[i : i + 500] = eye_scramble.photoreceptors(cells[i : i + 500], eye, "real", 0, split).numpy()
            x.flush()
            os.rename(path + ".part", path)

    os.makedirs(GRAPHS, exist_ok=True)
    folder = os.path.join(PROJECT_ROOT, "new_data")
    neurons = pd.read_csv(os.path.join(folder, "classification.csv"), usecols=["root_id", "cell_type"])
    pairs = pd.read_csv(os.path.join(folder, "connections.csv"), usecols=["pre_root_id", "post_root_id"])
    neurons = neurons[neurons["root_id"].isin(np.unique(pairs.to_numpy()))]
    del pairs
    assert len(neurons) == data["num_nodes"]
    index = pd.Series(np.arange(len(neurons)), index=neurons["root_id"])
    types = neurons["cell_type"].to_numpy(str)[data["inputs"]]
    assert set(types) <= {"R1-6", "R7", "R8"}
    np.save(os.path.join(GRAPHS, "input_types.npy"), types)
    for name in ("biological", *ENSEMBLES):
        if os.path.exists(os.path.join(GRAPHS, f"graph_{name}.npz")):
            continue
        file = "connections_refined.csv" if name == "biological" else f"connections_refined_random_{name}.csv"
        table = pd.read_csv(os.path.join(folder, file), usecols=["pre_root_id", "post_root_id", "syn_count"])
        pre, post = index.reindex(table["pre_root_id"]).to_numpy(), index.reindex(table["post_root_id"]).to_numpy()
        ok = ~np.isnan(pre) & ~np.isnan(post)
        key = pre[ok].astype(np.int64) * len(index) + post[ok].astype(np.int64)
        count = table["syn_count"].to_numpy(np.float32)[ok]
        del table, pre, post, ok
        key, where = np.unique(key, return_inverse=True)
        count = np.bincount(where, count)
        key, count = key[count != 0], count[count != 0]
        save_graph(GRAPHS, name, key // len(index), key % len(index), count, data, PASSES)
    old, new = np.load(os.path.join(SOURCE, "graph_biological.npz")), np.load(os.path.join(GRAPHS, "graph_biological.npz"))
    order = lambda g: np.lexsort((g["dst"], g["src"]))
    a, b = order(old), order(new)
    assert (old["src"][a] == new["src"][b]).all() and (old["dst"][a] == new["dst"][b]).all()
    assert (old["count"][a] == np.abs(new["count"][b])).all(), "not the connectome of the other experiments"
    assert (np.sign(new["count"]) == np.load(NODES)["sign"][new["src"]]).all()


class Pass(torch.autograd.Function):
    """One pass, ``y = A x`` with *x* [neurons, images]: the same as in FastLinearModel, twice as fast on the GPU."""

    @staticmethod
    def forward(ctx, weights, x, layer):
        ctx.layer = layer
        ctx.save_for_backward(weights, x)
        return torch.sparse_csr_tensor(layer["row"], layer["src"], weights[layer["edge"]], layer["shape"], check_invariants=False) @ x

    @staticmethod
    def backward(ctx, gradient):
        (weights, x), layer = ctx.saved_tensors, ctx.layer
        of_edges = (gradient[layer["dst"]] * x[layer["src"]]).sum(1)
        of_weights = torch.zeros_like(weights).index_add_(0, layer["edge"], of_edges)
        of_x = None
        if ctx.needs_input_grad[1]:
            transposed = torch.sparse_csr_tensor(layer["t_row"], layer["t_dst"], weights[layer["t_edge"]], layer["shape"][::-1], check_invariants=False)
            of_x = transposed @ gradient
        return of_weights, of_x, None


def sparse_propagate(model):
    """``model.propagate`` with sparse matrices."""
    starts = lambda index, size: torch.cat([index.new_zeros(1), torch.bincount(index, minlength=size).cumsum(0)])
    layers = []
    for k in range(model.num_passes):
        edge, src, dst = (getattr(model, f"{name}_{k}") for name in ("edge", "src", "dst"))
        n_src, n_dst = model.layer_sizes[k], model.layer_sizes[k + 1]
        by_dst, by_src = (dst * n_src + src).argsort(), (src * n_dst + dst).argsort()
        layers.append(dict(edge=edge[by_dst], src=src[by_dst], dst=dst[by_dst], row=starts(dst, n_dst), shape=(n_dst, n_src),
                           t_edge=edge[by_src], t_dst=dst[by_src], t_row=starts(src, n_src)))

    def propagate(x):
        weights, x = model._effective_weights(), x.t().contiguous()
        for layer in layers:
            x = Pass.apply(weights, x, layer)
        return x.t()

    return propagate


def job(task, name, mode, graph_seed, seed, signs, readout, epochs, rate, device):
    torch.set_num_threads(1)
    start = time.time()
    data = dict(np.load(os.path.join(SOURCE, "data.npz")))
    graph = np.load(os.path.join(GRAPHS, f"graph_{name}.npz"))
    src, dst, count = graph["src"], graph["dst"], np.abs(graph["count"])
    if mode:
        src, dst, count = randomize_useful_connections(
            src, dst, count, int(data["num_nodes"]), data["inputs"], data["readout"], PASSES, mode, graph_seed,
            np.load(os.path.join(GRAPHS, "input_types.npy")) if mode == "inputs_by_type" else None)
    if signs == "neuron":  # a neuron keeps its transmitter when its connections change
        count = count * np.load(NODES)["sign"][src]
    model = build_model(src, dst, count.astype(np.float32), data, PASSES, seed, device)
    if signs == "neuron":
        model.edge_activation_func = torch.sigmoid
    propagate = model.propagate if device == "cpu" else sparse_propagate(model)
    columns = np.searchsorted(data["inputs"], model.input_nodes)
    x, y, equalized = {}, {}, {}
    for split in SPLITS:
        values = np.load(os.path.join(CACHE, f"x_{task}_{split}.npy"), mmap_mode="r")
        x[split] = torch.as_tensor(np.array(values[:, columns]), device=device)
        labels, equalized[split] = load_labels(task, split)
        y[split] = torch.as_tensor(labels, device=device)

    weights = torch.full((model.num_readout,), 1 / model.num_readout, device=device)
    if readout == "mbon":
        nodes = np.load(NODES)
        total, avoid = np.bincount(nodes["target"], nodes["synapses"]), nodes["avoid"]
        side = np.where(avoid, -total / total[avoid].sum(), total / total[~avoid].sum())
        share = 0.5 * nodes["synapses"] / total[nodes["target"]] * side[nodes["target"]]
        weights = torch.as_tensor(np.bincount(nodes["source"], share, model.num_readout), dtype=torch.float32, device=device)

    def forward(images):
        activity = propagate(images)
        activity = activity / activity.abs().mean(1, keepdim=True).clamp_min(1e-30)
        return model.final_fc((activity @ weights)[:, None])

    @torch.no_grad()
    def test(split):
        size = 500 if device == "cpu" else 50
        hit = torch.cat([forward(a).argmax(1) == b for a, b in zip(x[split].split(size), y[split].split(size))]).cpu().numpy()
        return hit.mean(), hit[equalized[split]].mean() if equalized[split].any() else np.nan

    n = len(y["train"])
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=rate, total_steps=n // BATCH * epochs)
    for epoch in range(epochs):
        hits = 0
        for rows in torch.randperm(n, generator=generator).to(device).split(BATCH):
            optimizer.zero_grad()
            output = forward(x["train"][rows])
            torch.nn.functional.cross_entropy(output, y["train"][rows]).backward()
            optimizer.step()
            scheduler.step()
            hits = hits + (output.argmax(1) == y["train"][rows]).sum()
    (overall, controlled), (validation, _) = test("test"), test("validation")
    return dict(task=task, graph=f"random_{mode}" if mode else name, graph_seed=graph_seed, seed=seed, signs=signs, readout=readout,
                rate=rate, epochs=epochs, useful=len(model.used_edges), train=float(hits) / n, validation=validation,
                test=overall, test_equalized=controlled, seconds=time.time() - start)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="Sparse CSR")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("prepare", "run"))
    parser.add_argument("--tasks", nargs="*", default=["shapes", "numerosity"])
    parser.add_argument("--signs", nargs="*", default=["neuron"])
    parser.add_argument("--readouts", nargs="*", default=["mbon", "mean"])
    parser.add_argument("--bio-seeds", type=int, default=10)
    parser.add_argument("--ensembles", nargs="*", default=[], choices=ENSEMBLES)
    parser.add_argument("--ensemble-seeds", type=int, default=3)
    parser.add_argument("--kinds", nargs="*", default=MODES)
    parser.add_argument("--graphs", type=int, default=10, help="random graphs of each kind")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--rate", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.what == "prepare":
        prepare([*args.tasks, "colours"])
        raise SystemExit
    # Seed by seed, so that a table half done already compares everything
    jobs = []
    for s in range(max(args.bio_seeds, args.ensemble_seeds, args.graphs)):
        graphs = [("biological", None, 0)] if s < args.bio_seeds else []
        graphs += [(e, None, 0) for e in args.ensembles if s < args.ensemble_seeds]
        graphs += [("biological", kind, s) for kind in args.kinds if s < args.graphs]
        jobs += [(t, *g, s, sign, r, args.epochs, args.rate, args.device)
                 for r in args.readouts for sign in args.signs for t in args.tasks for g in graphs]
    # What is already in the table is not done again, so that a run that was stopped goes on where it was
    rows = pd.read_csv(args.output).to_dict("records") if os.path.exists(args.output) else []
    done = {tuple(r[k] for k in ("task", "graph", "graph_seed", "seed", "signs", "readout")) for r in rows}
    jobs = [j for j in jobs if (j[0], f"random_{j[2]}" if j[2] else j[1], j[3], j[4], j[5], j[6]) not in done]
    print(len(rows), "done,", len(jobs), "to do", flush=True)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for future in as_completed([pool.submit(job, *j) for j in jobs]):
            rows.append(future.result())
            pd.DataFrame(rows).to_csv(args.output + ".part", index=False)
            os.replace(args.output + ".part", args.output)
            print(len(rows), rows[-1], flush=True)
