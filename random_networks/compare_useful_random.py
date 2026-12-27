"""Compare the biological connectome with random ones that have as many useful connections.

    python random_networks/compare_useful_random.py --images paper_2026-12/numerosity

A connection is useful if it can carry signal from the photoreceptors to the readout
neurons in ``NUM_CONNECTOME_PASSES`` steps (see connectome/randomizers/useful_connections.py).
Trains many graphs and seeds with the protocol of the paper: AdamW, one-cycle learning
rate, batches of 8, up to 100 epochs. Each run goes through all the epochs and records the
test accuracy twice: where the early stopping of the paper (two epochs without a lower
training loss, or 99% training accuracy) would have stopped it, and at the end.

Graphs of ``new_data/connections_random_<strategy>.csv`` can be added with ``--strategies``;
they are trained on the GPU, one after the other, because they have many more connections.
"""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy.sparse import coo_matrix

from connectome.randomizers.useful_connections import MODES, randomize_useful_connections
from paths import PROJECT_ROOT
from trainyourfly.connectome_models.fast_linear import (
    FastLinearModel,
    active_edges,
    cache_activations,
)
from trainyourfly.connectome_models.graph_models_helpers import EarlyStopping
from trainyourfly.utils.utils import get_image_paths

SPLITS = ("train", "test")
LEARNING_RATE = 3e-4
BATCH = 8


def prepare(images, strategies, cache, passes):
    """Save the activations of the images and the useful part of the graphs in *cache*."""
    from configs import config
    from trainyourfly.data.data_processing import DataProcessor

    folder = os.path.join(PROJECT_ROOT, "images", images)
    config.CLASSES = sorted(os.listdir(os.path.join(folder, "train")))
    config.randomization_strategy = None
    config.filtered_fraction = None
    config.NUM_CONNECTOME_PASSES = passes
    processor = DataProcessor(config)
    inputs = processor.neuron_mapper._valid_neuron_idx.cpu().numpy()
    readout = np.flatnonzero(processor.graph_builder.decision_making_vector.cpu().numpy())
    matrix = processor.graph_builder.synaptic_matrix

    arrays = {"inputs": inputs, "readout": readout, "num_nodes": matrix.shape[0]}
    for split in SPLITS:
        paths = sorted(get_image_paths(os.path.join(folder, split)))
        x, y = cache_activations(processor, paths, inputs)
        np.save(os.path.join(cache, f"x_{split}.npy"), x.cpu().numpy())
        arrays[f"y_{split}"] = y.cpu().numpy()
        arrays[f"equalized_{split}"] = np.array(["equalized" in p for p in paths])

    index = pd.Series(
        processor.root_ids["index_id"].to_numpy(), index=processor.root_ids["root_id"].astype(np.int64)
    )
    save_graph(cache, "biological", matrix.row, matrix.col, matrix.data, arrays, passes)
    for strategy in strategies:
        table = pd.read_csv(os.path.join(PROJECT_ROOT, "new_data", f"connections_random_{strategy}.csv"))
        table = table.groupby(["pre_root_id", "post_root_id"], as_index=False)["syn_count"].sum()
        table = table[(table["syn_count"] != 0)]
        pre, post = index.reindex(table["pre_root_id"]), index.reindex(table["post_root_id"])
        known = pre.notna().to_numpy() & post.notna().to_numpy()
        save_graph(
            cache, strategy, pre[known].to_numpy(int), post[known].to_numpy(int),
            table["syn_count"].to_numpy()[known], arrays, passes,
        )
    np.savez(os.path.join(cache, "data.npz"), **arrays)


def save_graph(cache, name, src, dst, count, arrays, passes):
    layers = active_edges(src, dst, arrays["num_nodes"], arrays["inputs"], arrays["readout"], passes)
    useful = np.unique(np.concatenate(layers))
    print(f"{name}: {len(useful):,} useful connections of {len(src):,}", flush=True)
    np.savez(
        os.path.join(cache, f"graph_{name}.npz"),
        src=src[useful], dst=dst[useful], count=count[useful],
    )


def save_input_types(cache):
    """Save the cell type of each photoreceptor, for the graphs that need it."""
    data = np.load(os.path.join(cache, "data.npz"))
    folder = os.path.join(PROJECT_ROOT, "new_data")
    neurons = pd.read_csv(os.path.join(folder, "classification.csv"), usecols=["root_id", "cell_type"])
    pairs = pd.read_csv(
        os.path.join(folder, "connections.csv"), usecols=["pre_root_id", "post_root_id"]
    )
    # Same neurons and order as in the synaptic matrix
    connected = neurons["root_id"].isin(np.unique(pairs.to_numpy()))
    types = neurons.loc[connected, "cell_type"].fillna("Unknown").to_numpy(dtype=str)
    assert len(types) == data["num_nodes"], "the neurons are not those of the graph"
    types = types[data["inputs"]]
    assert set(types) <= {"R1-6", "R7", "R8"}, "some inputs are not photoreceptors"
    np.save(os.path.join(cache, "input_types.npy"), types)


def build_model(src, dst, count, data, passes, seed, device):
    """FastLinearModel with the useful connections only: the others have no effect."""
    n = int(data["num_nodes"])
    readout = torch.zeros(n, dtype=torch.long)
    readout[torch.as_tensor(data["readout"])] = 1
    processor = SimpleNamespace(
        graph_builder=SimpleNamespace(
            synaptic_matrix=coo_matrix((count, (src, dst)), shape=(n, n)),
            decision_making_vector=readout,
        ),
        neuron_mapper=SimpleNamespace(_valid_neuron_idx=torch.as_tensor(data["inputs"])),
        num_classes=2,
    )
    config = SimpleNamespace(
        NUM_CONNECTOME_PASSES=passes, train_edges=True, train_neurons=False, neuron_dropout=0,
        decision_dropout=0, final_layer="mean", synaptic_limit=True, refined_synaptic_data=False,
        num_decision_making_neurons=None, dtype=torch.float32, DEVICE=torch.device(device),
    )
    torch.manual_seed(seed)
    return FastLinearModel(processor, config).to(device)


def run(cache, name, mode, graph_seed, seed, passes, epochs, device):
    start = time.time()
    if device == "cpu":
        torch.set_num_threads(1)
    data = dict(np.load(os.path.join(cache, "data.npz")))
    graph = np.load(os.path.join(cache, f"graph_{name}.npz"))
    src, dst, count = graph["src"], graph["dst"], graph["count"]
    if mode is not None:
        types = None
        if mode == "inputs_by_type":
            types = np.load(os.path.join(cache, "input_types.npy"))
        src, dst, count = randomize_useful_connections(
            src, dst, count, int(data["num_nodes"]), data["inputs"], data["readout"],
            passes, mode, graph_seed, types,
        )
    model = build_model(src, dst, count, data, passes, seed, device)

    columns = np.searchsorted(data["inputs"], model.input_nodes)
    x, y = {}, {}
    for split in SPLITS:
        values = np.load(os.path.join(cache, f"x_{split}.npy"), mmap_mode="r")
        x[split] = torch.as_tensor(np.array(values[:, columns]), device=device)
        y[split] = torch.as_tensor(data[f"y_{split}"], device=device)
    equalized = data["equalized_test"]

    generator = torch.Generator().manual_seed(seed)
    steps = len(y["train"]) // BATCH
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LEARNING_RATE, total_steps=steps * epochs
    )
    stopping = EarlyStopping(patience=2, target_accuracy=0.99)

    # Batches of the test images in a fixed random order: the model normalises by batch
    test_order = torch.randperm(len(y["test"]), generator=torch.Generator().manual_seed(0))

    @torch.no_grad()
    def test():
        correct = np.zeros(len(test_order), dtype=bool)
        used = len(test_order) // BATCH * BATCH
        for rows in test_order[:used].split(BATCH):
            hit = model(x["test"][rows.to(device)]).argmax(1) == y["test"][rows.to(device)]
            correct[rows.numpy()] = hit.cpu().numpy()
        seen = np.zeros(len(test_order), dtype=bool)
        seen[test_order[:used].numpy()] = True
        controlled = seen & equalized
        return correct[seen].mean(), correct[controlled].mean() if controlled.any() else np.nan

    result = {
        "graph": name if mode is None else f"random_{mode}",
        "graph_seed": graph_seed, "seed": seed, "useful": len(model.used_edges),
    }
    for epoch in range(epochs):
        losses, hits = [], []
        order = torch.randperm(len(y["train"]), generator=generator)[: steps * BATCH].to(device)
        for rows in order.split(BATCH):
            optimizer.zero_grad()
            output = model(x["train"][rows])
            loss = torch.nn.functional.cross_entropy(output, y["train"][rows])
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.detach())
            hits.append((output.argmax(1) == y["train"][rows]).sum())
        loss, accuracy = torch.stack(losses).mean().item(), torch.stack(hits).sum().item() / len(order)
        if "stop_epoch" not in result and (stopping.should_stop(loss, accuracy) or epoch == epochs - 1):
            overall, controlled = test()
            result |= {"stop_epoch": epoch + 1, "stop_train": accuracy, "stop_test": overall,
                       "stop_test_equalized": controlled}
    overall, controlled = test()
    return result | {
        "end_loss": loss, "end_train": accuracy, "end_test": overall,
        "end_test_equalized": controlled, "seconds": time.time() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", required=True, help="folder inside images/")
    parser.add_argument("--kinds", nargs="*", default=list(MODES), choices=MODES, help="random graphs")
    parser.add_argument("--graphs", type=int, default=20, help="number of graphs of each kind")
    parser.add_argument("--seeds", type=int, default=2, help="training seeds of each random graph")
    parser.add_argument("--bio-seeds", type=int, default=20, help="training seeds of the biological graph")
    parser.add_argument("--strategies", nargs="*", default=[], help="graphs of new_data to add")
    parser.add_argument("--strategy-seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", default=None, help="folder for the results and the cache")
    parser.add_argument("--name", default="results", help="name of the table, which must be new")
    args = parser.parse_args()

    output = args.output or os.path.join(
        PROJECT_ROOT, "results", "useful_random", args.images.replace("/", "_")
    )
    cache = os.path.join(output, "cache")
    path = os.path.join(output, f"{args.name}.csv")
    if os.path.exists(path):
        parser.error(f"{path} already exists: choose another --name")
    os.makedirs(cache, exist_ok=True)
    missing = [s for s in ["biological", *args.strategies]
               if not os.path.exists(os.path.join(cache, f"graph_{s}.npz"))]
    if missing or not os.path.exists(os.path.join(cache, "data.npz")):
        prepare(args.images, args.strategies, cache, args.passes)

    if "inputs_by_type" in args.kinds and not os.path.exists(os.path.join(cache, "input_types.npy")):
        save_input_types(cache)

    common = (args.passes, args.epochs)
    jobs = [(cache, "biological", None, 0, s, *common, "cpu") for s in range(args.bio_seeds)]
    jobs += [
        (cache, "biological", mode, g, 1000 * g + s, *common, "cpu")
        for g in range(args.graphs) for mode in args.kinds for s in range(args.seeds)
    ]
    rows = []

    def record(row):
        rows.append(row)
        pd.DataFrame(rows).to_csv(path, index=False)
        print(len(rows), row, flush=True)

    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for future in as_completed([pool.submit(run, *job) for job in jobs]):
            record(future.result())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for strategy in args.strategies:
        for seed in range(args.strategy_seeds):
            record(run(cache, strategy, None, 0, seed, *common, device))

    table = pd.DataFrame(rows)
    # One value per graph: seeds of the same graph are not independent samples of the ensemble
    metrics = ["useful", "stop_epoch", "stop_test", "stop_test_equalized", "end_test", "end_test_equalized"]
    unit = table["graph_seed"].where(table["graph"].str.startswith("random_"), table["seed"])
    per_graph = table.assign(unit=unit).groupby(["graph", "unit"])[metrics].mean()
    print(per_graph.groupby("graph").agg(["mean", "std", "count"]).T.to_string())


if __name__ == "__main__":
    main()
