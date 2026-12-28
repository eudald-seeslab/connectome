"""Photoreceptor activations of the images, for the fixed-weights experiments.

    python random_networks/fixed_weights_prepare.py <task> <split>    # one part
    python random_networks/fixed_weights_prepare.py graph             # signs, types, positions

Writes to results/fixed_weights/cache. Nodes have the same order as in the synaptic matrix.
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

from paths import PROJECT_ROOT

CACHE = os.path.join(PROJECT_ROOT, "results", "fixed_weights", "cache")


def images(task, split):
    from configs import config
    from trainyourfly.data.data_processing import DataProcessor
    from trainyourfly.connectome_models.fast_linear import cache_activations
    from trainyourfly.utils.utils import get_image_paths

    folder = os.path.join(PROJECT_ROOT, "images", "paper_2026-12", task)
    config.CLASSES = sorted(os.listdir(os.path.join(folder, "train")))
    config.randomization_strategy = None
    config.filtered_fraction = None
    processor = DataProcessor(config)
    inputs = processor.neuron_mapper._valid_neuron_idx.cpu().numpy()
    paths = sorted(get_image_paths(os.path.join(folder, split)))
    x, y = cache_activations(processor, paths, inputs)
    np.save(os.path.join(CACHE, f"x_{task}_{split}.npy"), x.cpu().numpy())
    np.savez(os.path.join(CACHE, f"y_{task}_{split}.npz"), y=y.cpu().numpy(),
             equalized=np.array(["equalized" in p for p in paths]), paths=np.array(paths))


def graph():
    folder = os.path.join(PROJECT_ROOT, "new_data")
    pairs = pd.read_csv(os.path.join(folder, "connections.csv"))
    pairs = pairs.groupby(["pre_root_id", "post_root_id"], as_index=False)["syn_count"].sum()
    signed = pd.read_csv(os.path.join(folder, "connections_refined.csv"))
    signed = pairs.merge(signed, on=["pre_root_id", "post_root_id"], suffixes=("", "_signed"), validate="1:1")
    assert len(signed) == len(pairs)
    neurons = pd.read_csv(os.path.join(folder, "classification.csv"))
    # Same filter and order as GraphBuilder
    connected = np.unique(pairs[["pre_root_id", "post_root_id"]].to_numpy())
    neurons = neurons[neurons["root_id"].isin(connected)].reset_index(drop=True)
    index = pd.Series(neurons.index, index=neurons["root_id"])
    pre, post = index.reindex(signed["pre_root_id"]), index.reindex(signed["post_root_id"])
    known = pre.notna().to_numpy() & post.notna().to_numpy()
    notes = pd.read_csv(os.path.join(folder, "neuron_annotations.tsv"), sep="\t", low_memory=False)
    notes = notes.drop_duplicates("root_id").set_index("root_id").reindex(neurons["root_id"])
    # Positions are in voxels of 4 x 4 x 40 nm
    position = notes[["pos_x", "pos_y", "pos_z"]].to_numpy(float) * [4, 4, 40]
    np.savez(
        os.path.join(CACHE, "graph.npz"),
        root_id=neurons["root_id"].to_numpy(), src=pre[known].to_numpy(np.int32), dst=post[known].to_numpy(np.int32),
        count=signed["syn_count"].to_numpy(np.float32)[known],
        count_signed=signed["syn_count_signed"].to_numpy(np.float32)[known],
        cell_type=neurons["cell_type"].fillna("Unknown").to_numpy(str), side=neurons["side"].fillna("Unknown").to_numpy(str),
        super_class=notes["super_class"].fillna("Unknown").to_numpy(str),
        top_nt=notes["top_nt"].fillna("Unknown").to_numpy(str), position=position,
    )


if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    graph() if sys.argv[1] == "graph" else images(*sys.argv[1:3])
