"""Photoreceptor activations with the corrected eye (28 December 2026), from its Voronoi cells.

    python random_networks/fixed_weights_corrected_eye.py

Reads results/eye_scramble/cache_corrected (eye_scramble_prepare.py) and writes
results/fixed_weights/cache_corrected/x_<task>_<split>.npy.
"""
import os

import numpy as np

from paths import PROJECT_ROOT
from random_networks.fixed_weights import EYE, SPLITS, TASKS, load_graph

SOURCE = os.path.join(PROJECT_ROOT, "results", "eye_scramble", "cache_corrected")

if __name__ == "__main__":
    os.makedirs(EYE, exist_ok=True)
    eye = np.load(os.path.join(SOURCE, "eye.npz"))
    assert np.array_equal(eye["inputs"], load_graph()["inputs"])
    for task in TASKS:
        for split in SPLITS:
            cells = np.load(os.path.join(SOURCE, f"cells_{task}_{split}.npy"), mmap_mode="r")
            rgb = np.array(cells[:, 0])
            channels = np.concatenate([rgb, rgb.mean(-1, keepdims=True)], -1)
            x = channels[:, eye["cell"], eye["channel"]]
            assert x.shape == (10000, len(eye["inputs"])) and np.isfinite(x).all()
            np.save(os.path.join(EYE, f"x_{task}_{split}.npy"), x)
            print(task, split, x.mean())
