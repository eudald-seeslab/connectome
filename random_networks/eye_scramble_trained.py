"""The linear model of the paper, with its connections trained, with the eye scrambled.

    python random_networks/eye_scramble_trained.py --workers 6 --output results/eye_scramble/trained.csv

Same protocol as compare_useful_random.py (3 passes, AdamW, one-cycle, batches of 8), for each eye.
"""
import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np
import pandas as pd

from random_networks.eye_scramble_prepare import CACHE
from random_networks.fixed_weights import load_images
from paths import PROJECT_ROOT

SOURCE = os.path.join(PROJECT_ROOT, "results/useful_random/paper_2026-12_shapes/cache")


def prepare(folder, task, kind, seed):
    """Folder with the files that compare_useful_random.run needs."""
    import torch
    from random_networks import eye_scramble

    eye_scramble.DEVICE = "cpu"
    os.makedirs(folder, exist_ok=True)
    eye = dict(np.load(os.path.join(CACHE, "eye.npz")))
    data = dict(np.load(os.path.join(SOURCE, "data.npz")))
    _, y, equalized = load_images(task, device="cpu", dtype=torch.float32)
    for split in ("train", "test"):
        cells = np.load(os.path.join(CACHE, f"cells_{task}_{split}.npy"), mmap_mode="r")
        x = np.lib.format.open_memmap(
            os.path.join(folder, f"x_{split}.npy"), "w+", np.float32, (len(cells), len(eye["cell"]))
        )
        for i in range(0, len(cells), 500):  # in blocks, to use little memory
            # Only per_image needs a new seed in each block: the others must scramble them all alike
            block_seed = seed + 1000 * i if kind == "per_image" else seed
            x[i : i + 500] = eye_scramble.photoreceptors(cells[i : i + 500], eye, kind, block_seed, split).numpy()
        x.flush()
        data[f"y_{split}"], data[f"equalized_{split}"] = y[split], equalized[split]
    np.savez(os.path.join(folder, "data.npz"), **data)
    shutil.copy(os.path.join(SOURCE, "graph_biological.npz"), folder)


def job(task, kind, seed, epochs):
    import torch
    from random_networks.compare_useful_random import run

    torch.set_num_threads(1)
    folder = os.path.join(CACHE, f"trained_{task}_{kind}_{seed}")
    prepare(folder, task, kind, seed)
    result = run(folder, "biological", None, 0, seed, 3, epochs, "cpu")
    shutil.rmtree(folder)  # made above, 400 MB
    return {"task": task, "kind": kind} | result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    assert not os.path.exists(args.output), "choose another output"
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(job, t, k, s, args.epochs) for s in range(args.seeds)
                for t in ("colours", "shapes", "numerosity") for k in ("real", "scramble", "per_image")]
        for future in as_completed(jobs):
            rows.append(future.result())
            pd.DataFrame(rows).to_csv(args.output, index=False)
            print(len(rows), rows[-1], flush=True)
