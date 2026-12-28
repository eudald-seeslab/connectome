"""Mean colour of every Voronoi cell in every image, also with the image flipped.

    python random_networks/eye_scramble_prepare.py <task> <split>    # colours|shapes|numerosity
    python random_networks/eye_scramble_prepare.py eye               # cell and channel of each photoreceptor

Writes ``cells_<task>_<split>.npy`` [images, orientations, cells, rgb] to results/eye_scramble/cache.
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

from paths import PROJECT_ROOT
from random_networks.fixed_weights import CACHE as OLD

# EYE_CACHE: another folder, for another version of the eye
CACHE = os.environ.get("EYE_CACHE", os.path.join(PROJECT_ROOT, "results", "eye_scramble", "cache"))
ORIENTATIONS = ("real", "flip_lr", "flip_ud", "turn_180")


def eye():
    from configs import config
    from trainyourfly.data.data_processing import DataProcessor

    config.randomization_strategy = None
    config.filtered_fraction = None
    processor = DataProcessor(config)
    mapper = processor.neuron_mapper
    inputs = mapper._valid_neuron_idx
    np.savez(
        os.path.join(CACHE, "eye.npz"), inputs=inputs.cpu().numpy(),
        cell=mapper._cell_idx_t[inputs].cpu().numpy(), channel=mapper._ch_idx_t[inputs].cpu().numpy(),
        centres=processor.voronoi_cells.centers, pixels=processor.pixel_counts_torch.cpu().numpy(),
        index_map=processor.voronoi_indices.reshape(512, 512),
    )


def cells(task, split):
    from trainyourfly.utils.utils import get_image_paths

    paths = sorted(get_image_paths(os.path.join(PROJECT_ROOT, "images", "paper_2026-12", task, split)))
    index = np.load(os.path.join(CACHE, "eye.npz"))["index_map"]
    n = int(index.max()) + 1
    # Flipping the cells over the image is the same as flipping the image under the eye
    maps = [index, index[:, ::-1], index[::-1], index[::-1, ::-1]]
    maps = [torch.as_tensor(m.reshape(-1).copy(), device="cuda") for m in maps]
    counts = torch.bincount(maps[0], minlength=n).float()[:, None]
    path = os.path.join(CACHE, f"cells_{task}_{split}.npy")
    result = np.lib.format.open_memmap(path + ".part", "w+", np.float32, (len(paths), len(maps), n, 3))

    def load(path):
        image = np.asarray(Image.open(path).convert("RGB"))
        assert image.shape == (512, 512, 3)
        return image

    # Small blocks: all the images of a split at once take 8 GB of memory
    with ThreadPoolExecutor(8) as pool:
        for i in range(0, len(paths), 50):
            block = np.stack(list(pool.map(load, paths[i : i + 50])))
            flat = torch.from_numpy(block).to("cuda").reshape(len(block), -1, 3).float() / 255
            for j, m in enumerate(maps):
                sums = torch.zeros(len(block), n, 3, device="cuda").index_add_(1, m, flat)
                result[i : i + 50, j] = (sums / counts).cpu().numpy()

    if "EYE_CACHE" in os.environ:  # there are no activations of this eye to compare with
        result.flush()
        os.rename(path + ".part", path)
        return

    # The unflipped cells must reproduce the photoreceptor activations of the eye model
    e = np.load(os.path.join(CACHE, "eye.npz"))
    channels = np.concatenate([result[:200, 0], result[:200, 0].mean(-1, keepdims=True)], -1)
    old = np.load(os.path.join(OLD, f"x_{task}_{split}.npy"), mmap_mode="r")[:200]
    print(task, split, "largest difference with the eye model:", abs(channels[:, e["cell"], e["channel"]] - old).max())
    result.flush()
    os.rename(path + ".part", path)


if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    eye() if sys.argv[1] == "eye" else cells(*sys.argv[1:3])
