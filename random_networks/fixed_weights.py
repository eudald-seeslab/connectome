"""Fixed connectome weights: only a linear readout is trained (reservoir computing).

Shared functions. The connectome maps the photoreceptors to the readout neurons with the
measured synapse counts, and a ridge classifier is fitted on the activity of those neurons.
The penalty is chosen with the validation images; the test images are used once.
"""
import os

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix

from paths import PROJECT_ROOT

CACHE = os.path.join(PROJECT_ROOT, "results", "fixed_weights", "cache")
# Activations of the corrected eye. FIXED_WEIGHTS_EYE=<CACHE> gives those of the eye of the paper
EYE = os.environ.get("FIXED_WEIGHTS_EYE", CACHE + "_corrected")
TASKS = ("colours", "shapes", "numerosity")
SPLITS = ("train", "validation", "test")
READOUT = ("KCapbp-m", "KCapbp-ap1", "KCapbp-ap2")
PHOTORECEPTORS = ("R1-6", "R7", "R8")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_graph():
    graph = dict(np.load(os.path.join(CACHE, "graph.npz")))
    data = np.load(os.path.join(PROJECT_ROOT, "results/useful_random/paper_2026-12_shapes/cache/data.npz"))
    graph["inputs"] = data["inputs"]
    graph["readout"] = np.flatnonzero(np.isin(graph["cell_type"], READOUT))
    assert np.array_equal(graph["readout"], data["readout"])
    return graph


def neuron_signs(graph):
    """One sign per neuron: its main transmitter, and inhibition for the photoreceptors.

    Photoreceptors release histamine, which FlyWire's predictions do not include: they
    label them as cholinergic, glutamatergic or gabaergic, almost at random.
    """
    sign = np.where(np.isin(graph["top_nt"], ["gaba", "glutamate"]), -1.0, 1.0)
    sign[np.isin(graph["cell_type"], PHOTORECEPTORS)] = -1.0
    return sign


def known_signs(graph):
    """As ``neuron_signs``, but the transmitter in ``known_nt`` prevails over the predicted one.

    Only for neurons with a known fast transmitter; those that list both an excitatory and an
    inhibitory one, or neither, keep the sign of ``neuron_signs``.
    """
    path = os.path.join(PROJECT_ROOT, "new_data", "neuron_annotations.tsv")
    known = pd.read_csv(path, sep="\t", usecols=["root_id", "known_nt"]).drop_duplicates("root_id")
    known = known.set_index("root_id")["known_nt"].reindex(graph["root_id"]).fillna("").str.lower()
    excites = known.str.contains("acetylcholine").to_numpy()
    inhibits = known.str.contains("gaba|glutamate|histamine").to_numpy()
    sign = neuron_signs(graph)
    sign[excites & ~inhibits] = 1.0
    sign[inhibits & ~excites] = -1.0
    return sign


def edge_weights(graph, signs):
    """*signs*: ``none``, ``connection`` (connections_refined.csv, as before), ``neuron`` or ``known``."""
    if signs == "none":
        return graph["count"].astype(np.float64)
    if signs == "connection":
        return graph["count_signed"].astype(np.float64)
    return graph["count"] * (known_signs if signs == "known" else neuron_signs)(graph)[graph["src"]]


def load_images(task, device=DEVICE, dtype=torch.float64):
    x, y, equalized = {}, {}, {}
    old = os.path.join(PROJECT_ROOT, "results/useful_random", f"paper_2026-12_{task}", "cache/data.npz")
    for split in SPLITS:
        x[split] = torch.as_tensor(np.load(os.path.join(EYE, f"x_{task}_{split}.npy")), device=device, dtype=dtype)
        path = os.path.join(CACHE, f"y_{task}_{split}.npz")
        if os.path.exists(path):
            labels = np.load(path)
            y[split], equalized[split] = labels["y"], labels["equalized"]
        else:
            labels = np.load(old)
            y[split], equalized[split] = labels[f"y_{split}"], labels[f"equalized_{split}"]
    return x, y, equalized


def linear_map(graph, weights, passes, outputs, src=None, dst=None):
    """Matrices ``[n_inputs, n_outputs]`` of the linear network after each number of passes."""
    src = graph["src"] if src is None else src
    dst = graph["dst"] if dst is None else dst
    n = len(graph["root_id"])
    matrix = csr_matrix((weights, (src, dst)), shape=(n, n))
    v = np.zeros((n, len(outputs)))
    v[outputs, np.arange(len(outputs))] = 1
    maps = {}
    for k in range(1, max(passes) + 1):
        v = matrix @ v
        v /= np.abs(v).max() or 1  # only the scale of the whole population changes
        if k in passes:
            maps[k] = v[graph["inputs"]].copy()
    return maps


def ridge(features, y, equalized=None, penalties=np.logspace(-14, 2, 33), noise=0.0, seed=0):
    """Accuracy of a ridge classifier on standardised features ``{split: [n, p]}``.

    *noise*: Gaussian noise added to every feature, in standard deviations across images.
    Without it, the readout can use differences far too small for any neuron to transmit.
    """
    train = features["train"]
    mean, std = train.mean(0), train.std(0)
    alive = std > 1e-9 * (mean.abs() + std.max())
    if not alive.any():
        return {"test": 0.5, "features": 0}
    z = {s: ((f - mean) / std)[:, alive] for s, f in features.items()}
    if noise:
        generator = torch.Generator(train.device).manual_seed(seed)
        z = {s: f + noise * torch.randn(f.shape, generator=generator, device=f.device, dtype=f.dtype)
             for s, f in z.items()}
    target = torch.as_tensor(y["train"], device=train.device, dtype=train.dtype) * 2 - 1
    offset = target.mean()
    values, vectors = torch.linalg.eigh(z["train"].T @ z["train"] / len(target))
    right = vectors.T @ (z["train"].T @ (target - offset)) / len(target)
    scale = values.max()
    grid = torch.as_tensor(penalties, device=train.device, dtype=train.dtype) * scale
    w = vectors @ (right[:, None] / (values.clamp_min(0)[:, None] + grid))

    def hits(split):
        truth = torch.as_tensor(y[split], device=train.device)[:, None]
        return ((z[split] @ w + offset > 0).long() == truth).double()

    best = int(hits("validation").mean(0).argmax())
    test = hits("test")[:, best]
    p = values.clamp_min(0) / values.clamp_min(0).sum()
    result = {
        "train": hits("train")[:, best].mean().item(), "validation": hits("validation")[:, best].mean().item(),
        "test": test.mean().item(), "penalty": float(penalties[best]), "features": int(alive.sum()),
        "dimension": (1 / (p**2).sum()).item(),
    }
    if equalized is not None and equalized["test"].any():
        result["test_equalized"] = test[torch.as_tensor(equalized["test"], device=test.device)].mean().item()
    return result


def torch_graph(src, dst, weights, n, normalise):
    """``W[post, pre]`` as a CSR tensor. *normalise* divides by the synapses each neuron receives."""
    matrix = csr_matrix((weights.astype(np.float32), (dst, src)), shape=(n, n))
    if normalise:
        total = np.asarray(abs(matrix).sum(1)).ravel()
        matrix.data /= np.repeat(np.maximum(total, 1), np.diff(matrix.indptr))
    return torch.sparse_csr_tensor(
        torch.as_tensor(matrix.indptr, dtype=torch.int32), torch.as_tensor(matrix.indices, dtype=torch.int32),
        torch.as_tensor(matrix.data, dtype=torch.float32), size=(n, n), device=DEVICE,
    )


@torch.no_grad()
def simulate(matrix, x, inputs, outputs, passes, activation="linear", held=False, gain=1.0, batch=500):
    """Activity of *outputs* after 1..*passes* steps: ``[n_images, passes, n_outputs]`` (float32).

    After each step the activity of each image is divided by its mean absolute value, and
    the activation function is applied. With *held*, the image stays on during all the steps.
    """
    inputs = torch.as_tensor(inputs, device=DEVICE)
    outputs = torch.as_tensor(outputs, device=DEVICE)
    result = torch.empty(len(x), passes, len(outputs), dtype=torch.float32, device="cpu")
    for start in range(0, len(x), batch):
        image = x[start : start + batch].T.float()
        state = torch.zeros(matrix.shape[0], image.shape[1], device=DEVICE)
        state[inputs] = image
        for k in range(passes):
            state = matrix @ state
            if activation != "linear":
                state = state * gain / state.abs().mean(0, keepdim=True).clamp_min(1e-30)
                # Activity is a change from the resting rate: it can go down, but only to silence
                state = state.clamp_min(-1) if activation == "rectified" else torch.tanh(state)
            if held:
                state[inputs] += image
            result[start : start + batch, k] = state[outputs].T.cpu()
    return result
