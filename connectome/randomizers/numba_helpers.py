import numpy as np

__all__ = ["euclidean_rows", "HAS_NUMBA"]

# ------------------------------------------------------------
# Fast Euclidean distance between corresponding rows of two
# (N,3) float32 arrays.  Falls back to NumPy if Numba missing.
# ------------------------------------------------------------

try:
    from numba import njit, prange  # type: ignore

    @njit(fastmath=True, nogil=True, parallel=True)
    def _euclid_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:  # pragma: no cover
        n = a.shape[0]
        out = np.empty(n, dtype=np.float32)
        for i in prange(n):
            dx = a[i, 0] - b[i, 0]
            dy = a[i, 1] - b[i, 1]
            dz = a[i, 2] - b[i, 2]
            out[i] = (dx * dx + dy * dy + dz * dz) ** 0.5
        return out

    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _euclid_rows = None  # type: ignore
    HAS_NUMBA = False


def euclidean_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise Euclidean distance of two equal-length (N,3) arrays."""
    if HAS_NUMBA:
        return _euclid_rows(a.astype(np.float32), b.astype(np.float32))
    return np.linalg.norm(a - b, axis=1).astype(np.float32)


# ------------------------------------------------------------
# Enumeration of all the ordered pairs of points by distance bin.
# Without Numba these run as plain Python: only for tiny inputs.
# ------------------------------------------------------------

if not HAS_NUMBA:  # pragma: no cover
    prange = range

    def njit(**_):
        return lambda function: function


@njit(nogil=True)
def _pair_bin(coords, squared_edges, table, scale, i, j):
    """Distance bin of the pair, or -1 if it is out of range.

    ``table[int(distance * scale)]`` is the bin where the search starts.
    """
    dx = coords[i, 0] - coords[j, 0]
    dy = coords[i, 1] - coords[j, 1]
    dz = coords[i, 2] - coords[j, 2]
    d = dx * dx + dy * dy + dz * dz
    last = squared_edges.size - 1
    if i == j or d < squared_edges[0] or d > squared_edges[last]:
        return -1
    b = table[int(d**0.5 * scale)]
    while b < last - 1 and d >= squared_edges[b + 1]:
        b += 1
    return b


@njit(nogil=True, parallel=True)
def _count_pairs(coords, squared_edges, table, scale):
    n = coords.shape[0]
    counts = np.zeros((n, squared_edges.size - 1), dtype=np.int64)
    for i in prange(n):
        for j in range(n):
            b = _pair_bin(coords, squared_edges, table, scale, i, j)
            if b >= 0:
                counts[i, b] += 1
    return counts


@njit(nogil=True, parallel=True)
def _find_pairs(coords, squared_edges, table, scale, starts, bins, ranks):
    n = coords.shape[0]
    num_bins = squared_edges.size - 1
    found = np.full(bins.size, -1, dtype=np.int64)
    for i in prange(n):
        if starts[i] == starts[i + 1]:
            continue
        # Next wanted entry of each bin, and number of pairs of the bin seen so far
        wanted = np.full(num_bins, -1, dtype=np.int64)
        for k in range(starts[i + 1] - 1, starts[i] - 1, -1):
            wanted[bins[k]] = k
        seen = np.zeros(num_bins, dtype=np.int64)
        for j in range(n):
            b = _pair_bin(coords, squared_edges, table, scale, i, j)
            if b < 0:
                continue
            k = wanted[b]
            if k >= 0 and ranks[k] == seen[b]:
                found[k] = j
                k += 1
                wanted[b] = k if k < starts[i + 1] and bins[k] == b else -1
            seen[b] += 1
    return found


def _bin_table(edges: np.ndarray, size: int = 16384) -> tuple[np.ndarray, np.ndarray, float]:
    squared = edges.astype(np.float64) ** 2
    # Lengths are float32: do not lose the extreme ones to rounding
    squared[0] *= 1 - 1e-6
    squared[-1] *= 1 + 1e-6
    scale = (size - 2) / squared[-1] ** 0.5
    starts = np.maximum(np.arange(size) - 1, 0) / scale
    table = np.searchsorted(squared, starts**2, side="right") - 1
    return squared, np.clip(table, 0, len(edges) - 2), scale


def count_pairs_per_bin(coords: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """``[N, bins]``: how many other points lie at a distance in each bin of each point."""
    return _count_pairs(coords.astype(np.float64), *_bin_table(edges))


def find_pairs(
    coords: np.ndarray, edges: np.ndarray, starts: np.ndarray, bins: np.ndarray, ranks: np.ndarray
) -> np.ndarray:
    """Second point of each wanted pair.

    The entries ``starts[i]:starts[i + 1]`` belong to point ``i``, sorted by bin and
    rank: each asks for the ``ranks[k]``-th point, by index, at a distance in ``bins[k]``.
    """
    return _find_pairs(coords.astype(np.float64), *_bin_table(edges), starts, bins, ranks)
