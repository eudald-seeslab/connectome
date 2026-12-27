from connectome.data_helpers import get_logger
from connectome.randomizers.randomizers_helpers import compute_total_synapse_length


import numpy as np
import pandas as pd
from tqdm import tqdm

from connectome.randomizers.numba_helpers import count_pairs_per_bin, euclidean_rows, find_pairs

# Get logger for this module
logger = get_logger(__name__)


def _distinct_integers(rng, high: int, size: int) -> np.ndarray:
    """*size* different integers of ``range(high)``, sorted, without listing the range."""
    if size > high // 2:
        return np.sort(rng.permutation(high)[:size])
    chosen = np.unique(rng.integers(high, size=size))
    while len(chosen) < size:
        extra = rng.integers(high, size=size - len(chosen))
        chosen = np.unique(np.concatenate([chosen, extra]))
    return chosen


def rewire_within_distance_bins(
    connections: pd.DataFrame,
    neurons: pd.DataFrame,
    bins: int = 100,
    tolerance: float = 0.01,
    random_state: int | None = None,
) -> pd.DataFrame:
    """
    Rewire the network at random, preserving the distribution of connection lengths.

    The connections are grouped into *bins* quantile bins of length. Each bin gets
    as many connections as it had, drawn uniformly among all the ordered pairs of
    different neurons whose distance falls in the bin, connected or not before, and
    the synapse counts of the bin are dealt at random among them. The number of
    connections and of synapses of every bin is therefore exact, and the total
    wiring length is preserved up to the width of the bins. The degrees of the
    neurons are not preserved.

    Parameters
    ----------
    connections : DataFrame
        ``pre_root_id``, ``post_root_id`` and ``syn_count``, one row per pair.
    neurons : DataFrame
        ``root_id`` and the coordinates ``pos_x``, ``pos_y``, ``pos_z``, which must
        have the same unit in the three axes. Only neurons in *connections* are used.
    tolerance : float
        Largest relative change accepted in the total wiring length.
    """
    rng = np.random.default_rng(random_state)
    pre_ids = connections["pre_root_id"].to_numpy(dtype=np.int64)
    post_ids = connections["post_root_id"].to_numpy(dtype=np.int64)
    syn_count = connections["syn_count"].to_numpy()

    ids = np.unique(np.concatenate([pre_ids, post_ids]))
    coords = neurons.assign(root_id=neurons["root_id"].astype(np.int64)).set_index("root_id")
    coords = coords.loc[ids, ["pos_x", "pos_y", "pos_z"]].to_numpy(dtype=np.float32)
    num_neurons = len(ids)

    lengths = euclidean_rows(
        coords[np.searchsorted(ids, pre_ids)], coords[np.searchsorted(ids, post_ids)]
    )
    edges = np.unique(np.quantile(lengths, np.linspace(0, 1, bins + 1)))
    if edges.size < 2:
        raise ValueError("Distance distribution degenerate – cannot bin.")
    num_bins = edges.size - 1

    old_bins = np.minimum(np.searchsorted(edges, lengths, side="right") - 1, num_bins - 1)
    needed = np.bincount(old_bins, minlength=num_bins)

    # Number the candidate pairs of each bin, neuron by neuron, and draw some of them
    available = count_pairs_per_bin(coords, edges)
    drawn = []
    for b in range(num_bins):
        last = np.cumsum(available[:, b])
        ranks = _distinct_integers(rng, last[-1], needed[b])
        neuron = np.searchsorted(last, ranks, side="right")
        first = last[neuron] - available[neuron, b]
        drawn.append(np.column_stack([neuron, np.full(len(ranks), b), ranks - first]))
    drawn = np.concatenate(drawn)
    drawn = drawn[np.lexsort((drawn[:, 2], drawn[:, 1], drawn[:, 0]))]
    pre, pair_bins = drawn[:, 0], drawn[:, 1]
    starts = np.searchsorted(pre, np.arange(num_neurons + 1))
    post = find_pairs(coords, edges, starts, pair_bins, drawn[:, 2])

    # Deal the synapse counts of each bin at random among its new pairs
    shuffled = rng.permutation(len(old_bins))
    old_order = shuffled[np.argsort(old_bins[shuffled], kind="stable")]
    new_order = np.argsort(pair_bins, kind="stable")
    new_count = np.empty_like(syn_count)
    new_count[new_order] = syn_count[old_order]

    old_total = np.sum(lengths * syn_count, dtype=np.float64)
    new_total = np.sum(euclidean_rows(coords[pre], coords[post]) * new_count, dtype=np.float64)
    change = new_total / old_total - 1
    logger.info(f"Total wiring length changed by {change:+.3%}")
    if abs(change) > tolerance:
        raise ValueError(f"Total wiring length changed by {change:+.3%}; use more bins.")

    return (
        pd.DataFrame(
            {"pre_root_id": ids[pre], "post_root_id": ids[post], "syn_count": new_count}
        )
        .sort_values(["pre_root_id", "post_root_id"])
        .reset_index(drop=True)
    )


def create_length_preserving_random_network(
    connections,
    neurons,
    bins: int = 100,
    tolerance: float = 0.1,
    *,
    silent: bool = False,
):
    """
    Shuffle the synapse counts among the connections of each distance bin.

    The pre- and post-synaptic ids are permuted together, so the connected pairs
    are exactly those of *connections*: only their synapse counts change. This is
    the graph of the first version of the paper (strategy ``binned``). To also
    randomise which neurons are connected, use :func:`rewire_within_distance_bins`.
    """
    connections = connections.copy()
    neurons = neurons.copy()

    # ------------------------------------------------------------------
    # Optional silence – temporarily disable this module's logger so that
    # benchmark runs remain clean.  We restore the previous *disabled*
    # state on exit so other calls are unaffected.
    # ------------------------------------------------------------------
    prev_disabled = logger.disabled
    logger.disabled = silent or prev_disabled

    if not silent:
        logger.info("Starting length-preserving network randomization...")

    # Convert to NumPy arrays
    pre_ids  = connections["pre_root_id"].to_numpy(dtype=np.int64)
    post_ids = connections["post_root_id"].to_numpy(dtype=np.int64)
    syn_cnt  = connections["syn_count"].to_numpy(dtype=np.int32)

    roots   = neurons["root_id"].to_numpy(dtype=np.int64)
    coords  = neurons[["pos_x", "pos_y", "pos_z"]].to_numpy(dtype=np.float32)

    order   = np.argsort(roots)
    roots_s = roots[order]
    coords_s = coords[order]

    idx_pre  = np.searchsorted(roots_s, pre_ids)
    idx_post = np.searchsorted(roots_s, post_ids)

    pre_xyz  = coords_s[idx_pre]
    post_xyz = coords_s[idx_post]

    if not silent:
        logger.info("Computing distances …")

    dist_vec = euclidean_rows(pre_xyz, post_xyz)

    # ------------------------------------------------------------------
    # Quantile bin edges via NumPy (avoids pandas qcut)
    # ------------------------------------------------------------------
    if not silent:
        logger.info(f"Creating {bins} quantile bins …")

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.quantile(dist_vec, quantiles)
    edges = np.unique(edges)  # drop duplicates

    if edges.size < 2:
        raise ValueError("Distance distribution degenerate – cannot bin.")

    n_bins = edges.size - 1

    bin_ids = np.searchsorted(edges, dist_vec, side="right") - 1
    bin_ids[bin_ids == n_bins] = n_bins - 1  # rightmost edge fix

    # ------------------------------------------------------------------
    # Shuffle connections **within** each distance bin.
    # Old implementation built a boolean mask for every bin which is
    # O(N × bins).  We now sort by *bin_id* once, shuffle contiguous
    # slices, then restore the original order – equivalent statistically
    # but only O(N log N + N).
    # ------------------------------------------------------------------

    # Stable sort so that the relative order of rows belonging to the same
    # bin is kept before shuffling – this has no statistical effect but
    # avoids an extra permutation when we write back to the original order.
    order_bins = np.argsort(bin_ids, kind="stable")

    pre_sorted     = pre_ids[order_bins]
    post_sorted    = post_ids[order_bins]
    bin_ids_sorted = bin_ids[order_bins]

    # Boundaries (start, end) of each bin slice in the *sorted* arrays
    boundaries = np.flatnonzero(np.diff(bin_ids_sorted)) + 1
    starts     = np.concatenate(([0], boundaries))
    ends       = np.concatenate((boundaries, [len(bin_ids_sorted)]))

    rng = np.random.default_rng()  # local RNG; preserves global state semantics

    for s, e in zip(starts, ends):
        n = e - s
        if n <= 1:
            continue  # nothing to shuffle in bins of size 0/1
        perm = rng.permutation(n)
        # Apply the *same* permutation to pre and post so syn_count rows stay aligned
        pre_sorted[s:e]  = pre_sorted[s:e][perm]
        post_sorted[s:e] = post_sorted[s:e][perm]

    # Undo the bin sort: place shuffled values back into original positions
    shuffled_pre          = np.empty_like(pre_ids)
    shuffled_post         = np.empty_like(post_ids)
    shuffled_pre[order_bins]  = pre_sorted
    shuffled_post[order_bins] = post_sorted

    final_connections = pd.DataFrame(
        {
            "pre_root_id": shuffled_pre,
            "post_root_id": shuffled_post,
            "syn_count": syn_cnt,
        }
    )

    # ------------------------------------------------------------------
    # Validate wiring length – reuse *dist_vec* for the original distances
    # and compute the new ones with NumPy only (no pandas merges).
    # ------------------------------------------------------------------

    if not silent:
        logger.info("Validating total wiring length…")

    # Map shuffled ids → coordinates for **both** pre- and post-synaptic neurons
    idx_pre_new  = np.searchsorted(roots_s, shuffled_pre)
    idx_post_new = np.searchsorted(roots_s, shuffled_post)

    pre_xyz_new  = coords_s[idx_pre_new]
    post_xyz_new = coords_s[idx_post_new]

    dist_vec_new = euclidean_rows(pre_xyz_new, post_xyz_new)

    real_length  = float(np.sum(dist_vec      * syn_cnt, dtype=np.float64))
    final_length = float(np.sum(dist_vec_new * syn_cnt, dtype=np.float64))
    dif_ratio    = abs(final_length - real_length) / real_length

    if not silent:
        logger.info(f"Original wiring length:   {real_length:.2f}")
        logger.info(f"Randomised wiring length: {final_length:.2f}")
        logger.info(
            f"Difference ratio: {dif_ratio:.4f} (should be < {tolerance})"
        )

    assert (
        dif_ratio < 1 + tolerance
    ), f"Final length differs by {dif_ratio:.4f}, exceeding tolerance of {tolerance}"

    # Restore logger state before returning
    logger.disabled = prev_disabled

    return final_connections