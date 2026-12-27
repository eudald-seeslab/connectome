"""Randomise only the connections that can influence the decision, keeping their number.

In the linear model a connection matters only if it lies on a path of exactly
``num_passes`` steps from a photoreceptor to a readout neuron ("useful"). The other
randomizations change how many useful connections there are, and with it the number
of parameters that are really trained. The ones here do not:

``degree``
    Useful connections exchange their targets. Every neuron keeps its number of
    useful inputs and outputs.
``uniform``
    Useful connections are drawn at random between the same neurons, each of which
    keeps at least one. The degrees are not preserved.
``inputs``
    As ``uniform``, and the photoreceptors are replaced by others chosen at random.
``inputs_by_type``
    As ``inputs``, but each photoreceptor is replaced by one of its type (R1-6, R7, R8).

A useful connection is described by the passes in which it is active. Connections are
only rewired among those active in the same passes, so that each one goes on being
useful at the same moment. Synapse counts are shuffled within the same groups. A few
neurons are at once photoreceptors and intermediate steps, and through them the number
of useful connections can still change slightly (4,656 in the fly, up to 0.2% more).
"""

from __future__ import annotations

import numpy as np

from trainyourfly.connectome_models.fast_linear import active_edges

MODES = ("degree", "uniform", "inputs", "inputs_by_type")


def _swap_targets(src, dst, taken, num_nodes, rng, sweeps=20):
    """Exchange the targets of random pairs of connections. *taken* is updated in place."""
    dst = dst.copy()
    for _ in range(sweeps * len(src)):
        a, b = rng.integers(len(src), size=2)
        new_a, new_b = src[a] * num_nodes + dst[b], src[b] * num_nodes + dst[a]
        if src[a] == src[b] or dst[a] == dst[b] or src[a] == dst[b] or src[b] == dst[a]:
            continue
        if new_a in taken or new_b in taken:
            continue
        taken -= {src[a] * num_nodes + dst[a], src[b] * num_nodes + dst[b]}
        taken |= {new_a, new_b}
        dst[a], dst[b] = dst[b], dst[a]
    return dst


def _uniform_bipartite(sources, targets, size, taken, num_nodes, rng):
    """*size* different connections that reach all *sources* and *targets*, or None."""
    if size < len(sources) + len(targets) or size > len(sources) * len(targets) // 2:
        return None
    pairs = set()

    def add(s, t):
        key = s * num_nodes + t
        if s == t or key in taken or key in pairs:
            return False
        pairs.add(key)
        return True

    for s in sources:
        while not add(s, rng.choice(targets)):
            pass
    reached = {key % num_nodes for key in pairs}
    for t in targets:
        while t not in reached and not add(rng.choice(sources), t):
            pass
        reached.add(t)
    while len(pairs) < size:
        add(rng.choice(sources), rng.choice(targets))
    return np.fromiter(pairs, dtype=np.int64)


def randomize_useful_connections(
    src,
    dst,
    syn_count,
    num_nodes,
    inputs,
    readout,
    num_passes=3,
    mode="degree",
    random_state=None,
    input_types=None,
):
    """Return new ``(src, dst, syn_count)`` arrays, with the useful connections randomised.

    Nodes are given by index. The rest of the connections stay as they are, in place.
    *input_types*, the type of each of the *inputs*, is only used by ``inputs_by_type``.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode == "inputs_by_type" and input_types is None:
        raise ValueError("inputs_by_type needs input_types")
    rng = np.random.default_rng(random_state)
    src, dst = src.astype(np.int64), dst.astype(np.int64)
    syn_count = syn_count.copy()

    layers = active_edges(src, dst, num_nodes, inputs, readout, num_passes)
    passes = np.zeros(len(src), dtype=np.int64)
    for k, edges in enumerate(layers):
        passes[edges] |= 1 << k
    useful = np.flatnonzero(passes)

    # Pairs that a new connection cannot use. A useless connection never joins two
    # neurons between which a useful one could go, so only the useful ones matter.
    taken = set((src[useful] * num_nodes + dst[useful]).tolist())

    new_src, new_dst = src.copy(), dst.copy()
    for group in np.unique(passes[useful]):
        edges = np.flatnonzero(passes == group)
        old = set((src[edges] * num_nodes + dst[edges]).tolist())
        drawn = None
        if mode != "degree":
            drawn = _uniform_bipartite(
                np.unique(src[edges]), np.unique(dst[edges]), len(edges), taken - old, num_nodes, rng
            )
        if drawn is None:
            # Groups too small to reach every neuron otherwise
            new_dst[edges] = _swap_targets(src[edges], dst[edges], taken, num_nodes, rng)
        else:
            taken -= old
            taken |= set(drawn.tolist())
            new_src[edges], new_dst[edges] = np.divmod(drawn, num_nodes)
        syn_count[edges] = rng.permutation(syn_count[edges])

    if mode in ("inputs", "inputs_by_type"):
        # Photoreceptors that also take part in later passes stay where they are
        busy = np.union1d(new_src[passes > 1], new_dst[useful])
        first = np.flatnonzero((passes == 1) & ~np.isin(new_src, busy))
        old_inputs, position = np.unique(new_src[first], return_inverse=True)
        types = np.zeros(len(inputs)) if mode == "inputs" else np.asarray(input_types)
        free = ~np.isin(inputs, busy)
        chosen = np.empty_like(old_inputs)
        for kind in np.unique(types):
            moved = np.isin(old_inputs, inputs[types == kind])
            chosen[moved] = rng.choice(inputs[free & (types == kind)], moved.sum(), replace=False)
        new_src[first] = chosen[position]
    return new_src, new_dst, syn_count
