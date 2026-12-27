import numpy as np
import pytest

from connectome.randomizers.useful_connections import MODES, randomize_useful_connections
from trainyourfly.connectome_models.fast_linear import active_edges

N = 400
INPUTS = np.arange(100)
TYPES = np.where(INPUTS % 3 == 0, "R7", "R1-6")
READOUT = np.arange(360, 400)


@pytest.fixture
def network():
    rng = np.random.default_rng(0)
    # inputs -> 100..159 -> 160..199 -> readout, a few recurrent ones, and useless ones
    blocks = [
        ((0, 60), (100, 160), 400),
        ((100, 160), (160, 200), 250),
        ((160, 200), (360, 400), 200),
        ((100, 160), (100, 160), 15),
        ((200, 360), (200, 360), 1000),
        ((360, 400), (200, 360), 200),
    ]
    keys = np.concatenate(
        [rng.integers(*a, n) * N + rng.integers(*b, n) for a, b, n in blocks]
    )
    src, dst = np.divmod(np.unique(keys), N)
    keep = src != dst
    return src[keep], dst[keep], rng.integers(1, 50, keep.sum())


@pytest.mark.parametrize("mode", MODES)
def test_number_of_useful_connections_is_kept(network, mode):
    src, dst, count = network
    new_src, new_dst, new_count = randomize_useful_connections(
        src, dst, count, N, INPUTS, READOUT, mode=mode, random_state=1, input_types=TYPES
    )

    def useful(s, d):
        return np.unique(np.concatenate(active_edges(s, d, N, INPUTS, READOUT, 3)))

    old, new = useful(src, dst), useful(new_src, new_dst)
    np.testing.assert_array_equal(old, new)
    assert 0 < len(old) < len(src)
    assert len(np.unique(new_src * N + new_dst)) == len(src)
    assert (new_src != new_dst).all()

    # Only the useful connections change, and most of them do
    others = np.setdiff1d(np.arange(len(src)), old)
    np.testing.assert_array_equal(src[others], new_src[others])
    np.testing.assert_array_equal(dst[others], new_dst[others])
    kept = np.isin(new_src[old] * N + new_dst[old], src[old] * N + dst[old])
    assert kept.mean() < 0.5
    np.testing.assert_array_equal(np.sort(count), np.sort(new_count))

    same_degrees = np.array_equal(np.bincount(src, minlength=N), np.bincount(new_src, minlength=N))
    assert same_degrees == (mode == "degree")
    assert (set(src[old][src[old] < 100]) == set(new_src[old][new_src[old] < 100])) == (
        mode in ("degree", "uniform")
    )
    if mode == "inputs_by_type":
        sources = [np.unique(s[old][s[old] < 100]) for s in (src, new_src)]
        assert (TYPES[sources[0]] == "R7").sum() == (TYPES[sources[1]] == "R7").sum()
