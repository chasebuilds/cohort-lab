import itertools

import numpy as np

from cohort_lab.rfm import SEGMENT_NAMES, assign_segments, quintile_scores


def test_quintiles_on_distinct_values():
    s = quintile_scores(np.arange(10))
    assert s.tolist() == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    assert quintile_scores(np.arange(10), higher_is_better=False).tolist() == [5, 5, 4, 4, 3, 3, 2, 2, 1, 1]


def test_ties_always_share_a_score():
    assert set(quintile_scores([7] * 9).tolist()) == {1}
    v = np.array([1, 1, 1, 1, 1, 1, 2, 2, 3, 9])
    s = quintile_scores(v)
    for val in np.unique(v):
        assert len(set(s[v == val].tolist())) == 1
    assert s[v == 1][0] == 1 and s[v == 2][0] == 4 and s[v == 9][0] == 5
    # order of input does not matter
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(v))
    assert np.array_equal(quintile_scores(v[perm]), s[perm])


def test_scores_monotone():
    rng = np.random.default_rng(1)
    v = rng.integers(0, 20, 500)
    s = quintile_scores(v)
    order = np.argsort(v)
    assert np.all(np.diff(s[order]) >= 0)


def test_segment_rules_are_exhaustive_and_named():
    combos = np.array(list(itertools.product(range(1, 6), repeat=3)))
    seg = assign_segments(combos[:, 0], combos[:, 1], combos[:, 2])
    assert set(seg) <= set(SEGMENT_NAMES)
    assert assign_segments([5], [5], [5])[0] == "Champions"
    assert assign_segments([1], [5], [5])[0] == "Can't lose them"
    assert assign_segments([1], [1], [1])[0] == "Lost"
    assert assign_segments([5], [1], [1])[0] == "New customers"
    assert assign_segments([2], [3], [4])[0] == "At risk"
    assert assign_segments([2], [1], [2])[0] == "Hibernating"
