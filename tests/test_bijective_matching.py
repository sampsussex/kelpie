import numpy as np
import pytest

from kelpie.bijective_matching import bijcheck, s_score


def test_identical_catalogues_score_one():
    ids = np.repeat(np.arange(10), 5)
    score, e, q = s_score(ids, ids, 2)
    assert score == pytest.approx(1.0)
    assert e == pytest.approx(1.0)
    assert q == pytest.approx(1.0)


def test_relabelling_does_not_change_score():
    ids = np.repeat(np.arange(10), 5)
    perm = np.random.default_rng(0).permutation(100)[:10] + 1000
    assert s_score(perm[ids], ids, 2)[0] == pytest.approx(1.0)


def test_merged_groups_score_lower():
    true = np.repeat(np.arange(10), 5)
    merged = np.where(true == 1, 0, true)  # groups 0 and 1 merged, the rest intact
    score = s_score(merged, true, 2)[0]
    assert 0.0 < score < 1.0


def test_half_overlap_is_not_a_bijective_match():
    # Robotham+11 needs > 50% overlap both ways; merging every pair gives exactly 50%.
    true = np.repeat(np.arange(10), 5)
    assert s_score(true // 2, true, 2)[0] == 0.0


def test_bijcheck_counts():
    a = np.array([0, 0, 0, 1, 1, 2])
    e_num, e_den, q_num, q_den = bijcheck(a, a, 2)
    assert (e_num, e_den) == (2, 2)          # groups 0 and 1 have >= 2 members
    assert q_num == q_den == 5


def test_length_mismatch_raises():
    with pytest.raises(AssertionError):
        bijcheck([0, 1], [0], 1)
