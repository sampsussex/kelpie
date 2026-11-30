"""Group centres, SHMR and stellar-mass corrections in kelpie.group_membership."""
import numpy as np
import pytest

from kelpie import group_membership as gm

from conftest import H


def test_sort_and_build_segments():
    gids = np.array([5, 2, 5, 7, 2, 2], dtype=np.int64)
    order, unique, starts, ends = gm.sort_and_build_segments(gids)
    np.testing.assert_array_equal(unique, [2, 5, 7])
    np.testing.assert_array_equal(ends - starts, [3, 2, 1])
    for g, s, e in zip(unique, starts, ends):
        assert np.all(gids[order[s:e]] == g)


def _two_groups():
    rng = np.random.default_rng(0)
    ra = np.r_[rng.normal(10, 0.01, 6), 20.0, 20.01]
    dec = np.r_[rng.normal(0, 0.01, 6), 1.0, 1.01]
    z = np.r_[rng.normal(0.1, 1e-3, 6), 0.2, 0.2]
    sm = np.r_[1e10, 5e10, 2e10, 1e9, 3e9, 4e9, 7e9, 1e10]
    gids = np.r_[np.zeros(6), np.ones(2)].astype(np.int64)
    return sm, ra, dec, z, gids


def test_get_group_centres_bcg():
    sm, ra, dec, z, gids = _two_groups()
    uid, cra, cdec, cz, gsm, size, cidx = gm.get_group_centres(sm, ra, dec, z, gids, 0)
    np.testing.assert_array_equal(uid, [0, 1])
    np.testing.assert_array_equal(size, [6, 2])
    np.testing.assert_allclose(gsm, [sm[:6].sum(), sm[6:].sum()])
    np.testing.assert_array_equal(cidx, [1, 7])          # most massive member
    np.testing.assert_allclose(cra, ra[cidx])
    np.testing.assert_allclose(cz, z[cidx])


def test_get_group_centres_iterative_rejects_outlier():
    # A massive galaxy far from the rest should not be picked as the iterative centre.
    ra = np.array([10.0, 10.001, 10.002, 10.001, 11.0])
    dec = np.array([0.0, 0.001, -0.001, 0.0005, 1.0])
    sm = np.array([2e10, 1e10, 1e10, 1e10, 3e10])
    z = np.full(5, 0.1)
    gids = np.zeros(5, dtype=np.int64)
    bcg = gm.get_group_centres(sm, ra, dec, z, gids, 0)[-1]
    itr = gm.get_group_centres(sm, ra, dec, z, gids, 1)[-1]
    assert bcg[0] == 4
    assert itr[0] == 0


def test_iterative_centre_small_groups():
    assert gm.calculate_iterative_centre_idx(np.empty(0), np.empty(0), np.empty(0)) == -1
    assert gm.calculate_iterative_centre_idx(np.array([1.0]), np.array([1.0]), np.array([1.0])) == 0


def test_li_shmr_matches_paper_at_h70():
    # Li+24 eq. 22: at log M* = 11.8 + log A [h70^-2 Msun] the halo mass is the pivot,
    # 10^14.15 h70^-1 Msun. With h = 0.7 that is 10^14.15 Msun = 10^(14.15 + log 0.7) Msun/h.
    sm = np.array([10 ** (11.8 + np.log10(2.72))])
    assert gm.stellar2halo_mass_li(sm, 0.7)[0] == pytest.approx(14.15 + np.log10(0.7))
    masses = 10 ** np.linspace(9, 12, 10)
    assert np.all(np.diff(gm.stellar2halo_mass_li(masses, H)) > 0)


@pytest.mark.parametrize("h", [0.6, 0.6751, 0.75])
def test_li_shmr_h_scaling(h):
    """Work through the paper's units by hand for an arbitrary h."""
    A, alpha = 2.72, 1.04
    h70 = h / 0.7
    m_star = np.array([3e10, 2e11, 1e12])                    # Msun, for this h
    v_star = m_star * h70**2                                   # value in h70^-2 Msun
    v_halo = 10**14.15 * (v_star / (10**11.8 * A)) ** (1 / alpha)  # value in h70^-1 Msun
    m_halo_msun = v_halo / h70                                 # physical Msun
    expected = np.log10(m_halo_msun * h)                       # Msun/h
    np.testing.assert_allclose(gm.stellar2halo_mass_li(m_star, h), expected, rtol=1e-12)


def test_smf_completeness_limit_grid():
    rng = np.random.default_rng(0)
    z = rng.uniform(0.0, 0.5, 5000)
    logsm = 9.0 + 4 * z + rng.uniform(0, 2, 5000)       # limit rises with z
    zc, lim = gm.compute_smf_magnitude_limit_empirical_grid(z, logsm, 10)
    assert zc.shape == lim.shape == (10,)
    assert np.all(np.diff(lim) > 0)


def test_smf_correction_at_least_one_and_increasing():
    rng = np.random.default_rng(1)
    z = rng.uniform(0.01, 0.5, 5000)
    logsm = 8.5 + 4 * z + rng.uniform(0, 2.5, 5000)
    zg, corr = gm.build_smf_correction_grid(z, logsm)
    assert np.all(corr >= 1.0)
    assert corr[-1] > corr[0]
    at = gm.apply_smf_correction(np.array([zg[0], zg[-1], 10.0]), zg, corr)
    np.testing.assert_allclose(at, [corr[0], corr[-1], corr[-1]])   # clamped outside grid


def test_double_schechter_positive():
    phi = gm.double_schechter_smf(10.5, 1e-3, 1e-4, 10.745, -0.466, -1.53)
    assert phi > 0
