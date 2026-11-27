"""NFW / probability helpers in kelpie.group_probability."""
import numpy as np
import pytest
from astropy import units as u
from scipy.special import spence

from kelpie import group_probability as gp

from conftest import OMEGA_M, H


def test_halo_radius_encloses_200_times_mean_density(astropy_cosmo):
    for logm, z in [(12.0, 0.1), (13.5, 0.3), (15.0, 0.0)]:
        r = gp.find_halo_r(logm, z, OMEGA_M)
        rho_m = (astropy_cosmo.critical_density(z) * astropy_cosmo.Om(z)).to_value(u.Msun / u.Mpc**3)
        mass = 4.0 / 3.0 * np.pi * r**3 * 200.0 * rho_m
        assert np.log10(mass) == pytest.approx(logm, abs=1e-4)


def test_halo_radius_scales_as_mass_cubed_root():
    r1 = gp.find_halo_r(12.0, 0.1, OMEGA_M)
    r2 = gp.find_halo_r(15.0, 0.1, OMEGA_M)
    assert r2 / r1 == pytest.approx(10.0, rel=1e-10)


def test_f_x_is_continuous_through_one():
    rs = 0.3
    left = gp.f_x(rs, rs * (1 - 1e-4))
    right = gp.f_x(rs, rs * (1 + 1e-4))
    centre = gp.f_x(rs, rs)
    assert centre == pytest.approx(1.0 / 3.0)
    assert left == pytest.approx(centre, rel=1e-3)
    assert right == pytest.approx(centre, rel=1e-3)


def test_f_x_decreasing():
    x = np.linspace(0.05, 5, 60)
    vals = np.array([gp.f_x(1.0, xi) for xi in x])
    assert np.all(np.diff(vals) < 0)


def test_delta_bar_formula():
    c = 5.0
    expected = 200.0 * c**3 / (3 * (np.log(1 + c) - c / (1 + c)))
    assert gp.find_delta_bar(c) == pytest.approx(expected)


@pytest.mark.parametrize("x", [0.0, 1e-3, 0.3, 1.0, 2.5, 10.0, 100.0])
def test_dilog_matches_scipy(x):
    # scipy's spence(z) = Li2(1 - z), so Li2(-x) = spence(1 + x)
    assert gp.dilog_neg(x) == pytest.approx(spence(1.0 + x), abs=1e-10)


def test_sigma_jeans_positive_and_increasing_with_mass():
    sig = []
    for logm in (12.0, 13.0, 14.0):
        r = gp.find_halo_r(logm, 0.1, OMEGA_M)
        sig.append(gp.find_sigma_sqr_jeans(logm, 6.0, r))
    assert all(s > 0 for s in sig)
    assert sig[0] < sig[1] < sig[2]
    # ~ M^(2/3) scaling at fixed concentration
    assert sig[1] / sig[0] == pytest.approx(10 ** (2 / 3), rel=1e-6)


def test_find_grid_index():
    grid = np.linspace(0.0, 1.0, 11)
    assert gp.find_grid_index(grid, -5.0) == 0
    assert gp.find_grid_index(grid, 5.0) == 9
    assert gp.find_grid_index(grid, 0.35) == 3


def test_bilinear_exact_for_bilinear_function():
    xg, yg = np.linspace(10, 16, 7), np.linspace(0, 1, 5)
    f = lambda x, y: 2 * x + 3 * y + 0.5 * x * y + 1
    vals = f(xg[None, :], yg[:, None])
    rng = np.random.default_rng(0)
    for x, y in zip(rng.uniform(10, 16, 50), rng.uniform(0, 1, 50)):
        assert gp.interp2d_bilinear(xg, yg, vals, x, y) == pytest.approx(f(x, y), rel=1e-12)


def test_precompute_group_properties_shapes_and_sign():
    xg, yg = np.linspace(10, 16, 7), np.linspace(0.01, 1, 5)
    ones = np.ones((5, 7))
    logm = np.array([12.0, 13.0, 14.0])
    z = np.array([0.1, 0.2, 0.3])
    out = gp.precompute_group_properties(logm, z, xg, yg, 0.1 * ones, 1e4 * ones, 1e5 * ones,
                                         H, OMEGA_M, 3.0, 5.0, 2.0)
    for arr in out:
        assert arr.shape == (3,)
        assert np.all(arr > 0)
    # sigma^2 is multiplied by beta^2
    np.testing.assert_allclose(out[2], 4e5)


def test_p_M_peaks_at_zero_velocity_offset():
    args = dict(rs=0.1, delta_bar=1e4, sigma_sqr=300.0**2, omega_matter=OMEGA_M)
    p0 = gp.find_p_M_precomputed(0.2, 0.1, 0.1, **args)
    p1 = gp.find_p_M_precomputed(0.2, 0.1, 0.101, **args)
    assert p0 > p1 > 0
    assert gp.find_p_M_precomputed(0.0, 0.1, 0.1, **args) == np.inf
