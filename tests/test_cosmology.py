"""kelpie.cosmology checked against astropy."""
import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord

from kelpie import cosmology as kc

from conftest import OMEGA_M

Z = np.array([0.001, 0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0])


def test_hubble_matches_astropy(astropy_cosmo):
    for z in Z:
        assert kc.Hubble(z, OMEGA_M) == pytest.approx(astropy_cosmo.H(z).value, rel=1e-12)


def test_comoving_distance_matches_astropy(astropy_cosmo):
    expected = astropy_cosmo.comoving_distance(Z).to_value(u.Mpc)
    got = np.array([kc.comoving_distance(z, OMEGA_M) for z in Z])
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_get_all_comoving_distance_matches_scalar(astropy_cosmo):
    rng = np.random.default_rng(0)
    z = rng.uniform(0.0, 0.6, 200)
    np.testing.assert_allclose(
        kc.get_all_comoving_distance(z, OMEGA_M),
        astropy_cosmo.comoving_distance(z).to_value(u.Mpc),
        rtol=1e-6,
    )


def test_comoving_distance_zero():
    assert kc.comoving_distance(0.0, OMEGA_M) == 0.0


def test_angular_sep_matches_astropy():
    rng = np.random.default_rng(1)
    ra1, ra2 = rng.uniform(0, 360, (2, 500))
    dec1, dec2 = rng.uniform(-89, 89, (2, 500))
    expected = SkyCoord(ra1 * u.deg, dec1 * u.deg).separation(SkyCoord(ra2 * u.deg, dec2 * u.deg)).deg
    got = np.array([kc.angular_sep(a, b, c, d) for a, b, c, d in zip(ra1, dec1, ra2, dec2)])
    np.testing.assert_allclose(got, expected, atol=1e-9)


def test_projected_separation(astropy_cosmo):
    ra1, dec1, ra2, dec2, z = 150.0, 2.0, 150.1, 2.05, 0.2
    sep = SkyCoord(ra1 * u.deg, dec1 * u.deg).separation(SkyCoord(ra2 * u.deg, dec2 * u.deg)).rad
    expected = sep * astropy_cosmo.comoving_distance(z).to_value(u.Mpc)
    assert kc.find_projected_separation(ra1, dec1, ra2, dec2, z, OMEGA_M) == pytest.approx(expected, rel=1e-6)
    dc = kc.comoving_distance(z, OMEGA_M)
    assert kc.comoving_angles2projected_sep(ra1, dec1, ra2, dec2, dc) == pytest.approx(expected, rel=1e-6)


def test_spherical_to_cartesian_matches_astropy():
    rng = np.random.default_rng(2)
    ra, dec, r = rng.uniform(0, 360, 300), rng.uniform(-90, 90, 300), rng.uniform(1, 3000, 300)
    expected = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, distance=r * u.Mpc).cartesian.xyz.to_value(u.Mpc).T
    np.testing.assert_allclose(kc.find_all_spherical_to_cartesian(ra, dec, r), expected, rtol=1e-10, atol=1e-8)
    np.testing.assert_allclose(kc.spherical_to_cartesian(ra[0], dec[0], r[0]), expected[0], rtol=1e-10)


def test_cartesian_to_spherical_round_trip():
    rng = np.random.default_rng(3)
    ra, dec, r = rng.uniform(0, 360, 300), rng.uniform(-89, 89, 300), rng.uniform(1, 3000, 300)
    xyz = kc.find_all_spherical_to_cartesian(ra, dec, r)
    ra2, dec2, r2 = kc.get_all_cartesian_to_spherical(xyz[:, 0], xyz[:, 1], xyz[:, 2])
    np.testing.assert_allclose(ra2, ra, atol=1e-9)
    np.testing.assert_allclose(dec2, dec, atol=1e-9)
    np.testing.assert_allclose(r2, r, rtol=1e-12)
    single = kc.cartesian_to_spherical(*xyz[0])
    np.testing.assert_allclose(single, (ra[0], dec[0], r[0]), rtol=1e-9)


def test_rho_crit_matches_astropy(astropy_cosmo):
    # kelpie: Msun h^2 / Mpc^3 ; astropy with H0=100 gives the same thing in Msun / Mpc^3
    for z in (0.0, 0.2, 1.0):
        expected = astropy_cosmo.critical_density(z).to_value(u.Msun / u.Mpc**3)
        assert kc.find_rho_crit(z, OMEGA_M) == pytest.approx(expected, rel=1e-4)


def test_omega_m_of_z_matches_astropy(astropy_cosmo):
    for z in Z:
        assert kc.find_Om(z, OMEGA_M) == pytest.approx(astropy_cosmo.Om(z), rel=1e-12)


def test_find_delta_z():
    assert kc.find_delta_z(0.1, 0.12) == pytest.approx(0.02)
