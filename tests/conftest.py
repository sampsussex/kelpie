import sys
from pathlib import Path

import numpy as np
import pytest

# Allow running the tests without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

H = 0.6751
OMEGA_M = 0.3121


def make_mock(n_groups=30, n_field=800, seed=42):
    """
    Random mock catalogue: compact, well-separated groups plus uniform field galaxies.

    Returns a dict of arrays: ra, dec, z, stellar_mass (linear Msun/h),
    completeness and true group_id (field galaxies get unique ids).
    """
    rng = np.random.default_rng(seed)
    ra, dec, z, sm, gid = [], [], [], [], []
    for g in range(n_groups):
        n = rng.integers(3, 16)
        c_ra, c_dec, c_z = rng.uniform(10, 20), rng.uniform(-5, 5), rng.uniform(0.05, 0.3)
        ra.append(c_ra + rng.normal(0, 0.03, n))
        dec.append(c_dec + rng.normal(0, 0.03, n))
        z.append(c_z + rng.normal(0, 0.0015, n))
        sm.append(10 ** rng.uniform(9.5, 11.3, n))
        gid.append(np.full(n, g))
    ra.append(rng.uniform(10, 20, n_field))
    dec.append(rng.uniform(-5, 5, n_field))
    z.append(rng.uniform(0.02, 0.35, n_field))
    sm.append(10 ** rng.uniform(9.0, 11.0, n_field))
    gid.append(np.arange(n_groups, n_groups + n_field))
    out = {k: np.concatenate(v) for k, v in
           dict(ra=ra, dec=dec, z=z, stellar_mass=sm, group_id=gid).items()}
    out["completeness"] = rng.uniform(0.8, 1.0, len(out["ra"]))
    return out


@pytest.fixture(scope="session")
def mock():
    return make_mock()


@pytest.fixture(scope="session")
def astropy_cosmo():
    from astropy.cosmology import FlatLambdaCDM
    # H0 = 100 so that astropy distances come out in Mpc/h, matching kelpie.
    return FlatLambdaCDM(H0=100.0, Om0=OMEGA_M, Tcmb0=0.0)


@pytest.fixture(scope="session")
def run_catalog(mock):
    """A RedshiftCatalog that has been run once at default parameters (shared, read-only)."""
    from kelpie import RedshiftCatalog
    cat = RedshiftCatalog(mock["ra"], mock["dec"], mock["z"], mock["stellar_mass"],
                          completeness=mock["completeness"], mock_group_ids=mock["group_id"])
    cat.set_cosmology(H, OMEGA_M).run()
    return cat
