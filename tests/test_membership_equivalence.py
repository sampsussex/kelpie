"""
The two-phase (parallel scoring + sequential assignment) membership update
must give exactly the same result as the original one-group-at-a-time code,
whatever the chunk size.
"""
import numpy as np
import pytest

import kelpie.kelpie as kk
from kelpie import RedshiftCatalog
from kelpie.cosmology import get_all_comoving_distance, get_all_comoving_distance_parallel
from kelpie.group_membership import update_group_membership_halofinder_gridded as new_update

from conftest import make_mock, OMEGA_M
from reference_membership import update_group_membership_reference


def _checking_update(max_pairs_per_chunk, calls):
    """Stand-in for the production update that also runs the reference and compares."""
    def wrapped(*args):
        got = new_update(*args, max_pairs_per_chunk=max_pairs_per_chunk)
        ref = update_group_membership_reference(*args)
        for a, b, name in zip(got, ref, ("group_id", "is_central", "is_satellite")):
            np.testing.assert_array_equal(a, b, err_msg=f"{name} differs at call {len(calls)}")
        calls.append(int((got[0] != args[4]).sum()))
        return got
    return wrapped


@pytest.mark.parametrize("centre", ["iter_centre", "bcg"])
@pytest.mark.parametrize("max_pairs", [4_000_000, 2_000, 1])
def test_two_phase_matches_reference(monkeypatch, centre, max_pairs):
    m = make_mock(n_groups=25, n_field=600, seed=11)
    calls = []
    monkeypatch.setattr(kk, "update_group_membership_halofinder_gridded", _checking_update(max_pairs, calls))
    cat = RedshiftCatalog(m["ra"], m["dec"], m["z"], m["stellar_mass"], completeness=m["completeness"])
    cat.set_centre_definition(centre).run()
    # several iterations, including ones restricted to active groups
    assert len(calls) >= 2
    assert calls[0] > 0


def test_two_phase_matches_reference_other_parameters(monkeypatch):
    m = make_mock(n_groups=40, n_field=1500, seed=12)
    calls = []
    monkeypatch.setattr(kk, "update_group_membership_halofinder_gridded", _checking_update(10_000, calls))
    cat = RedshiftCatalog(m["ra"], m["dec"], m["z"], m["stellar_mass"], completeness=m["completeness"])
    for alpha, beta in [(2.0, 1.5), (8.0, 3.0)]:
        cat.set_free_parameters(alpha=alpha, beta=beta).run()
    assert len(calls) >= 4


def test_parallel_comoving_distance_identical():
    z = np.random.default_rng(0).uniform(0, 1, 5000)
    np.testing.assert_array_equal(get_all_comoving_distance_parallel(z, OMEGA_M), get_all_comoving_distance(z, OMEGA_M))
