"""
Reference (pre-two-phase) implementation of the membership update, kept only
so the tests can check the production version gives identical results.
This is the original code, unchanged apart from the imports and the name.
"""
import numpy as np
from numba import njit, prange

from kelpie.cosmology import (
    get_all_comoving_distance,
    find_all_spherical_to_cartesian,
    comoving_angles2projected_sep,
)
from kelpie.group_probability import find_p_M_precomputed, precompute_group_properties


@njit(parallel=True, cache=True)
def compute_probabilities_parallel_gridded(
    flat_indices,
    galaxy_ra,
    galaxy_dec,
    galaxy_z,
    galaxy_completeness,
    group_ra,
    group_dec,
    group_z,
    rs,
    delta_bar,
    sigma_sqr,
    comoving_dist,                 # precomputed once per group, passed in
    h,
    omega_matter,
    completeness_coefficient,
):
    """
    Completeness-weighted membership probability for every candidate in
    flat_indices. Parallel over candidates (probs[j] are disjoint writes).
    Nothing group-level is recomputed inside the loop — rs, delta_bar,
    sigma_sqr and comoving_dist are all precomputed by the caller.
    def find_p_M_precomputed(projected_sep_comoving, z_group, z_gal,
                         rs, delta_bar, sigma_sqr, h, omega_matter, nu=3.0):
    """
    n     = flat_indices.shape[0]
    probs = np.empty(n, dtype=np.float64)

    for j in prange(n):
        gi  = flat_indices[j]
        sep = comoving_angles2projected_sep(
            galaxy_ra[gi], galaxy_dec[gi], group_ra, group_dec, comoving_dist
        )
        p_m = find_p_M_precomputed(
            sep, group_z, galaxy_z[gi],
            rs, delta_bar, sigma_sqr, omega_matter
        )
        # Apply completeness weighting
        probs[j] = p_m * (1.0 / galaxy_completeness[gi] ** completeness_coefficient)

    return probs


@njit
def update_group_membership_reference(
    galaxy_ra, galaxy_dec, galaxy_z, galaxy_completeness, galaxy_group_id,
    group_ids, group_ra, group_dec, group_z, group_halo_mass, group_n_members,
    galaxy_tree, is_central, is_satellite, threshold_alpha, threshold_beta, completeness_coefficient,
    omega_matter, h, active_group_ids, use_active_groups,
    logM_grid, z_grid, rs_grid, delta_bar_grid, sigma_sqr_grid,
    r200_factor=3.0, n_sigma=5.0,
):
    """
    Update group membership for all galaxies using the halo finder algorithm.

    Parameters
    ----------
    galaxy_ra, galaxy_dec, galaxy_z : ndarray (n_galaxies,)
        Galaxy positions and redshifts
    galaxy_completeness : ndarray (n_galaxies,)
        Galaxy completeness weights
    galaxy_group_id : ndarray (n_galaxies,)
        Current group IDs for each galaxy
    group_ids : ndarray (n_groups,)
        Unique group IDs
    group_ra, group_dec, group_z : ndarray (n_groups,)
        Group positions and redshifts
    group_halo_mass : ndarray (n_groups,)
        Halo mass for each group (log10(M200m / (Msun/h)))
    group_n_members : ndarray (n_groups,)
        Number of members in each group
    galaxy_tree : KDTree
        KDTree built from galaxy positions
    is_central, is_satellite : ndarray (n_galaxies,)
        Boolean arrays indicating central/satellite status
    threshold_alpha, threshold_beta, threshold_gamma : float
        Parameters for halo mass-dependent probability thresholds
    completeness_coefficient : float
        Exponent for completeness weighting
    omega_matter : float
        Matter density parameter at z=0
    h : float
        Dimensionless Hubble parameter
    active_group_ids : ndarray (n_active_groups,)
        IDs of groups to process (if use_active_groups is True)
    use_active_groups : bool
        Whether to restrict processing to active groups
    logM_grid, z_grid : ndarray
        Grid axes for interpolation
    rs_grid, delta_bar_grid, sigma_sqr_grid, r200_grid : ndarray (n_z, n_mass)
        Precomputed grids for group properties
    r200_factor : float, optional
        Factor to multiply R200 for transverse reach (default 3.0)
    n_sigma : float, optional
        Factor to multiply sigma for line-of-sight reach (default 3.0)
    Returns
    -------
    updated_galaxy_group_id : ndarray (n_galaxies,)
        Updated group IDs for each galaxy
    updated_is_central : ndarray (n_galaxies,)
        Updated boolean array indicating central status
    updated_is_satellite : ndarray (n_galaxies,)
        Updated boolean array indicating satellite status
    """
    n_galaxies = len(galaxy_ra)
    n_groups   = len(group_ids)

    updated_galaxy_group_id = galaxy_group_id.copy()
    updated_is_central      = is_central.copy()
    updated_is_satellite    = is_satellite.copy()

    max_group_id    = np.max(group_ids)
    group_id_to_idx = np.full(max_group_id + 1, -1, dtype=np.int64)
    for idx in range(len(group_ids)):          # range not prange — race condition
        group_id_to_idx[group_ids[idx]] = idx

    central_galaxy_indices = np.full(n_groups, -1, dtype=np.int64)
    for i in range(n_galaxies):
        if updated_is_central[i] and galaxy_group_id[i] >= 0:
            group_idx = group_id_to_idx[galaxy_group_id[i]]
            if group_idx >= 0:
                central_galaxy_indices[group_idx] = i

    sorted_group_indices = np.argsort(-group_halo_mass)

    if use_active_groups:
        active_group_mask = np.zeros(max_group_id + 1, dtype=np.bool_)
        for i in range(len(active_group_ids)):
            gid = active_group_ids[i]
            if 0 <= gid <= max_group_id and group_id_to_idx[gid] >= 0:
                active_group_mask[gid] = True
        active_count = 0
        for i in range(len(sorted_group_indices)):
            if active_group_mask[group_ids[sorted_group_indices[i]]]:
                active_count += 1
        groups_to_process = np.empty(active_count, dtype=np.int64)
        write_idx = 0
        for i in range(len(sorted_group_indices)):
            group_idx = sorted_group_indices[i]
            if active_group_mask[group_ids[group_idx]]:
                groups_to_process[write_idx] = group_idx
                write_idx += 1
    else:
        groups_to_process = sorted_group_indices

    # group scalars + query-ball radii, ONCE (indexed by group_idx)
    (group_rs, group_delta_bar, group_sigma_sqr,
     group_r200, group_r_ball) = precompute_group_properties(
        group_halo_mass, group_z, logM_grid, z_grid,
        rs_grid, delta_bar_grid, sigma_sqr_grid,
        h, omega_matter, r200_factor, n_sigma, threshold_beta,
    )

    # comoving distances + tree coords, ONCE
    group_comoving_distance = get_all_comoving_distance(group_z, omega_matter)
    group_coords            = find_all_spherical_to_cartesian(
        group_ra, group_dec, group_comoving_distance
    )

    n_to_process = len(groups_to_process)

    # main loop — sequential over groups (mass ordering is load-bearing)
    for sorted_idx in range(n_to_process):
        group_idx   = groups_to_process[sorted_idx]
        central_idx = central_galaxy_indices[group_idx]

        if central_idx < 0:
            continue
        if updated_is_satellite[central_idx]:
            continue

        rs_i        = group_rs[group_idx]
        delta_bar_i = group_delta_bar[group_idx]
        sigma_sqr_i = group_sigma_sqr[group_idx]
        cdist_i     = group_comoving_distance[group_idx]
        r_ball_i    = group_r_ball[group_idx]

        # halo-property-based radius query (replaces fixed-k query)
        query_point  = group_coords[group_idx].reshape(1, -1)
        idx_result   = galaxy_tree.query_radius(query_point, r=r_ball_i, return_sorted=False)
        flat_indices = idx_result[0]          # verify ragged shape for your numba_kdtree version
        if len(flat_indices) == 0:
            continue

        probs = compute_probabilities_parallel_gridded(
            flat_indices,
            galaxy_ra, galaxy_dec, galaxy_z, galaxy_completeness,
            group_ra[group_idx], group_dec[group_idx], group_z[group_idx],
            rs_i, delta_bar_i, sigma_sqr_i,
            cdist_i,
            h, omega_matter, completeness_coefficient,
        )


        for j in range(len(flat_indices)):
            neighbor_idx = flat_indices[j]
            prob         = probs[j]

            if prob < 0:
                continue
            if updated_galaxy_group_id[neighbor_idx] == group_ids[group_idx]:
                continue
            if updated_is_satellite[neighbor_idx]:
                neighbor_group_idx = group_id_to_idx[updated_galaxy_group_id[neighbor_idx]]
                if (neighbor_group_idx >= 0
                        and group_halo_mass[neighbor_group_idx] > group_halo_mass[group_idx]):
                    continue
            if updated_is_central[neighbor_idx]:
                neighbor_group_idx = group_id_to_idx[updated_galaxy_group_id[neighbor_idx]]
                if (neighbor_group_idx >= 0
                        and group_halo_mass[neighbor_group_idx] >= group_halo_mass[group_idx]):
                    continue

            if prob > threshold_alpha:        # was: per_galaxy_threshold
                updated_galaxy_group_id[neighbor_idx] = group_ids[group_idx]
                updated_is_satellite[neighbor_idx]    = True
                if updated_is_central[neighbor_idx]:
                    updated_is_central[neighbor_idx]  = False

    return updated_galaxy_group_id, updated_is_central, updated_is_satellite
