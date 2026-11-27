import numpy as np
from numba import njit, prange, float64, int64
from .cosmology import (
    get_all_comoving_distance,
    find_all_spherical_to_cartesian,
    comoving_angles2projected_sep,
    spherical_to_cartesian,
)
from .group_probability import find_p_M_precomputed, precompute_group_properties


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
def update_group_membership_halofinder_gridded(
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


@njit
def stellar2halo_mass_li(group_stellar_mass, h, A = 2.72, alpha=1.04):
    """Li+2023 relation between stellar mass and halo mass.
    Parameters:
    group_stellar_mass : array
        Stellar mass of the group in units of h^-1 Msun.
    A : float
        Normalization constant.
    alpha : float
        Power-law slope.
    Returns:
    halo_masses : array
        Estimated halo masses in units of log10(Msun/h).
    """
    log_stellar_mass = np.log10(group_stellar_mass)
    rescaled_norm = 14.15 + np.log10(h) - np.log10(0.7) # I think this is the right way round...
    return rescaled_norm + (log_stellar_mass - 11.8 - np.log10(A)) / alpha


@njit
def double_schechter_smf(log_M, phi_star1, phi_star2, log_M_star, alpha1, alpha2):
    """
    Double Schechter stellar mass function.

    Parameters:
        log_M      : log10(M / M_sun)  — the integration variable
        phi_star1  : normalisation of the first Schechter component  [Mpc^-3 dex^-1]
        phi_star2  : normalisation of the second Schechter component [Mpc^-3 dex^-1]
        log_M_star : characteristic log-mass  log10(M* / M_sun)
        alpha1     : faint-end slope of the first component
        alpha2     : faint-end slope of the second component

    Returns:
        phi(log_M)  [Mpc^-3 dex^-1]

    Form (per unit dex, already includes the ln(10) factor):
        phi = ln(10) * exp(-10^(log_M - log_M_star))
              * [ phi_star1 * (10^(log_M - log_M_star))^(alpha1+1)
                + phi_star2 * (10^(log_M - log_M_star))^(alpha2+1) ]
    """
    ratio = 10.0 ** (log_M - log_M_star)          # M / M*
    exp_term = np.exp(-ratio)
    ln10 = np.log(10.0)

    term1 = phi_star1 * ratio ** (alpha1 + 1.0)
    term2 = phi_star2 * ratio ** (alpha2 + 1.0)

    return ln10 * exp_term * (term1 + term2)


@njit
def double_schechter_smf_mass_weighted(log_M, phi_star1, phi_star2, log_M_star, alpha1, alpha2):
    phi = double_schechter_smf(log_M, phi_star1, phi_star2, log_M_star, alpha1, alpha2)
    return phi * 10.0 ** log_M  # extra M factor, converting log_M back to linear


@njit
def simpson_integrate_mass_weighted_smf(
    a, b,
    phi_star1, phi_star2, log_M_star, alpha1, alpha2,
    n=1000
):
    if n % 2 == 1:
        n += 1

    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = np.zeros(n + 1)

    for i in range(n + 1):
        y[i] = double_schechter_smf_mass_weighted(
            x[i], phi_star1, phi_star2, log_M_star, alpha1, alpha2
        )

    result = y[0] + y[n]
    for i in range(1, n, 2):
        result += 4.0 * y[i]
    for i in range(2, n, 2):
        result += 2.0 * y[i]

    return result * h / 3.0


@njit
def compute_smf_magnitude_limit_empirical_grid(zs, stellar_masses, n_bins=25):
    """
    Build a redshift grid and corresponding stellar mass completeness limits
    empirically from the data.

    For each redshift bin, the limit is taken as the 1st percentile of
    stellar masses in that bin — i.e. the bottom of the 99th quantile —
    representing the faintest (least massive) galaxies reliably detected.

    Parameters:
        zs              : array-like, redshifts of all galaxies in the survey
        stellar_masses  : array-like, log10(M/M_sun) for each galaxy
        n_bins          : int, number of redshift bins (default 50)

    Returns:
        z_grid                    : np.ndarray, shape (n_bins,), bin centres
        stellarmass_limit_grid    : np.ndarray, shape (n_bins,), 1st percentile
                                    log stellar mass in each bin
    """
    zs              = np.asarray(zs,              dtype=np.float64)
    stellar_masses  = np.asarray(stellar_masses,  dtype=np.float64)

    z_min = zs.min()
    z_max = zs.max()

    bin_edges = np.linspace(z_min, z_max, n_bins + 1)
    bin_centres = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    stellarmass_limit_grid = np.zeros(n_bins, dtype=np.float64)

    for i in range(n_bins):
        in_bin = (zs >= bin_edges[i]) & (zs < bin_edges[i + 1])

        # Close the right edge on the last bin so no galaxies are dropped
        if i == n_bins - 1:
            in_bin = (zs >= bin_edges[i]) & (zs <= bin_edges[i + 1])

        masses_in_bin = stellar_masses[in_bin]

        if len(masses_in_bin) == 0:
            # Empty bin: interpolate later via np.interp's edge-filling.
            # Flag with NaN so we can fix it in a second pass.
            stellarmass_limit_grid[i] = np.nan
        else:
            # 1st percentile = bottom of the 99th quantile of masses present
            stellarmass_limit_grid[i] = np.percentile(masses_in_bin, 5.)

    # --- fill any empty bins by linear interpolation over valid neighbours ---
    valid = np.isfinite(stellarmass_limit_grid)
    if not valid.all():
        if valid.any():
            stellarmass_limit_grid = np.interp(
                bin_centres,
                bin_centres[valid],
                stellarmass_limit_grid[valid]
            )
        else:
            raise ValueError(
                "All redshift bins are empty — check your zs / stellar_masses inputs."
            )

    return bin_centres, stellarmass_limit_grid


@njit
def interpolate_smf_magnitude_limit(z_grid, stellarmass_limits, z):
    """
    Linear interpolation of the pre-computed stellar mass completeness limit.

    Parameters:
        z_grid              : 1-D array of redshift bin centres (monotone increasing)
        stellarmass_limits  : 1-D array of log10(M_lim/M_sun) at each bin centre
        z                   : redshift at which to evaluate the limit

    Returns:
        float : log10(M_lim/M_sun) at redshift z
    """
    return np.interp(z, z_grid, stellarmass_limits)


@njit
def stellar_mass_correction_factor(z, z_smf_correction_grid, stellarmass_smf_correction_grid,
    phi_star1 = 10**(-2.437+0.0807), phi_star2 = 10**(-3.201+0.0807),
    log_M_star = 10.745, alpha1 = -0.466, alpha2 = -1.530,
    ):
    """
    Numba-compiled 1/Vmax-style correction factor using a double Schechter SMF.

    Integrates the SMF from the empirical mass completeness limit to 10^13 M_sun,
    normalised by the integral over the full mass range, to account for galaxies
    below the survey detection threshold at redshift z. Defaults for Driver+22 at
    redshift 0.

    Parameters:
        z                            : redshift
        phi_star1                    : first Schechter normalisation  [Mpc^-3 dex^-1]
        phi_star2                    : second Schechter normalisation [Mpc^-3 dex^-1]
        log_M_star                   : characteristic log-mass log10(M*/M_sun)
        alpha1                       : faint-end slope of first component
        alpha2                       : faint-end slope of second component
        omega_matter                 : Omega_m at z=0
        h                            : dimensionless Hubble parameter
        z_smf_correction_grid        : pre-computed redshift grid (from empirical fn)
        stellarmass_smf_correction_grid : pre-computed mass limits (from empirical fn)

    Returns:
        float : correction factor >= 1
    """
    log_sm_lim = interpolate_smf_magnitude_limit(
        z_smf_correction_grid, stellarmass_smf_correction_grid, z
    )

    int_smf_total = simpson_integrate_mass_weighted_smf(
        1, 13.0,
        phi_star1, phi_star2, log_M_star, alpha1, alpha2
    )
    int_smf_to_lim = simpson_integrate_mass_weighted_smf(
        log_sm_lim, 13.0,
        phi_star1, phi_star2, log_M_star, alpha1, alpha2
    )

    return int_smf_total / int_smf_to_lim


@njit
def get_stellar_mass_correction_factors_array(
    zs,
    z_smf_correction_grid, stellarmass_smf_limit_correction_grid,
    ):
    stellarmass_correction_factors = np.zeros_like(zs)
    for i in prange(len(zs)):
        stellarmass_correction_factors[i] = stellar_mass_correction_factor(
            zs[i], z_smf_correction_grid, stellarmass_smf_limit_correction_grid)

    return stellarmass_correction_factors



@njit
def build_smf_correction_grid(
    survey_zs,
    survey_stellar_masses,
    phi_star1=10 ** (-2.437 + 0.0807),
    phi_star2=10 ** (-3.201 + 0.0807),
    log_M_star=10.745,
    alpha1=-0.466,
    alpha2=-1.530,
    n_mass_bins=25,
    n_z_nodes=200,
):
    """
    Precompute the SMF stellar-mass correction factor on a fine redshift grid.

    Combines the two previous steps (empirical completeness limit + per-z
    integral ratio) into a single build function that you call once.

    Parameters
    ----------
    survey_zs, survey_stellar_masses : array-like
        Redshifts and log10(M/M_sun) for all galaxies in the survey.
        Used only to derive the empirical mass-completeness limit grid.
    phi_star1, phi_star2, log_M_star, alpha1, alpha2 : float
        Double-Schechter parameters (Driver+22 z=0 defaults).
    n_mass_bins : int
        Number of redshift bins used by compute_smf_magnitude_limit_empirical_grid.
    n_z_nodes : int
        Number of redshift nodes on which to evaluate the correction factor.
        More nodes → smoother interpolation; 200 is plenty for smooth results.

    Returns
    -------
    z_corr_grid : np.ndarray, shape (n_z_nodes,)
        Redshift nodes (linearly spaced between survey min and max).
    correction_grid : np.ndarray, shape (n_z_nodes,)
        Correction factor >= 1 at each node.
    """
    # Step 1: empirical completeness limit (cheap, vectorised)
    z_limit_grid, mass_limit_grid = compute_smf_magnitude_limit_empirical_grid(
        survey_zs, survey_stellar_masses, n_bins=n_mass_bins
    )

    # Step 2: evaluate the correction factor at each z node (expensive — done once)
    survey_zs = np.asarray(survey_zs)
    z_corr_grid = np.linspace(survey_zs.min(), survey_zs.max(), n_z_nodes)
    correction_grid = np.empty(n_z_nodes)

    for i, z in enumerate(z_corr_grid):
        correction_grid[i] = stellar_mass_correction_factor(
            z,
            z_limit_grid,
            mass_limit_grid,
            phi_star1=phi_star1,
            phi_star2=phi_star2,
            log_M_star=log_M_star,
            alpha1=alpha1,
            alpha2=alpha2,
        )

    return z_corr_grid, correction_grid


@njit
def apply_smf_correction(zs, z_corr_grid, correction_grid):
    """
    Return per-galaxy correction factors by interpolating the precomputed grid.

    This is the fast, call-many-times counterpart to build_smf_correction_grid.
    Redshifts outside the grid range are clamped to the nearest edge value
    (standard np.interp behaviour).

    Parameters
    ----------
    zs : array-like, shape (N,)
        Redshifts of the galaxies you want to correct.
    z_corr_grid : np.ndarray
        Redshift nodes returned by build_smf_correction_grid.
    correction_grid : np.ndarray
        Correction factors returned by build_smf_correction_grid.

    Returns
    -------
    np.ndarray, shape (N,)
        Correction factor >= 1 for each galaxy.
    """
    return np.interp(np.asarray(zs), z_corr_grid, correction_grid)



# ──────────────────────────────────────────────────────────────────────────────
# Group centres and stellar-mass totals
# ──────────────────────────────────────────────────────────────────────────────
@njit(cache=True)
def sort_and_build_segments(group_ids):
    """
    Sort galaxies by group id and return contiguous segments, one per group.

    Returns
    -------
    order : indices that sort group_ids
    unique_gids : group id of each segment (n_groups,)
    starts, ends : segment bounds into `order` (ends exclusive)
    """
    n = group_ids.size
    order = np.argsort(group_ids)
    gid_sorted = group_ids[order]

    if n == 0:
        empty = np.empty(0, np.int64)
        return order, empty, empty, empty

    n_groups = 1
    for i in range(1, n):
        if gid_sorted[i] != gid_sorted[i - 1]:
            n_groups += 1

    starts = np.empty(n_groups, np.int64)
    ends = np.empty(n_groups, np.int64)
    unique_gids = np.empty(n_groups, np.int64)

    gi = 0
    starts[0] = 0
    unique_gids[0] = gid_sorted[0]
    for i in range(1, n):
        if gid_sorted[i] != gid_sorted[i - 1]:
            ends[gi] = i
            gi += 1
            starts[gi] = i
            unique_gids[gi] = gid_sorted[i]
    ends[gi] = n
    return order, unique_gids, starts, ends


@njit(cache=True)
def calculate_iterative_centre_idx(ra_deg, dec_deg, weights):
    """
    Iteratively remove the member furthest from the weighted centre (on the
    unit sphere) until two remain, then return the local index of the more
    heavily weighted of those two.
    """
    n = ra_deg.size
    if n == 0:
        return -1
    if n == 1:
        return 0

    coords = np.empty((n, 3), dtype=np.float64)
    for i in range(n):
        v = spherical_to_cartesian(ra_deg[i], dec_deg[i], 1.0)
        coords[i, 0] = v[0]
        coords[i, 1] = v[1]
        coords[i, 2] = v[2]

    alive = np.ones(n, dtype=np.bool_)
    alive_count = n
    while alive_count > 2:
        wsum = 0.0
        cx = 0.0
        cy = 0.0
        cz = 0.0
        for i in range(n):
            if alive[i]:
                w = weights[i]
                wsum += w
                cx += coords[i, 0] * w
                cy += coords[i, 1] * w
                cz += coords[i, 2] * w
        if wsum <= 0.0:
            break
        cx /= wsum
        cy /= wsum
        cz /= wsum

        max_d = -1.0
        max_i = -1
        for i in range(n):
            if alive[i]:
                dx = coords[i, 0] - cx
                dy = coords[i, 1] - cy
                dz = coords[i, 2] - cz
                d = dx * dx + dy * dy + dz * dz
                if d > max_d:
                    max_d = d
                    max_i = i
        if max_i < 0:
            break
        alive[max_i] = False
        alive_count -= 1

    best_i = -1
    best_w = -np.inf
    for i in range(n):
        if alive[i] and weights[i] > best_w:
            best_w = weights[i]
            best_i = i
    return best_i


@njit(parallel=True)
def get_group_centres(stellar_mass, ra, dec, z, group_ids, centre_definition_code):
    """
    Compute group centres, total stellar masses and multiplicities.

    Parameters
    ----------
    stellar_mass : ndarray (n_galaxies,)
        Linear stellar mass of each galaxy.
    ra, dec, z : ndarray (n_galaxies,)
        Galaxy positions and redshifts.
    group_ids : ndarray (n_galaxies,)
        Current group id of each galaxy.
    centre_definition_code : int
        0 = most massive galaxy (BCG), 1 = iterative stellar-mass-weighted centre.

    Returns
    -------
    unique_gids, centre_ra, centre_dec, centre_z, group_stellar_mass,
    group_sizes, centre_galaxy_idx : ndarrays (n_groups,)
    """
    order, unique_gids, starts, ends = sort_and_build_segments(group_ids)
    n_groups = unique_gids.size

    centre_ra = np.empty(n_groups, np.float64)
    centre_dec = np.empty(n_groups, np.float64)
    centre_z = np.empty(n_groups, np.float64)
    group_stellar_mass = np.empty(n_groups, np.float64)
    group_sizes = np.empty(n_groups, np.int64)
    centre_idx = np.empty(n_groups, np.int64)

    for g in prange(n_groups):
        s = starts[g]
        e = ends[g]
        n_members = e - s
        group_sizes[g] = n_members

        sm_sum = 0.0
        best_sm = -np.inf
        best_j = order[s]
        for k in range(s, e):
            j = order[k]
            sm = stellar_mass[j]
            sm_sum += sm
            if sm > best_sm:
                best_sm = sm
                best_j = j

        if centre_definition_code == 1 and n_members > 2:
            m_ra = np.empty(n_members, np.float64)
            m_dec = np.empty(n_members, np.float64)
            m_sm = np.empty(n_members, np.float64)
            for k in range(n_members):
                j = order[s + k]
                m_ra[k] = ra[j]
                m_dec[k] = dec[j]
                m_sm[k] = stellar_mass[j]
            local = calculate_iterative_centre_idx(m_ra, m_dec, m_sm)
            if local >= 0:
                best_j = order[s + local]

        centre_idx[g] = best_j
        centre_ra[g] = ra[best_j]
        centre_dec[g] = dec[best_j]
        centre_z[g] = z[best_j]
        group_stellar_mass[g] = sm_sum

    return (
        unique_gids,
        centre_ra,
        centre_dec,
        centre_z,
        group_stellar_mass,
        group_sizes,
        centre_idx,
    )
