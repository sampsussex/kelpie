import numpy as np
from numba import njit, prange, types
from numba.typed import List
from .cosmology import (
    get_all_comoving_distance_parallel,
    find_all_spherical_to_cartesian,
    comoving_angles2projected_sep,
    spherical_to_cartesian,
)
from .group_probability import find_p_M_precomputed, precompute_group_properties

int64_1d = types.int64[:]
float64_1d = types.float64[:]


@njit(parallel=True)
def _score_group_chunk(
    chunk, galaxy_tree, group_coords, group_r_ball,
    galaxy_ra, galaxy_dec, galaxy_z, galaxy_completeness,
    group_ra, group_dec, group_z, group_rs, group_delta_bar, group_sigma_sqr,
    group_comoving_distance, omega_matter, completeness_coefficient,
    cand_out, prob_out,
):
    """
    Phase A of the membership update: for each group index in ``chunk`` (in
    parallel), find candidate galaxies within the group's search radius and
    compute their completeness-weighted membership probabilities.

    None of this depends on the order groups are processed in, so it can run
    in parallel. Results go into the preallocated typed lists ``cand_out`` /
    ``prob_out`` (one slot per chunk entry, disjoint writes).
    """
    for k in prange(chunk.shape[0]):
        g = chunk[k]
        idx = galaxy_tree.query_radius(group_coords[g:g + 1], r=group_r_ball[g], return_sorted=False)[0]
        n = idx.shape[0]
        probs = np.empty(n, dtype=np.float64)
        for j in range(n):
            gi = idx[j]
            sep = comoving_angles2projected_sep(
                galaxy_ra[gi], galaxy_dec[gi], group_ra[g], group_dec[g], group_comoving_distance[g]
            )
            p_m = find_p_M_precomputed(
                sep, group_z[g], galaxy_z[gi],
                group_rs[g], group_delta_bar[g], group_sigma_sqr[g], omega_matter
            )
            probs[j] = p_m * (1.0 / galaxy_completeness[gi] ** completeness_coefficient)
        cand_out[k] = idx
        prob_out[k] = probs


@njit
def _assign_group_chunk(
    chunk, cand_list, prob_list, central_galaxy_indices, group_ids, group_halo_mass,
    group_id_to_idx, threshold_alpha,
    updated_galaxy_group_id, updated_is_central, updated_is_satellite,
):
    """
    Phase B: walk the chunk's groups in order (descending halo mass) and
    assign members using the precomputed probabilities. This is the
    order-dependent part, so it stays sequential; it is only comparisons.
    """
    for k in range(chunk.shape[0]):
        group_idx = chunk[k]
        central_idx = central_galaxy_indices[group_idx]
        if updated_is_satellite[central_idx]:
            continue
        flat_indices = cand_list[k]
        probs = prob_list[k]
        for j in range(flat_indices.shape[0]):
            neighbor_idx = flat_indices[j]
            prob = probs[j]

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

            if prob > threshold_alpha:
                updated_galaxy_group_id[neighbor_idx] = group_ids[group_idx]
                updated_is_satellite[neighbor_idx] = True
                if updated_is_central[neighbor_idx]:
                    updated_is_central[neighbor_idx] = False


@njit
def update_group_membership_halofinder_gridded(
    galaxy_ra, galaxy_dec, galaxy_z, galaxy_completeness, galaxy_group_id,
    group_ids, group_ra, group_dec, group_z, group_halo_mass, group_n_members,
    galaxy_tree, is_central, is_satellite, threshold_alpha, threshold_beta, completeness_coefficient,
    omega_matter, h, active_group_ids, use_active_groups,
    logM_grid, z_grid, rs_grid, delta_bar_grid, sigma_sqr_grid,
    r200_factor=3.0, n_sigma=5.0, max_pairs_per_chunk=4_000_000,
):
    """
    Update group membership for all galaxies using the halo finder algorithm.

    Groups are processed in descending halo mass, in chunks. For each chunk:

    * phase A (parallel over groups): KD-tree search and membership
      probabilities for every candidate galaxy;
    * phase B (sequential, in mass order): assign galaxies to groups.

    Phase A does not depend on the order groups are processed in, so the
    result is identical to processing groups one at a time. Chunks are sized
    adaptively so that at most about ``max_pairs_per_chunk`` (group, candidate)
    pairs are held at once (~16 bytes each), which bounds memory regardless of
    catalogue size.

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
        Number of members in each group (unused; kept for API stability)
    galaxy_tree : KDTree
        KDTree built from galaxy positions
    is_central, is_satellite : ndarray (n_galaxies,)
        Boolean arrays indicating central/satellite status
    threshold_alpha, threshold_beta : float
        Probability threshold and velocity-dispersion scaling
    completeness_coefficient : float
        Exponent for completeness weighting
    omega_matter, h : float
        Cosmology
    active_group_ids : ndarray (n_active_groups,)
        IDs of groups to process (if use_active_groups is True)
    use_active_groups : bool
        Whether to restrict processing to active groups
    logM_grid, z_grid, rs_grid, delta_bar_grid, sigma_sqr_grid : ndarray
        Precomputed lookup grids
    r200_factor : float, optional
        Transverse search reach in units of R200 (default 3.0)
    n_sigma : float, optional
        Line-of-sight search reach in units of sigma (default 5.0)
    max_pairs_per_chunk : int, optional
        Memory budget, in (group, candidate) pairs held at once.

    Returns
    -------
    updated_galaxy_group_id, updated_is_central, updated_is_satellite : ndarray (n_galaxies,)
    """
    n_galaxies = len(galaxy_ra)
    n_groups = len(group_ids)

    updated_galaxy_group_id = galaxy_group_id.copy()
    updated_is_central = is_central.copy()
    updated_is_satellite = is_satellite.copy()

    max_group_id = np.max(group_ids)
    group_id_to_idx = np.full(max_group_id + 1, -1, dtype=np.int64)
    for idx in range(n_groups):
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
    else:
        active_group_mask = np.ones(max_group_id + 1, dtype=np.bool_)

    # Groups to process, in mass order. Groups without a central, or whose
    # central is already a satellite, are always skipped, so drop them now
    # rather than scoring their candidates.
    keep = np.zeros(n_groups, dtype=np.bool_)
    n_keep = 0
    for i in range(n_groups):
        group_idx = sorted_group_indices[i]
        c = central_galaxy_indices[group_idx]
        if active_group_mask[group_ids[group_idx]] and c >= 0 and not updated_is_satellite[c]:
            keep[i] = True
            n_keep += 1
    groups_to_process = np.empty(n_keep, dtype=np.int64)
    w = 0
    for i in range(n_groups):
        if keep[i]:
            groups_to_process[w] = sorted_group_indices[i]
            w += 1

    (group_rs, group_delta_bar, group_sigma_sqr,
     group_r200, group_r_ball) = precompute_group_properties(
        group_halo_mass, group_z, logM_grid, z_grid,
        rs_grid, delta_bar_grid, sigma_sqr_grid,
        h, omega_matter, r200_factor, n_sigma, threshold_beta,
    )
    group_comoving_distance = get_all_comoving_distance_parallel(group_z, omega_matter)
    group_coords = find_all_spherical_to_cartesian(group_ra, group_dec, group_comoving_distance)

    # Adaptive chunking: start small (the most massive groups come first and
    # have the most candidates), then size each chunk from the pairs per group
    # seen so far, so roughly max_pairs_per_chunk pairs are in memory at once.
    chunk_size = 1024
    start = 0
    while start < n_keep:
        stop = min(start + chunk_size, n_keep)
        chunk = groups_to_process[start:stop]
        n_chunk = chunk.shape[0]

        cand_list = List.empty_list(int64_1d)
        prob_list = List.empty_list(float64_1d)
        for _ in range(n_chunk):
            cand_list.append(np.empty(0, dtype=np.int64))
            prob_list.append(np.empty(0, dtype=np.float64))

        _score_group_chunk(
            chunk, galaxy_tree, group_coords, group_r_ball,
            galaxy_ra, galaxy_dec, galaxy_z, galaxy_completeness,
            group_ra, group_dec, group_z, group_rs, group_delta_bar, group_sigma_sqr,
            group_comoving_distance, omega_matter, completeness_coefficient,
            cand_list, prob_list,
        )
        _assign_group_chunk(
            chunk, cand_list, prob_list, central_galaxy_indices, group_ids, group_halo_mass,
            group_id_to_idx, threshold_alpha,
            updated_galaxy_group_id, updated_is_central, updated_is_satellite,
        )

        n_pairs = 0
        for k in range(n_chunk):
            n_pairs += cand_list[k].shape[0]
        per_group = max(n_pairs / n_chunk, 1.0)
        chunk_size = max(64, min(int(max_pairs_per_chunk / per_group), 1 << 20))
        start = stop

    return updated_galaxy_group_id, updated_is_central, updated_is_satellite


@njit
def stellar2halo_mass_li(group_stellar_mass, h, A=2.72, alpha=1.04):
    """
    Halo mass from group stellar mass, inverting the Li et al. (2024,
    arXiv:2411.03152, eq. 22) stellar-to-halo mass relation for M200m:

        log M*_grp [h70^-2 Msun] = 11.8 + log A + alpha * log(M_h / 10^14.15 h70^-1 Msun)

    with h70 = h / 0.7. Defaults are the paper's best fit (A = 2.72,
    alpha = 1.04; the medians are 2.36 and 1.02).

    Parameters
    ----------
    group_stellar_mass : array
        Group stellar mass in Msun, for Hubble parameter ``h`` (linear).
    h : float
        Dimensionless Hubble parameter the stellar masses were computed with.

    Returns
    -------
    array
        log10 halo mass M200m in Msun/h.
    """
    # stellar mass in Msun (scales as h^-2) -> h70^-2 Msun units used by the paper
    log_ms_h70 = np.log10(group_stellar_mass) + 2.0 * np.log10(h / 0.7)
    log_mh_h70 = 14.15 + (log_ms_h70 - 11.8 - np.log10(A)) / alpha
    # halo mass in h70^-1 Msun -> Msun/h: M[Msun/h] = M[h70^-1 Msun] * 0.7, independent of h
    return log_mh_h70 + np.log10(0.7)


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
        Redshifts and log10(M/M_sun) for all galaxies in the survey, in the
        h = 0.7 units of the Driver+22 stellar mass function (h70^-2 Msun).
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
