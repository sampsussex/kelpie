import numpy as np
import matplotlib.pyplot as plt
import scipy.optimize
from hmf import MassFunction
from hmf import cosmo
from astropy.cosmology import FlatLambdaCDM
import logging
from numba import njit, prange
from cosmo_funcs import (
    distance_modulus,
    get_all_comoving_volumes,
    absolute_magnitude_limit,
)


@njit
def simpson_integrate_with_params(a, b, phi_star, M_star, alpha, n=1000):
    """Simpson's rule integration with parameters passed directly"""
    if n % 2 == 1:
        n += 1  # Ensure n is even
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = np.zeros(n + 1)
    for i in range(n + 1):
        y[i] = robotham_11_func(x[i], phi_star, M_star, alpha)
    result = y[0] + y[n]
    for i in range(1, n, 2):
        result += 4 * y[i]
    for i in range(2, n, 2):
        result += 2 * y[i]
    return result * h / 3


@njit
def robotham_11_func(M, phi_star, M_star, alpha):
    """Fixed numba function with proper parameters"""
    return (
        10 ** (-0.4 * M)
        * 0.4
        * np.log(10)
        * phi_star
        * (10 ** (0.4 * (M_star - M))) ** (alpha + 1)
        * np.exp(-(10 ** (0.4 * (M_star - M))))
    )


@njit
def luminosity_correction_factor(m_lim, z, phi_star, M_star, alpha, omega_matter, h):
    """Numba-compiled function using custom Simpson's rule integration
    Parameters:
        m_lim (float): Apparent magnitude limit of the survey
        z (float): Redshift at which to compute the correction
        phi_star (float): Schechter function parameter
        M_star (float): Schechter function parameter
        alpha (float): Schechter function parameter
        omega_matter (float): Matter density parameter at z=0
        h (float): Dimensionless Hubble parameter
    Returns:
        float: Luminosity correction factor"""

    lf_M_lim = absolute_magnitude_limit(z, m_lim, omega_matter, h)

    # Use Simpson's rule integration with parameters passed directly
    int_lf_total = simpson_integrate_with_params(-30.0, -14.0, phi_star, M_star, alpha)
    int_lf_to_lim = simpson_integrate_with_params(
        -30.0, lf_M_lim, phi_star, M_star, alpha
    )

    return 1.04 * int_lf_total / int_lf_to_lim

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
    z_smf_correction_grid, stellarmass_smf_correction_grid,
    ):
    stellarmass_correction_factors = np.zeros_like(zs)
    for i in prange(len(zs)):
        stellarmass_correction_factors[i] = stellar_mass_correction_factor(
            zs[i], z_smf_correction_grid, stellarmass_smf_correction_grid)

    return stellarmass_correction_factors
   # phi_star1=10**(-2.437+0.0807), phi_star2=10**(-3.201+0.0807), log_M_star=10.745, alpha1=-0.466, alpha2=-1.530,


def generate_hmf(hmf_z, m_min, m_max, dlog10m, h, omega_matter):
    """Generate the halo mass function at a given redshift.
    Parameters:
        hmf_z (float): Redshift at which to compute the HMF
        m_min (float): Minimum halo mass in log10(Msun/h)
        m_max (float): Maximum halo mass in log10(Msun/h)
        dlog10m (float): Mass bin width in dex
        h (float): Dimensionless Hubble parameter
        omega_matter (float): Matter density parameter
    Returns:
        tuple: (halo_masses, dn_dlogM) where halo_masses is an array of
            log10 halo masses and dn_dlogM is the differential number density
    """

    astropy_cosmo = FlatLambdaCDM(H0=h * 100, Om0=omega_matter)
    hmf_cosmo = cosmo.Cosmology(cosmo_model=astropy_cosmo)
    mf = MassFunction(z=hmf_z, Mmin=m_min, Mmax=m_max, dlog10m=dlog10m)
    return mf.m, mf.dndlog10m


@njit
def ddm(z, abs_mag_val, k_corr, survey_mag_lim, omega_matter, h):
    """
    Difference between apparent magnitude limit and absolute magnitude at redshift z.
    Parameters
    ----------
    z : float
        Redshift.
    abs_mag_val : float
        Absolute magnitude of the galaxy.
    k_corr_val : float
        K-correction value.
    survey_mag_lim : float
        Apparent magnitude limit of the survey.
    omega_matter : float
        Matter density parameter.
    h : float
        Dimensionless Hubble parameter.
    Returns
    -------
    float
        The difference between the survey magnitude limit and the computed apparent magnitude.

    """
    return survey_mag_lim - abs_mag_val - distance_modulus(z, omega_matter, h) - k_corr


@njit
def bisection_ddm(
    z_lo,
    z_hi,
    abs_mag_val,
    k_corr_val,
    survey_mag_lim,
    omega_matter,
    h,
    tol=1e-5,
    maxiter=100,
):
    """
    Simple bisection method to solve ddm(z) = 0 between [z_lo, z_hi].
    Parameters
    ----------
    z_lo : float
        Lower bound of redshift.
    z_hi : float
        Upper bound of redshift.
    mag_lim : float
        Apparent magnitude limit of the survey.
    abs_mag_val : float
        Absolute magnitude of the galaxy.
    k_corr_val : float
        K-correction value.
    survey_mag_lim : float
        Apparent magnitude limit of the survey.
    omega_matter : float
        Matter density parameter.
    h : float
        Dimensionless Hubble parameter.
    tol : float
        Tolerance for convergence.
    maxiter : int
        Maximum number of iterations.
    Returns
    -------
    float
        Redshift where ddm(z) = 0, or np.nan if no root is found in the interval.
    """
    f_lo = ddm(z_lo, abs_mag_val, k_corr_val, survey_mag_lim, omega_matter, h)
    f_hi = ddm(z_hi, abs_mag_val, k_corr_val, survey_mag_lim, omega_matter, h)

    if f_lo * f_hi > 0:
        return np.nan  # no root in [z_lo, z_hi]

    for _ in range(maxiter):
        mid = 0.5 * (z_lo + z_hi)
        f_mid = ddm(mid, abs_mag_val, k_corr_val, survey_mag_lim, omega_matter, h)
        if abs(f_mid) < tol or (z_hi - z_lo) < tol:
            return mid
        if f_lo * f_mid < 0:
            z_hi = mid
            f_hi = f_mid
        else:
            z_lo = mid
            f_lo = f_mid
    return 0.5 * (z_lo + z_hi)


@njit
def get_zlims(zs, abs_mags, k_corrs, z_max, survey_mag_lim, omega_matter, h):
    """
    Compute redshift limits for each galaxy.

    Parameters
    ----------
    zs : array
        Current redshifts of galaxies (lower bound for root finding).
    abs_mags : array
        Absolute magnitudes of galaxies.
    k_corrs : array
        K-corrections for galaxies.
    z_max : float
        Maximum redshift of the survey.
    survey_mag_lim : float
        Apparent magnitude limit of the survey.
    omega_matter : float
        Matter density parameter.
    h : float
        Dimensionless Hubble parameter.

    Returns
    -------
    zlim : array
        Observable redshift limits for each galaxy.
    """
    n = len(zs)
    zlim = np.zeros(n)

    for i in range(n):
        abs_val = abs_mags[i]
        k_val = k_corrs[i]

        # If still visible at z_max, vmax uses z_max
        if ddm(z_max, abs_val, k_val, survey_mag_lim, omega_matter, h) > 0.0:
            zlim[i] = z_max
        else:
            # Root should lie in [0, z_max] (if it exists)
            z_root = bisection_ddm(
                0.0, z_max, abs_val, k_val, survey_mag_lim, omega_matter, h
            )
            if np.isnan(z_root):
                # If no root, safest is zlim=zs (gives minimal vmax, avoids crushing phi)
                zlim[i] = zs[i]
            else:
                zlim[i] = z_root

    return zlim


@njit
def histogram_numba(x, bins, weights=None):
    """
    A simple implementation of histogram using Numba for speedup.
    Parameters
    ----------
    x : array
        Input data to be binned.
    bins : array
        Bin edges.
    weights : array, optional
        Weights for each data point.
    Returns
    -------
    counts : array
        Counts in each bin.
    """
    n_bins = len(bins) - 1
    counts = np.zeros(n_bins)

    for i in range(x.size):
        val = x[i]
        w = 1.0 if weights is None else weights[i]

        # skip values outside bin range (like np.histogram does)
        if val < bins[0] or val >= bins[-1]:
            continue

        # find bin index using linear search
        for j in range(n_bins):
            if bins[j] <= val < bins[j + 1]:
                counts[j] += w
                break

    return counts


@njit
def generate_empircal_lf(
    group_abs_mags,
    group_zs,
    bcg_abs_mags,
    bcg_k_corrs,
    survey_mag_lim,
    survey_area_fraction,
    omega_matter,
    h,
):
    """Generate empirical luminosity function using 1/Vmax method.
    Parameters
    ----------
    group_abs_mags : array
        Absolute magnitude of the groups.
    group_zs : array
        Redshifts of galaxies.
    bcg_abs_mags : array
        Absolute magnitudes of brightest cluster galaxies.
    bcg_k_corrs : array
        K-corrections for galaxies.
    survey_mag_lim : float
        Apparent magnitude limit of the survey.
    survey_area_fraction : float
        Fraction of the sky covered by the survey.
    omega_matter : float
        Matter density parameter.
    h : float
        Dimensionless Hubble parameter.
    Returns
    -------
    phi : array
        Luminosity function values in each magnitude bin.
    bins : array
        Magnitude bins.
    """
    abs_mag_max = np.max(group_abs_mags)
    abs_mag_min = np.min(group_abs_mags)
    z_max = np.max(group_zs)

    zlims = get_zlims(
        group_zs, bcg_abs_mags, bcg_k_corrs, z_max, survey_mag_lim, omega_matter, h
    )  # zs, abs_mags, k_corrs, z_max, survey_mag_lim

    # vs = survey_area_fraction * get_all_comoving_volumes(zs, omega_matter)

    vmaxs = survey_area_fraction * get_all_comoving_volumes(zlims, omega_matter)

    # v_vmaxs = vs / vmaxs

    bins = np.linspace(abs_mag_min, abs_mag_max, 50)

    phi = histogram_numba(group_abs_mags, bins=bins, weights=1.0 / vmaxs)
    return phi, bins


@njit
def integrate_lf(phi, bins, integral_mag_limit):
    """
    Integrate luminosity function down to mag_limit.
    Returns number density in h^3 Mpc^-3.
    Parameters
    ----------
    phi : array
        Luminosity function values in each magnitude bin.
    bins : array
        Magnitude bins.
    integral_mag_limit : float
        Absolute magnitude limit for integration.
    Returns
    -------
    float
        Integrated number density down to mag_limit in h^3 Mpc^-3.
    """
    # bins are ascending: bright (more negative) -> faint
    if integral_mag_limit <= bins[0]:
        return 0.0
    if integral_mag_limit >= bins[-1]:
        # integrate full range
        bin_widths = np.diff(bins)
        return np.sum(phi * bin_widths)

    bin_widths = np.diff(bins)

    idx = np.searchsorted(bins, integral_mag_limit) - 1
    if idx < 0:
        idx = 0
    if idx >= phi.size:
        idx = phi.size - 1

    # full bins strictly brighter than limit
    full_contrib = np.sum(phi[:idx] * bin_widths[:idx])

    # partial bin
    m_left = bins[idx]
    m_right = bins[idx + 1]
    frac = (integral_mag_limit - m_left) / (m_right - m_left)

    # constant within bin (histogram)
    partial_contrib = phi[idx] * (integral_mag_limit - m_left)

    return full_contrib + partial_contrib


@njit
def k_corr(zs):
    # K-correction from Robotham+11
    z_ref = 0
    Q_z_ref = 1.75
    z_p = 0.2
    N = 4
    a = [0.2085, 1.0226, 0.5237, 3.5902, 2.3843]

    k_corrs = np.zeros(len(zs))
    for j in range(len(zs)):
        zspec = zs[j]
        k_e = Q_z_ref * (zspec - z_ref)
        for i in range(N + 1):
            k_e += a[i] * ((zspec - z_p) ** i)
        k_corrs[j] = k_e
    return k_corrs

@njit
def linear_stellar_mass2halo_mass(stellar_masses, intercept, slope):
    """Simple linear relation between stellar mass and halo mass.
    Parameters:
    stellar_masses : array
        Stellar masses of galaxies in units of h^-1 Msun.
    intercept : float
        Intercept of the linear relation in log-log space.
    slope : float
        Slope of the linear relation in log-log space.
    Returns:
    halo_masses : array
        Estimated halo masses in units of log10(Msun/h).
    """
    halo_masses = np.empty_like(stellar_masses)
    for i in prange(len(stellar_masses)):
        halo_masses[i] = intercept + slope * np.log10(stellar_masses[i])
    return halo_masses


@njit
def stellar2halo_mass_van_kampen(group_stellar_mass_3_largest, h, A = 46.944, logM_A = 10.483, beta = 0.249, gamma = -0.601,):
    """Van Kampen+2026 relation between stellar mass and halo mass.
    Parameters:
    group_stellar_mass_3_largest : array
        Stellar mass of the 3 largest galaxies in each group in units of h^-1 Msun.
    A : float
        Normalization constant (default 46.944).
    logM_A : float
        Logarithm of the characteristic mass M_A in units of log10(Msun/h) (default 10.483).
    beta : float
        Slope of the low-mass end (default 0.249).
    gamma : float
        Slope of the high-mass end (default -0.601).
    h : float
        Dimensionless Hubble parameter.
    Returns:
    halo_masses : array
        Estimated halo masses in units of log10(Msun/h).
    """
    group_stellar_mass_3_largest = group_stellar_mass_3_largest / h  # Convert to Msun for the formula
    # Scale M_A by h to convert to M_sun
    h_factor = 0.7 / h # 0.7 is the h used in Van Kampen+2026, so we need to adjust for our h

    M_A = 10.0 ** logM_A * h_factor
    return np.log10((A * group_stellar_mass_3_largest * 
                    ((group_stellar_mass_3_largest/M_A)**beta+
                     (group_stellar_mass_3_largest/M_A)**gamma)) * h )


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