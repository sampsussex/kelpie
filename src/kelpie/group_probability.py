import numpy as np
from numba import njit, prange
from .cosmology import find_Om, find_rho_crit
from colossus.cosmology import cosmology
from colossus.halo import concentration
import warnings
import logging


@njit
def find_halo_r(halo_mass, z_group, omega_matter, delta_crit=200.0):
    """Calculate the radius of a halo given its mass and redshift.
    Parameters:
    ----------
    halo_mass : float
        Halo mass in units of log10(Msun/h)
    z_group : float
        Redshift of the group
    omega_matter : float
        Matter density parameter at z=0
    delta_crit : float, optional
        Critical density to use. Default is 200.
    Returns:
    -------
    float
        Radius of the halo in Mpc h -1
    """

    mass = 10.0 ** halo_mass
    return (
        3
        * mass
        / (
            4
            * np.pi
            * delta_crit
            * find_rho_crit(z_group, omega_matter)
            * find_Om(z_group, omega_matter)
        )
    ) ** (1 / 3)


@njit
def f_x(scale_radius, projected_sep):
    """Returns the NFW function f(x) for a given scale radius and projected separation."""
    x = projected_sep / scale_radius
    if abs(x - 1.0) < 1e-12:  # Avoid numerical issues of sqrt near 0.
        return 1 / 3
    elif x < 1:
        return (1 - np.log((1 + np.sqrt(1 - x**2)) / x) / np.sqrt(1 - x**2)) / (
            x**2 - 1
        )
    elif x > 1:
        return (1 - np.arctan(np.sqrt(x**2 - 1)) / np.sqrt(x**2 - 1)) / (x**2 - 1)


@njit
def find_delta_bar(halo_concentration, delta_crit=200.0):
    """Calculate delta_bar for NFW profile.
    Parameters:
    ----------
    halo_concentration : float
        Halo concentration ratio (dimensionless)
    delta_crit : float, optional
        Critical density to use. Default is 200.
    Returns:
        -------
    float
        Delta bar for NFW profile. Units are dimensionless.
    """
    return (
        delta_crit
        * halo_concentration**3
        / (
            3 * (np.log(1 + halo_concentration)
            - halo_concentration / (1 + halo_concentration)
            )
        )
    )


# ──────────────────────────────────────────────────────────────────────────────
# Dilogarithm, numba-compatible
# ──────────────────────────────────────────────────────────────────────────────
@njit
def _li2_series(y):
    """Li2(y) power series; accurate for 0 <= y <= 0.5."""
    total = 0.0
    term = 1.0
    for n in range(1, 80):
        term *= y
        total += term / (n * n)
    return total


@njit
def _li2_01(y):
    """Li2(y) for 0 <= y < 1."""
    if y <= 0.5:
        return _li2_series(y)
    return (np.pi ** 2 / 6.0
            - np.log(y) * np.log(1.0 - y)
            - _li2_series(1.0 - y))


@njit
def dilog_neg(x):
    """Li2(-x) for x >= 0, via Landen transform Li2(-x) = -ln^2(1+x)/2 - Li2(x/(1+x))."""
    if x <= 0.0:
        return 0.0
    return -0.5 * np.log(1.0 + x) ** 2 - _li2_01(x / (1.0 + x))


# ──────────────────────────────────────────────────────────────────────────────
# LM01 radial dispersion, closed form
# ──────────────────────────────────────────────────────────────────────────────
@njit
def sigma_r_sqr_nfw(x, pref):
    """
    Isotropic radial velocity dispersion of an NFW halo, LM01 eq. (14).

    Parameters
    ----------
    x : float
        Radius in units of the scale radius, x = r/rs.
    pref : float
        G * M_v / (rs * g_c), with g_c = ln(1+c) - c/(1+c).

    Returns
    -------
    float
        sigma_r^2(x) in the units of `pref` (e.g. (km/s)^2).
    """
    lx = np.log(1.0 + x)
    bracket = (np.pi ** 2
               - np.log(x)
               - 1.0 / x
               - 1.0 / (1.0 + x) ** 2
               - 6.0 / (1.0 + x)
               + (1.0 + 1.0 / x ** 2 - 4.0 / x - 2.0 / (1.0 + x)) * lx
               + 3.0 * lx * lx
               + 6.0 * dilog_neg(x))
    return 0.5 * pref * x * (1.0 + x) ** 2 * bracket


# ──────────────────────────────────────────────────────────────────────────────
# Mass-weighted 1D dispersion
# ──────────────────────────────────────────────────────────────────────────────
@njit
def find_sigma_sqr_jeans(halo_mass, c_dm, halo_r,
                         n_steps=500):
    """
    Mass-weighted 1D (line-of-sight) velocity dispersion of an isotropic NFW
    halo from the Jeans equation, Lokas & Mamon (2001) eq. (14).

    For isotropic orbits sigma_los = sigma_r locally, so
        <sigma_los^2> = int_0^c sigma_r^2 rho s^2 ds / int_0^c rho s^2 ds
                      = int_0^c sigma_r^2 s/(1+s)^2 ds / g_c.

    Parameters
    ----------
    halo_mass : float
        log10(M200m / (Msun/h))
    c_dm : float
        DM halo concentration (c200m)
    halo_r : float
        R200m in physical Mpc/h
    n_steps : int
        Steps for the (now single) outer mass-weighting integral.

    Returns
    -------
    float
        <sigma_los^2> in (km/s)^2
    """
    G = 4.300917270036279e-09  # Mpc (km/s)^2 / Msun; h cancels for Msun/h, Mpc/h
    mass = 10.0 ** halo_mass
    rs = halo_r / c_dm
    g_c = np.log(1.0 + c_dm) - c_dm / (1.0 + c_dm)
    pref = G * mass / (rs * g_c)

    s_min = 1e-4
    ds = (c_dm - s_min) / n_steps
    num = 0.0
    for i in range(n_steps):
        s = s_min + (i + 0.5) * ds
        num += sigma_r_sqr_nfw(s, pref) * s / (1.0 + s) ** 2 * ds

    return num / g_c


# ══════════════════════════════════════════════════════════════════════════════
# Grid build — unchanged except the Jeans call (no more inner-integral steps)
# ══════════════════════════════════════════════════════════════════════════════

def build_lookup_grids(
    h,
    omega_matter,
    logM_range=(10.0, 16.0),
    z_range=(0.0, 1.0),
    n_mass=100,
    n_z=50,
    jeans_n_steps=500,
    conc_model="diemer19",
    conc_mdef="200m",
    cosmo=None,
    conc_range_warning=False,
    omega_baryon=None,
    sigma8=0.8150,
    ns=0.9653,
):
    """
    Build all lookup grids for the group finder.

    Note: `jeans_n_inner` is gone — the Jeans sigma now uses the LM01
    closed form, so there is no inner integral. This also makes the grid
    build substantially faster.

    The concentration-mass relation needs a full colossus cosmology. It is
    built from ``h`` and ``omega_matter`` plus ``omega_baryon`` (default
    0.02226 / h**2), ``sigma8`` and ``ns`` (Planck-like defaults). Passing a
    ``cosmo`` dict of colossus parameters overrides all of these.
    """

    # ── cosmology ────────────────────────────────────────────────────────────
    if cosmo is None:
        if omega_baryon is None:
            omega_baryon = 0.02226 / h**2
        cosmo_dic = {'flat': True, 'H0': h * 100, 'Om0': omega_matter,
                     'Ob0': omega_baryon, 'sigma8': sigma8, 'ns': ns}
        cosmo = cosmology.setCosmology('cosmo', **cosmo_dic)
    else:
        cosmo = cosmology.setCosmology('cosmo', **cosmo)

    # ── axes ─────────────────────────────────────────────────────────────────
    logM_grid = np.linspace(logM_range[0], logM_range[1], n_mass)
    z_grid = np.linspace(max(z_range[0], 1e-4), z_range[1], n_z)
    M_lin = 10.0 ** logM_grid

    rs_dm_grid = np.zeros((n_z, n_mass))
    delta_bar_dm_grid = np.zeros((n_z, n_mass))
    sigma_jeans_grid = np.zeros((n_z, n_mass))

    logging.info("Building lookup grids...")
    with warnings.catch_warnings():
        if not conc_range_warning:
            warnings.simplefilter("ignore")

        for j in range(n_z):
            z = z_grid[j]
            if j % 10 == 0:
                logging.debug(f"  z = {z:.3f}  ({j + 1}/{n_z})")

            c_dm_row = concentration.concentration(
                M_lin, conc_mdef, z,
                model=conc_model,
                range_warning=conc_range_warning,
            )

            for i in range(n_mass):
                logM = logM_grid[i]
                c_dm = float(c_dm_row[i])

                r200m = find_halo_r(logM, z, omega_matter)

                rs_dm_grid[j, i] = r200m / c_dm
                delta_bar_dm_grid[j, i] = find_delta_bar(c_dm)
                sigma_jeans_grid[j, i] = find_sigma_sqr_jeans(
                    logM, c_dm, r200m,
                    n_steps=jeans_n_steps,
                )

    return (
        logM_grid, z_grid, rs_dm_grid,
        delta_bar_dm_grid, sigma_jeans_grid,
    )

@njit
def find_grid_index(x_grid, x):
    """
    Find i such that x_grid[i] <= x <= x_grid[i+1].
    Clamps to valid interpolation range.
    Assumes x_grid is strictly increasing.

    Parameters
    ----------
    x_grid : ndarray
        Strictly increasing 1D grid
    x : float
        Query point

    Returns
    -------
    int
        Lower bound index
    """
    n = x_grid.shape[0]

    if x <= x_grid[0]:
        return 0
    if x >= x_grid[n - 1]:
        return n - 2

    lo = 0
    hi = n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if x_grid[mid] <= x:
            lo = mid
        else:
            hi = mid
    return lo


@njit
def interp2d_bilinear(x_grid, y_grid, values, x, y):
    """
    Bilinear interpolation on a regular 2D grid.

    Parameters
    ----------
    x_grid : ndarray (n_x,)
        Strictly increasing grid along x axis — log10(M200m / (Msun/h))
    y_grid : ndarray (n_y,)
        Strictly increasing grid along y axis — redshift
    values : ndarray (n_y, n_x)
        Grid values, shape (len(y_grid), len(x_grid))
    x : float
        Query point along x axis (halo mass)
    y : float
        Query point along y axis (redshift)

    Returns
    -------
    float
        Interpolated value at (x, y)
    """
    ix = find_grid_index(x_grid, x)
    iy = find_grid_index(y_grid, y)

    x0 = x_grid[ix]
    x1 = x_grid[ix + 1]
    y0 = y_grid[iy]
    y1 = y_grid[iy + 1]

    q00 = values[iy,     ix]
    q10 = values[iy,     ix + 1]
    q01 = values[iy + 1, ix]
    q11 = values[iy + 1, ix + 1]

    tx = (x - x0) / (x1 - x0)
    ty = (y - y0) / (y1 - y0)

    q0 = (1.0 - tx) * q00 + tx * q10
    q1 = (1.0 - tx) * q01 + tx * q11

    return (1.0 - ty) * q0 + ty * q1


@njit(parallel=True, cache=True)
def precompute_group_properties(
    group_halo_mass,
    group_z,
    logM_grid,
    z_grid,
    rs_grid,
    delta_bar_grid,
    sigma_sqr_grid,
    h,
    omega_matter,          # NEW: needed for R200m
    r200_factor,       # transverse reach in units of R200
    n_sigma,           # line-of-sight reach in units of sigma
    sigma_beta # Current tunable fudge factor
):
    """
    Precompute per-group NFW scalars AND the KDTree query-ball radius.

    R200m is computed inline (closed-form) rather than interpolated:
        R200m = (3 M / (4 pi * 200 * rho_m(z)))^(1/3)   [physical Mpc/h]
    with rho_m(z) = omega_matter * rho_crit_0 * (1+z)^3.

    Returns
    -------
    group_rs, group_delta_bar, group_sigma_sqr : ndarray (n_groups,)
    group_r200   : ndarray (n_groups,)   R200 [physical Mpc/h]
    group_r_ball : ndarray (n_groups,)   query radius [comoving Mpc/h]
    """
    n_groups        = len(group_halo_mass)
    group_rs        = np.zeros(n_groups, dtype=np.float64)
    group_delta_bar = np.zeros(n_groups, dtype=np.float64)
    group_sigma_sqr = np.zeros(n_groups, dtype=np.float64)
    group_r200      = np.zeros(n_groups, dtype=np.float64)
    group_r_ball    = np.zeros(n_groups, dtype=np.float64)

    H0         = 100.0 * h
    RHO_CRIT_0 = 2.775e11      # (Msun/h)/(Mpc/h)^3 -- h cancels in these units
    for i in prange(n_groups):                 # disjoint writes — race-free
        logM = group_halo_mass[i]
        zg   = group_z[i]

        rs        = interp2d_bilinear(logM_grid, z_grid, rs_grid,        logM, zg)
        delta_bar = interp2d_bilinear(logM_grid, z_grid, delta_bar_grid, logM, zg)
        sigma_sqr = interp2d_bilinear(logM_grid, z_grid, sigma_sqr_grid, logM, zg)
        sigma_sqr *= sigma_beta ** 2  # fudge factor for velocity dispersion

        # R200m inline (physical Mpc/h) — no grid, no interpolation error
        M     = 10.0 ** logM
        rho_m = omega_matter * RHO_CRIT_0 * (1.0 + zg) ** 3
        r200  = (3.0 * M / (4.0 * np.pi * 200.0 * rho_m)) ** (1.0 / 3.0)

        group_rs[i]        = rs
        group_delta_bar[i] = delta_bar
        group_sigma_sqr[i] = sigma_sqr
        group_r200[i]      = r200

        # comoving cylinder half-extents
        r_perp = r200_factor * r200 * (1.0 + zg)

        Ez = np.sqrt(omega_matter * (1.0 + zg) ** 3 + (1.0 - omega_matter))
        d_los = n_sigma * np.sqrt(sigma_sqr) * (1.0 + zg) / (100.0 * Ez)
        group_r_ball[i] = np.sqrt(r_perp * r_perp + d_los * d_los)

    return group_rs, group_delta_bar, group_sigma_sqr, group_r200, group_r_ball


@njit
def interpolate_group_properties(
    group_halo_mass,
    z_group,
    logM_grid,
    z_grid,
    rs_grid,
    delta_bar_grid,
    sigma_sqr_grid,
):
    """
    Interpolate all group-level properties once per group.
    Pass the returned scalars into find_p_M_precomputed for each galaxy.

    Parameters
    ----------
    group_halo_mass : float
        log10(M200m / (Msun/h))
    z_group : float
        Group redshift
    logM_grid, z_grid : ndarray
        Grid axes
    rs_grid, delta_bar_grid, sigma_sqr_grid : ndarray (n_z, n_mass)

    Returns
    -------
    rs : float
        Scale radius [physical Mpc/h]
    delta_bar : float
        NFW delta_bar
    sigma_sqr : float
        Velocity dispersion squared [(km/s)^2]
    """
    rs        = interp2d_bilinear(logM_grid, z_grid, rs_grid,        group_halo_mass, z_group)
    delta_bar = interp2d_bilinear(logM_grid, z_grid, delta_bar_grid, group_halo_mass, z_group)
    sigma_sqr = interp2d_bilinear(logM_grid, z_grid, sigma_sqr_grid, group_halo_mass, z_group)
    return rs, delta_bar, sigma_sqr


@njit
def find_p_M_precomputed(projected_sep_comoving, z_group, z_gal,
                         rs, delta_bar, sigma_sqr, omega_matter,):
    C, H0 = 299792.458, 100.0
    opz = 1.0 + z_group
    Ez  = np.sqrt(omega_matter * opz**3 + (1.0 - omega_matter))

    physical_sep = projected_sep_comoving / opz
    if physical_sep <= 0.0:
        return np.inf

    nfw_sigma = 2.0 * rs * delta_bar * f_x(rs, physical_sep)   # Sigma(R)/rho_bar [Mpc/h]

    p_v = (1.0 / np.sqrt(2.0 * np.pi * sigma_sqr)) * np.exp(-0.5 * (C * (z_gal - z_group) / opz) ** 2 / sigma_sqr)
    return H0 * Ez * nfw_sigma * p_v