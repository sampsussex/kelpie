import numpy as np
from numba import njit, prange


@njit
def Hubble(z, omega_matter):
    """Get the Hubble parameter at redshift z.

    Flat LCDM Cosmology specified in global variables.
    In units of km/s/Mpc h^-1.

    Parameters:
        z (float): redshift
        omega_matter (float): Matter density parameter at z=0
        Returns:
        float: Hubble parameter at redshift z in km/s/Mpc h^-1
    """
    omega_lambda = 1.0 - omega_matter
    return 100.0 * np.sqrt(omega_matter * (1.0 + z) ** 3 + omega_lambda)


@njit
def inverse_hubble(z, omega_matter):
    """Get the inverse Hubble parameter at redshift z.

    Flat LCDM Cosmology specified in global variables.
    In units of Mpc/km/s.

    Parameters:
        z (float): redshift
        omega_matter (float): Matter density parameter at z=0
        Returns:
        float: Inverse Hubble parameter at redshift z in Mpc/km/s h^-1
    """

    return 1.0 / Hubble(z, omega_matter)


@njit
def simpson_integrate_inv_hubble(func, a, b, n, omega_matter):
    if n % 2 == 1:
        n += 1

    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = np.zeros(n + 1)

    for i in range(n + 1):
        y[i] = func(x[i], omega_matter)  # pass omega_matter explicitly

    result = y[0] + y[n]

    for i in range(1, n, 2):
        result += 4 * y[i]

    for i in range(2, n, 2):
        result += 2 * y[i]

    return result * h / 3


@njit
def comoving_distance(z, omega_matter):
    """
    Get the comoving distance at redshift z. Flat LCDM Cosmology specified in global variables.


    Parameters:
        z (float): redshift
        omega_matter (float): Matter density parameter at z=0

    Returns:
        float: Comoving distance in Mpc h^-1
    """
    C = 299792.458  # km/s
    integral_result = simpson_integrate_inv_hubble(
        inverse_hubble, 0.0, z, 1000, omega_matter
    )
    return C * integral_result


@njit
def get_all_comoving_distance(z_array, omega_matter):
    """
    Get all the comoving distance at redshift z of an array. Flat LCDM Cosmology specified in global variables.


    Parameters:
        z array(float): redshift
        omega_matter (float): Matter density parameter at z=0

    Returns:
        array(float): Comoving distance in Mpc h^-1
    """

    dms = np.zeros(len(z_array))
    for i in range(len(z_array)):
        dms[i] = comoving_distance(z_array[i], omega_matter)
    return dms


@njit(parallel=True)
def get_all_comoving_distance_parallel(z_array, omega_matter):
    """Same as get_all_comoving_distance, computed in parallel over the array."""
    n = len(z_array)
    dms = np.zeros(n)
    for i in prange(n):
        dms[i] = comoving_distance(z_array[i], omega_matter)
    return dms


@njit
def angular_sep(ra1, dec1, ra2, dec2):
    """
    Get the angular seperation between 2 RA/Dec coordinate pairs.


    Parameters:
        ra1 (float): Right ascension in degrees of 1st object
        dec1 (float): Declination in degrees of 1st object
        ra2 (float): Right ascension in degrees of 2nd object
        dec2 (float): Declination in degrees of 2nd object

    Returns:
        float: Angular seperation in degrees
    """

    d_ra = np.radians(ra2 - ra1)
    d_dec = np.radians(dec2 - dec1)
    dec1 = np.radians(dec1)
    dec2 = np.radians(dec2)

    a = np.sin(d_dec / 2.0) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin(d_ra / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(a))
    return np.degrees(c)


@njit
def find_projected_separation(ra1, dec1, ra2, dec2, z1, omega_matter):
    """
    Get the projected seperation between 2 RA/Dec coordinate pairs at a given z.


    Parameters:
        ra1 : float
            Right ascension in degrees of 1st object
        dec1 : float
            Declination in degrees of 1st object
        ra2 : float
            Right ascension in degrees of 2nd object
        dec2 : float
            Declination in degrees of 2nd object
        z1 : float
            Redshift of the 1st object

    Returns:
        float: Projected seperation in Mpc h ^-1
    """

    return np.radians(angular_sep(ra1, dec1, ra2, dec2)) * comoving_distance(
        z1, omega_matter
    )  # in Mpc h^-1


@njit
def comoving_angles2projected_sep(ra1, dec1, ra2, dec2, comoving_distance):
    """
    Get the projected seperation between 2 RA/Dec coordinate pairs at a given z.


    Parameters:
        ra1 : float
            Right ascension in degrees of 1st object
        dec1 : float
            Declination in degrees of 1st object
        ra2 : float
            Right ascension in degrees of 2nd object
        dec2 : float
            Declination in degrees of 2nd object
        comoving_distance : float
            Comoving distance to the 1st object
    """

    return np.radians(angular_sep(ra1, dec1, ra2, dec2)) * comoving_distance


@njit
def find_delta_z(z_group, z_gal):
    """
    Find the delta between 2 redshifts

    Parameters:
        z_group (float): Redshift of group (or 1st source)
        z_gal (float): Redshift of galaxy (or 2nd source)

    Returns:
        float: Redshift delta.
    """
    return z_gal - z_group


@njit
def spherical_to_cartesian(ra, dec, comoving_distance):
    """
    Convert a single point from spherical coordinates to 3D Cartesian coordinates.

    Parameters:
    ----------
    ra : float
        Right ascension in degrees
    dec : float
        Declination in degrees
    comoving_distance : float
        Comoving distance

    Returns:
    -------
    numpy.ndarray
        1D array with x, y, z coordinates in Mpc h^-1
    """
    ra_rad = np.deg2rad(ra)
    dec_rad = np.deg2rad(dec)

    x = comoving_distance * np.cos(dec_rad) * np.cos(ra_rad)
    y = comoving_distance * np.cos(dec_rad) * np.sin(ra_rad)
    z_coord = comoving_distance * np.sin(dec_rad)

    # Return a 1D array with 3 elements for a single point
    result = np.zeros(3)
    result[0] = x
    result[1] = y
    result[2] = z_coord
    return result


@njit
def find_all_spherical_to_cartesian(ra, dec, comoving_distance):
    """
    Convert arrays of spherical coordinates to 3D Cartesian coordinates.

    Parameters:
    ----------
    ra : array-like
        Right ascension in degrees
    dec : array-like
        Declination in degrees
    comoving_distance : array-like
        Comoving distances

    Returns:
    -------
    numpy.ndarray
        Array of shape (n, 3) with x, y, z coordinates in Mpc h^-1 for n points
    """
    n = len(ra)
    all_coords = np.zeros((n, 3))

    for i in range(n):
        all_coords[i, 0] = (
            comoving_distance[i]
            * np.cos(np.deg2rad(dec[i]))
            * np.cos(np.deg2rad(ra[i]))
        )
        all_coords[i, 1] = (
            comoving_distance[i]
            * np.cos(np.deg2rad(dec[i]))
            * np.sin(np.deg2rad(ra[i]))
        )
        all_coords[i, 2] = comoving_distance[i] * np.sin(np.deg2rad(dec[i]))

    return all_coords


@njit
def cartesian_to_spherical(x, y, z):
    """
    Convert Cartesian coordinates to spherical coordinates.

    Parameters:
    ----------
    x : float
        X coordinate
    y : float
        Y coordinate
    z : float
        Z coordinate

    Returns:
    -------
    tuple
        (ra, dec, r) where ra and dec are in degrees and r is in the same units as the input coordinates.
    """
    r = np.sqrt(x**2 + y**2 + z**2)
    ra = np.degrees(np.arctan2(y, x)) % 360  # Ensure RA is in [0, 360)
    dec = np.degrees(np.arcsin(z / r))
    return ra, dec, r


@njit
def get_all_cartesian_to_spherical(xs, ys, zs):
    """
    Convert arrays of Cartesian coordinates to spherical coordinates.

    Parameters:
    ----------
    xs : array-like
        X coordinates
    ys : array-like
        Y coordinates
    zs : array-like
        Z coordinates

    Returns:
    -------
    tuple
        (ra_array, dec_array, r_array) where ra and dec are in degrees and r is in the same units as the input coordinates.
    """
    n = len(xs)
    ra_array = np.zeros(n)
    dec_array = np.zeros(n)
    r_array = np.zeros(n)

    for i in range(n):
        r_array[i] = np.sqrt(xs[i] ** 2 + ys[i] ** 2 + zs[i] ** 2)
        ra_array[i] = np.degrees(np.arctan2(ys[i], xs[i])) % 360
        dec_array[i] = np.degrees(np.arcsin(zs[i] / r_array[i]))

    return ra_array, dec_array, r_array


@njit
def find_rho_crit(z, omega_matter):
    """Calculate the critical density at redshift z. Units are in M_sun h^-2 / Mpc^3.
    Parameters:
    ----------
    z : float
        Redshift
    omega_matter : float
        Matter density parameter at z=0
    Returns:
    -------
    float
        Critical density at redshift z in M_sun h^-2 / Mpc^3 
    """
    G = 4.300917270036279e-09  # G constant in (km/s)^2 Mpc/M_sun
    return 3.0 * Hubble(z, omega_matter) ** 2 / (8.0 * np.pi * G)


@njit
def find_Om(z, omega_matter):
    """Calculate the matter density parameter at redshift z."""
    omega_lambda = 1.0 - omega_matter
    return omega_matter * (1 + z) ** 3 / (omega_matter * (1 + z) ** 3 + omega_lambda)
