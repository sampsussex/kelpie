"""
kelpie: an iterative halo-based galaxy group finder (Yang+05/07/21 style).

Two ways to run it:

1. As a package, through :class:`RedshiftCatalog`::

       from kelpie import RedshiftCatalog

       cat = RedshiftCatalog(ra, dec, redshift, stellar_mass, completeness=comp)
       cat.set_cosmology(h=0.6751, omega_matter=0.3121)
       cat.set_free_parameters(alpha=6.0, beta=2.3, completeness_coefficient=0.33)
       cat.run()
       cat.galaxy_groups   # astropy Table: galaxy_id, kelpie_group_id
       cat.groups          # astropy Table: one row per group

2. From a YAML config file::

       kelpie path/to/config.yaml          # console script
       python -m kelpie path/to/config.yaml

   or from Python: ``kelpie.run_from_config("config.yaml")``.
"""

import logging
from pathlib import Path

import numpy as np
import astropy.units as u
from astropy.cosmology import units as cu
from astropy.table import Column, Table
from numba_kdtree import KDTree

from .bijective_matching import s_score as _s_score
from .cosmology import find_all_spherical_to_cartesian, get_all_comoving_distance_parallel
from .group_membership import (
    apply_smf_correction,
    build_smf_correction_grid,
    get_group_centres,
    stellar2halo_mass_li,
    update_group_membership_halofinder_gridded,
)
from .group_probability import build_lookup_grids, find_halo_r
from .utils import ConfigReader

logger = logging.getLogger("kelpie")

# Let astropy parse the "littleh" unit used in the output tables (e.g. when
# reading saved parquet files back in).
u.add_enabled_units(cu)

# Output tables: (name, unit, description). These drive the column units and
# descriptions on `galaxy_groups` / `groups` and are mirrored in the README.
GALAXY_GROUP_COLUMNS = (
    ("galaxy_id", None, "Galaxy identifier, as given in the input catalogue (or 0..N-1 if none was given)."),
    ("kelpie_group_id", None, "Identifier of the kelpie group the galaxy belongs to; matches group_id in the group table. Isolated galaxies are groups of one."),
)
GROUP_COLUMNS = (
    ("group_id", None, "Group identifier; matches kelpie_group_id in the galaxy table."),
    ("centre_galaxy_id", None, "galaxy_id of the galaxy chosen as the group centre (most massive member for 'bcg', iterative stellar-mass-weighted centre for 'iter_centre')."),
    ("centre_ra", u.deg, "Right ascension of the group centre (J2000, the centre galaxy's position)."),
    ("centre_dec", u.deg, "Declination of the group centre (J2000, the centre galaxy's position)."),
    ("centre_redshift", u.dimensionless_unscaled, "Observed redshift of the centre galaxy."),
    ("halo_mass", u.Msun / cu.littleh, "Halo mass M200m (200 times the mean matter density) in Msun/h, from the stellar-to-halo mass relation; linear units."),
    ("halo_radius", u.Mpc / cu.littleh, "Halo radius R200m in physical (proper) Mpc/h, derived from halo_mass at centre_redshift."),
    ("group_stellar_mass", u.Msun, "Total stellar mass of the members in Msun (for the h given to set_cosmology, like the input masses), corrected for galaxies below the survey's stellar mass limit at centre_redshift; linear units."),
    ("multiplicity", None, "Number of member galaxies in the catalogue."),
)


def _table(columns, values):
    return Table([
        Column(values[name], name=name, unit=unit, description=description)
        for name, unit, description in columns
    ])

SHMR_METHODS = ("Li", "custom_constant")
_SHMR_ALIASES = {
    "li": "Li",
    "custom_constant": "custom_constant",
    "constant": "custom_constant",
}
CENTRE_DEFINITIONS = ("bcg", "iter_centre")
PARAMETER_BOUNDS = ((1.0, 10.0), (0.1, 10.0))  # (alpha, beta) search range for optimise_on_mock


def _round_sf(x, sig=2):
    """Round x to `sig` significant figures."""
    x = float(x)
    if x == 0.0:
        return 0.0
    return round(x, sig - 1 - int(np.floor(np.log10(abs(x)))))


# ------------------------
# Kelpie: parameters + algorithm steps
# ------------------------
class Kelpie:
    """
    Holds the group finder's parameters and the individual algorithm steps.

    Galaxy data (``ra``, ``dec``, ``zobs``, ``stellar_mass``, ``completeness``,
    ``gal_ids``) are supplied by a subclass, normally :class:`RedshiftCatalog`.
    Every ``set_*`` method returns ``self`` so calls can be chained.
    """

    def __init__(self):
        # Defaults (match examples/example_config.yaml)
        self.h = 0.6751
        self.omega_matter = 0.3121
        # Only used by the concentration-mass relation; None -> 0.02226 / h**2
        self.omega_baryon = None
        self.sigma8 = 0.8150
        self.ns = 0.9653
        self.max_iterations = 10
        self.set_centre_definition("iter_centre")
        self.alpha_threshold = 6.0
        self.beta_threshold = 2.3
        self.completeness_coefficient = 0.33
        self.shmr_method = "Li"
        self.mass_to_mass_ratio_constant = None
        self.bijective_matching_group_n_threshold = 5
        self.id_group_sky = None

        # Data-dependent precomputations (comoving distances, KD-tree, grids),
        # reused across runs as long as the cosmology is unchanged.
        self._precomputed = {}
        self._reset_iteration_state()

    # ---- parameter setters -------------------------------------------------

    def set_cosmology(self, h, omega_matter, omega_baryon=None, sigma8=None, ns=None):
        """
        Set the flat-LCDM cosmology.

        ``h`` and ``omega_matter`` are used everywhere. ``omega_baryon``,
        ``sigma8`` and ``ns`` are only needed by the halo concentration-mass
        relation (via colossus) when building the lookup grids; they are
        optional and any left as None keep their current value. Defaults:
        omega_baryon = 0.02226 / h**2, sigma8 = 0.8150, ns = 0.9653.

        Changing h or omega_matter invalidates all cached distances and grids;
        changing only the other three invalidates just the lookup grids.
        """
        h, omega_matter = float(h), float(omega_matter)
        new_extra = {
            "omega_baryon": self.omega_baryon if omega_baryon is None else float(omega_baryon),
            "sigma8": self.sigma8 if sigma8 is None else float(sigma8),
            "ns": self.ns if ns is None else float(ns),
        }
        ob = new_extra["omega_baryon"]
        if ob is not None and not 0.0 < ob < omega_matter:
            raise ValueError("omega_baryon must be between 0 and omega_matter.")
        if new_extra["sigma8"] <= 0:
            raise ValueError("sigma8 must be positive.")

        if (h, omega_matter) != (self.h, self.omega_matter):
            # everything depends on h or omega_matter (the stellar-mass limit
            # grid via the h-scaling of stellar masses), so drop all of it
            self._precomputed = {}
        elif new_extra != {k: getattr(self, k) for k in new_extra}:
            self._precomputed.pop("lookup_grids", None)

        self.h = h
        self.omega_matter = omega_matter
        for k, v in new_extra.items():
            setattr(self, k, v)
        return self

    @property
    def concentration_cosmology(self):
        """The full cosmology used for the concentration-mass relation."""
        return {
            "h": self.h,
            "omega_matter": self.omega_matter,
            "omega_baryon": self.omega_baryon if self.omega_baryon is not None else 0.02226 / self.h**2,
            "sigma8": self.sigma8,
            "ns": self.ns,
        }

    def set_free_parameters(self, alpha=None, beta=None, completeness_coefficient=None):
        """Set the tunable threshold-model parameters (None leaves a value unchanged)."""
        if alpha is not None:
            self.alpha_threshold = float(alpha)
        if beta is not None:
            self.beta_threshold = float(beta)
        if completeness_coefficient is not None:
            self.completeness_coefficient = float(completeness_coefficient)
        return self

    def set_shmr(self, method="Li", constant_ratio=None):
        """
        Choose the stellar-to-halo mass relation.

        method : "Li"               Li+2023 relation (default)
                 "custom_constant"  M_h = constant_ratio x M_*, both in Msun
                                    (halo mass then stored in Msun/h)
        """
        key = _SHMR_ALIASES.get(str(method).lower())
        if key is None:
            raise ValueError(f"Unsupported SHMR method '{method}'. Expected one of: {SHMR_METHODS}.")
        if key == "custom_constant" and constant_ratio is None:
            raise ValueError("SHMR method 'custom_constant' needs constant_ratio.")
        self.shmr_method = key
        self.mass_to_mass_ratio_constant = constant_ratio
        return self

    def set_centre_definition(self, centre_definition):
        """Group centre: "bcg" (most massive galaxy) or "iter_centre" (iterative)."""
        centre_definition = str(centre_definition).lower()
        if centre_definition not in CENTRE_DEFINITIONS:
            raise ValueError(
                f"Unsupported centre_definition='{centre_definition}'. "
                f"Expected one of: {CENTRE_DEFINITIONS}."
            )
        self.centre_definition = centre_definition
        self.centre_definition_code = 0 if centre_definition == "bcg" else 1
        return self

    def set_max_iterations(self, max_iterations):
        self.max_iterations = int(max_iterations)
        return self

    def set_mock_ids(self, mock_ids):
        """True (mock) group id for each galaxy, used by :meth:`s_score`."""
        mock_ids = np.asarray(mock_ids, dtype="int64")
        if mock_ids.shape != self.gal_ids.shape:
            raise ValueError("mock_ids must have one entry per galaxy.")
        self.id_group_sky = mock_ids
        return self

    def set_bijective_matching_multiplicity_threshold(self, multiplicity_threshold):
        """Minimum group size counted in the bijective matching / S-score."""
        self.bijective_matching_group_n_threshold = int(multiplicity_threshold)
        return self

    # ---- algorithm steps ---------------------------------------------------

    def _reset_iteration_state(self):
        self.iteration_counter = 0
        self.iteration_group_membership = {}
        self.iteration_central_assignment = {}
        self.iteration_satellite_assignment = {}
        self.active_group_ids = None

    def get_all_comoving_distances(self):
        if "comoving_distances" in self._precomputed:
            self.gal_DMs = self._precomputed["comoving_distances"]
            return
        logger.info("Generating comoving distances for each galaxy...")
        self.gal_DMs = get_all_comoving_distance_parallel(self.zobs, self.omega_matter)
        self._precomputed["comoving_distances"] = self.gal_DMs

    def create_KDE_tree(self):
        if "kde_tree" in self._precomputed:
            self.gal_kde_tree = self._precomputed["kde_tree"]
            return
        logger.info("Creating KD-tree of catalogue...")
        coords = find_all_spherical_to_cartesian(self.ra, self.dec, self.gal_DMs)
        self.gal_kde_tree = KDTree(coords)
        self._precomputed["kde_tree"] = self.gal_kde_tree

    def generate_smhr_redshift_correction_factor_grid(self):
        if "smf_correction" not in self._precomputed:
            logger.info("Generating SHMR redshift correction factor grid...")
            # The Driver+22 stellar mass function is in h = 0.7 units, so put the
            # survey masses (Msun for self.h, scaling as h^-2) in the same units.
            log_ms_h70 = np.log10(self.stellar_mass) + 2.0 * np.log10(self.h / 0.7)
            self._precomputed["smf_correction"] = build_smf_correction_grid(self.zobs, log_ms_h70)
        self.shmr_correction_z_grid, self.shmr_correction_factor_grid = self._precomputed[
            "smf_correction"
        ]

    def build_halofinder_lookup_grids(self):
        if "lookup_grids" not in self._precomputed:
            self._precomputed["lookup_grids"] = build_lookup_grids(
                h=self.h,
                omega_matter=self.omega_matter,
                omega_baryon=self.omega_baryon,
                sigma8=self.sigma8,
                ns=self.ns,
                z_range=(self.zobs.min(), self.zobs.max()),
            )
        (
            self.lookupgrid_logM,
            self.lookupgrid_z,
            self.lookupgrid_rs,
            self.lookupgrid_delta_bar,
            self.lookupgrid_sigma_jeans,
        ) = self._precomputed["lookup_grids"]

    def initial_group_central_satellite_assignment(self):
        """Every galaxy starts as the central of its own group."""
        n = len(self.gal_ids)
        self.gal_is_central = np.ones(n, dtype=bool)
        self.gal_is_satellite = np.zeros(n, dtype=bool)
        self.group_ids = np.arange(n, dtype="int64")
        self._record_iteration(self.group_ids)

    def _record_iteration(self, members):
        key = str(self.iteration_counter)
        self.iteration_group_membership[key] = members.copy()
        self.iteration_central_assignment[key] = self.gal_is_central.copy()
        self.iteration_satellite_assignment[key] = self.gal_is_satellite.copy()

    def update_group_centres(self):
        (
            self.unique_groups,
            self.group_centres_ra,
            self.group_centres_dec,
            self.group_centres_z,
            self.group_stellar_masses,
            self.group_sizes,
            self.group_centre_galaxy_idx,
        ) = get_group_centres(
            self.stellar_mass,
            self.ra,
            self.dec,
            self.zobs,
            self.group_ids,
            self.centre_definition_code,
        )
        # Keep the central/satellite flags in step with the recomputed centres:
        # each group's centre galaxy is its central and every other member is a
        # satellite. Without this, a group whose central was absorbed by another
        # group keeps no flagged central and is never updated again, and with
        # iter_centre the flagged central can differ from the reported centre.
        self.gal_is_central = np.zeros(len(self.gal_ids), dtype=bool)
        self.gal_is_central[self.group_centre_galaxy_idx] = True
        self.gal_is_satellite = ~self.gal_is_central

    def update_group_halo_masses(self):
        """Correct group stellar masses for incompleteness, then apply the SHMR."""
        corr = apply_smf_correction(
            self.group_centres_z, self.shmr_correction_z_grid, self.shmr_correction_factor_grid
        )
        self.group_stellar_masses = self.group_stellar_masses * corr

        if self.shmr_method == "Li":
            self.group_halo_masses = stellar2halo_mass_li(self.group_stellar_masses, self.h)
        elif self.shmr_method == "custom_constant":
            # M_h [Msun] = ratio * M_* [Msun]; store in Msun/h like the Li relation
            self.group_halo_masses = np.log10(
                self.group_stellar_masses * self.mass_to_mass_ratio_constant * self.h
            )
        else:
            raise ValueError(f"Unsupported SHMR method '{self.shmr_method}'.")

    def apply_halo_finder(self):
        use_active_groups = self.active_group_ids is not None
        active_group_ids = (
            self.active_group_ids if use_active_groups else np.empty(0, dtype=np.int64)
        )
        if use_active_groups:
            logger.info(
                "Restricting group updates to %d groups with prior membership changes",
                len(active_group_ids),
            )

        self.new_members, self.gal_is_central, self.gal_is_satellite = (
            update_group_membership_halofinder_gridded(
                self.ra,
                self.dec,
                self.zobs,
                self.completeness,
                self.group_ids,
                self.unique_groups,
                self.group_centres_ra,
                self.group_centres_dec,
                self.group_centres_z,
                self.group_halo_masses,
                self.group_sizes,
                self.gal_kde_tree,
                self.gal_is_central,
                self.gal_is_satellite,
                self.alpha_threshold,
                self.beta_threshold,
                self.completeness_coefficient,
                self.omega_matter,
                self.h,
                active_group_ids,
                use_active_groups,
                self.lookupgrid_logM,
                self.lookupgrid_z,
                self.lookupgrid_rs,
                self.lookupgrid_delta_bar,
                self.lookupgrid_sigma_jeans,
            )
        )

    def iterate_halo_finder(self):
        self.active_group_ids = None
        while self.iteration_counter < self.max_iterations:
            self.iteration_counter += 1
            self.apply_halo_finder()
            changed_mask = self.new_members != self.group_ids
            n_changed = int(changed_mask.sum())
            logger.info(
                "Iteration %d: %d galaxies changed group, %d groups",
                self.iteration_counter,
                n_changed,
                len(np.unique(self.new_members)),
            )
            if n_changed == 0:
                logger.info("Converged: no membership changes.")
                break

            self.active_group_ids = np.unique(
                np.concatenate((self.group_ids[changed_mask], self.new_members[changed_mask]))
            )
            self._record_iteration(self.new_members)
            self.group_ids = self.new_members.copy()
            self.update_group_centres()
            self.update_group_halo_masses()
        else:
            logger.info("Reached max_iterations=%d.", self.max_iterations)

    def s_score(self):
        """Robotham+2011 S-score of the current grouping against the mock group ids."""
        if self.id_group_sky is None:
            raise ValueError(
                "No mock group ids set: pass mock_group_ids to RedshiftCatalog or call set_mock_ids()."
            )
        if not hasattr(self, "group_ids"):
            raise RuntimeError("Run the group finder before calculating the S-score.")
        score, e_tot, q_tot = _s_score(
            self.group_ids, self.id_group_sky, self.bijective_matching_group_n_threshold
        )
        logger.info("S-score: %.6f (E_tot %.6f, Q_tot %.6f)", score, e_tot, q_tot)
        self.s_tot = score
        return score

    def optimise_on_mock(
        self,
        mock_ids=None,
        initial_guess=None,
        bounds=PARAMETER_BOUNDS,
        initial_step=0.5,
        max_evaluations=200,
    ):
        """
        Tune ``alpha`` and ``beta`` to maximise the S-score against the mock
        group ids, using scipy's Nelder-Mead.

        Both parameters are rounded to 2 significant figures before every
        evaluation (and the simplex stops once it has shrunk below that
        resolution), so the optimiser never spends runs on differences
        smaller than 0.1. ``completeness_coefficient`` is held fixed.

        Parameters
        ----------
        mock_ids : array-like, optional
            True group ids; if omitted, the ones already set are used.
        initial_guess : (alpha, beta), optional
            Starting point; defaults to the current parameters (6.0, 2.3 unless changed).
        bounds : ((lo, hi), (lo, hi))
            Allowed range for alpha and beta; default alpha 1.0-10.0, beta 0.1-10.0.
        initial_step : float
            Size of the starting simplex along each parameter.
        max_evaluations : int
            Cap on the number of distinct group-finder runs.

        Returns
        -------
        dict with ``alpha``, ``beta``, ``s_score``, ``n_runs``, ``history``
        (list of (alpha, beta, s_score)) and ``result`` (the scipy result).
        The catalogue is left run at the best parameters.
        """
        from scipy.optimize import minimize

        if mock_ids is not None:
            self.set_mock_ids(mock_ids)
        if self.id_group_sky is None:
            raise ValueError("optimise_on_mock needs mock group ids (pass mock_ids or set_mock_ids()).")

        x0 = np.array(
            initial_guess if initial_guess is not None else (self.alpha_threshold, self.beta_threshold),
            dtype=float,
        )
        lo = np.array([b[0] for b in bounds], dtype=float)
        hi = np.array([b[1] for b in bounds], dtype=float)
        x0 = np.clip(x0, lo, hi)

        # Start from a simplex that steps away from x0, towards the interior of the bounds.
        simplex = [x0]
        for i in range(2):
            v = x0.copy()
            v[i] = v[i] + initial_step if v[i] + initial_step <= hi[i] else v[i] - initial_step
            simplex.append(v)

        scores = {}

        def objective(x):
            alpha, beta = (_round_sf(np.clip(v, l, h)) for v, l, h in zip(x, lo, hi))
            key = (alpha, beta)
            if key not in scores:
                self.set_free_parameters(alpha=alpha, beta=beta).run()
                scores[key] = self.s_score()
                logger.info("optimise_on_mock: alpha=%.2g beta=%.2g -> S=%.4f", alpha, beta, scores[key])
            return -scores[key]

        result = minimize(
            objective,
            x0,
            method="Nelder-Mead",
            bounds=list(zip(lo, hi)),
            options={
                "initial_simplex": np.array(simplex),
                # 2 s.f. on values in [1, 10) is a resolution of 0.1, so stop once
                # the simplex is within half of that.
                "xatol": 0.05,
                "fatol": 1e-4,
                "maxfev": max_evaluations,
            },
        )

        (best_alpha, best_beta), best_score = max(scores.items(), key=lambda kv: kv[1])
        self.set_free_parameters(alpha=best_alpha, beta=best_beta)
        if (self.alpha_threshold, self.beta_threshold) != list(scores)[-1]:
            self.run()
        self.s_score()
        logger.info(
            "optimise_on_mock finished after %d runs: alpha=%.2g beta=%.2g S=%.4f",
            len(scores), best_alpha, best_beta, best_score,
        )
        return {
            "alpha": best_alpha,
            "beta": best_beta,
            "s_score": best_score,
            "n_runs": len(scores),
            "history": [(a, b, s) for (a, b), s in scores.items()],
            "result": result,
        }


class RunKelpie(Kelpie):
    """Orchestrates the :class:`Kelpie` steps into a full run."""

    def run(self):
        """
        Run the group finder. Can be called repeatedly (e.g. after changing
        free parameters); expensive precomputations are reused.

        Returns
        -------
        self, with ``galaxy_groups`` and ``groups`` tables populated.
        """
        logger.info(
            "Running kelpie on %d galaxies (alpha=%s, beta=%s, completeness_coefficient=%s, SHMR=%s)",
            len(self.gal_ids),
            self.alpha_threshold,
            self.beta_threshold,
            self.completeness_coefficient,
            self.shmr_method,
        )
        self._reset_iteration_state()
        self.generate_smhr_redshift_correction_factor_grid()
        self.get_all_comoving_distances()
        self.create_KDE_tree()
        self.build_halofinder_lookup_grids()
        self.initial_group_central_satellite_assignment()
        self.update_group_centres()
        self.update_group_halo_masses()
        self.iterate_halo_finder()
        logger.info("kelpie run complete: %d groups.", len(self.unique_groups))
        return self

    # ---- results -----------------------------------------------------------

    def _require_run(self):
        if not hasattr(self, "unique_groups"):
            raise RuntimeError("The group finder has not been run yet; call run() first.")

    @property
    def galaxy_groups(self):
        """Table of galaxy_id -> kelpie_group_id, one row per galaxy (see GALAXY_GROUP_COLUMNS)."""
        self._require_run()
        return _table(GALAXY_GROUP_COLUMNS, {"galaxy_id": self.gal_ids, "kelpie_group_id": self.group_ids})

    @property
    def groups(self):
        """
        Table of group properties, one row per group (see GROUP_COLUMNS).
        Every column carries its astropy unit and a description.
        """
        self._require_run()
        # physical (proper) Mpc/h
        halo_radius = find_halo_r(self.group_halo_masses, self.group_centres_z, self.omega_matter)
        return _table(GROUP_COLUMNS, {
            "group_id": self.unique_groups,
            "centre_galaxy_id": self.gal_ids[self.group_centre_galaxy_idx],
            "centre_ra": self.group_centres_ra,
            "centre_dec": self.group_centres_dec,
            "centre_redshift": self.group_centres_z,
            "halo_mass": 10.0 ** self.group_halo_masses,
            "halo_radius": halo_radius,
            "group_stellar_mass": self.group_stellar_masses,
            "multiplicity": self.group_sizes,
        })

    def save(self, galaxy_group_path, group_properties_path=None):
        """Write the results to parquet files."""
        galaxy_group_path = Path(galaxy_group_path).with_suffix(".parquet")
        if group_properties_path is None:
            group_properties_path = galaxy_group_path.with_name(
                f"{galaxy_group_path.stem}_properties.parquet"
            )
        group_properties_path = Path(group_properties_path).with_suffix(".parquet")
        for p in (galaxy_group_path, group_properties_path):
            p.parent.mkdir(parents=True, exist_ok=True)

        logger.info("Saving galaxy groups to %s", galaxy_group_path)
        self.galaxy_groups.write(galaxy_group_path, format="parquet", overwrite=True)
        logger.info("Saving group properties to %s", group_properties_path)
        self.groups.write(group_properties_path, format="parquet", overwrite=True)
        return galaxy_group_path, group_properties_path


# ------------------------
# User-facing catalogue
# ------------------------
class RedshiftCatalog(RunKelpie):
    """
    A redshift survey catalogue to run the kelpie group finder on.

    Parameters
    ----------
    ra, dec : array-like
        Positions in degrees.
    redshift : array-like
        Observed redshifts.
    stellar_mass : array-like
        Stellar masses in linear units of Msun (not log10), computed with
        the same Hubble parameter h as given to :meth:`set_cosmology`.
        Rescale catalogue masses that assume a different h beforehand
        (stellar masses scale as h^-2), and convert log masses with
        ``10**log_stellar_mass``.
    completeness : array-like, optional
        Local spectroscopic completeness per galaxy (defaults to 1).
    galaxy_ids : array-like, optional
        Integer galaxy ids (defaults to 0..N-1).
    mock_group_ids : array-like, optional
        True group ids for mock catalogues, used by :meth:`s_score`.
    """

    def __init__(
        self,
        ra,
        dec,
        redshift,
        stellar_mass,
        completeness=None,
        galaxy_ids=None,
        mock_group_ids=None,
    ):
        super().__init__()
        self.ra = np.ascontiguousarray(ra, dtype="float64")
        self.dec = np.ascontiguousarray(dec, dtype="float64")
        self.zobs = np.ascontiguousarray(redshift, dtype="float64")
        self.stellar_mass = np.ascontiguousarray(stellar_mass, dtype="float64")
        n = len(self.ra)

        self.completeness = (
            np.ones(n, dtype="float64")
            if completeness is None
            else np.ascontiguousarray(completeness, dtype="float64")
        )
        self.gal_ids = (
            np.arange(n, dtype="int64")
            if galaxy_ids is None
            else np.ascontiguousarray(galaxy_ids, dtype="int64")
        )

        for name in ("dec", "zobs", "stellar_mass", "completeness", "gal_ids"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"All input arrays must have the same length ({name} differs from ra).")
        if n == 0:
            raise ValueError("Catalogue is empty.")
        if np.any(self.stellar_mass <= 0) or not np.all(np.isfinite(self.stellar_mass)):
            raise ValueError("stellar_mass must be finite and positive, in linear units of Msun.")
        if self.stellar_mass.max() < 100.0:
            raise ValueError(
                "stellar_mass looks like log10 values (all below 100 Msun). kelpie expects "
                "linear stellar masses in Msun: pass 10**log_stellar_mass instead."
            )
        if np.any(self.completeness <= 0):
            raise ValueError("completeness must be > 0.")

        if mock_group_ids is not None:
            self.set_mock_ids(mock_group_ids)

    @property
    def redshift(self):
        return self.zobs

    def __len__(self):
        return len(self.gal_ids)

    def __repr__(self):
        return f"RedshiftCatalog(n_galaxies={len(self)})"

    # ---- alternative constructors ------------------------------------------

    @classmethod
    def from_table(cls, table, column_names):
        """
        Build from an astropy Table (or anything with column access, e.g. a
        pandas DataFrame). ``column_names`` maps kelpie fields to columns:
        ra, dec, redshift, stellar_mass (required); galaxy_id, completeness,
        group_id (optional, may be None). The stellar_mass column must be in
        linear units of Msun, for the h given to set_cosmology.
        """
        def col(key, required=True):
            name = column_names.get(key)
            if name is None:
                if required:
                    raise KeyError(f"column_names must specify '{key}'.")
                return None
            try:
                return np.asarray(table[name])
            except KeyError:
                available = getattr(table, "colnames", None) or list(table.columns)
                raise KeyError(f"Column '{name}' (for '{key}') not in catalogue. Available: {available}")

        return cls(
            ra=col("ra"),
            dec=col("dec"),
            redshift=col("redshift"),
            stellar_mass=col("stellar_mass"),
            completeness=col("completeness", required=False),
            galaxy_ids=col("galaxy_id", required=False),
            mock_group_ids=col("group_id", required=False),
        )

    @classmethod
    def from_file(cls, path, column_names, **read_kwargs):
        """Read any file astropy's ``Table.read`` understands (parquet, FITS, csv...)."""
        logger.info("Loading catalogue from %s", path)
        table = Table.read(path, **read_kwargs)
        return cls.from_table(table, column_names)

    @classmethod
    def from_config(cls, config):
        """
        Build a fully configured catalogue from a YAML config (path, ConfigReader
        or dict). Loads the galaxy catalogue and applies every parameter; does
        not run the finder.
        """
        reader = _as_config_reader(config)
        cat = cls.from_file(
            reader.get_file_locations()["galaxy_catalog_path"],
            reader.get_column_names(),
        )
        cat.apply_config(reader)
        return cat

    def apply_config(self, config):
        """Apply parameters from a config (path, ConfigReader or dict) to this catalogue."""
        reader = _as_config_reader(config)
        cosmo = reader.get_cosmology()
        self.set_cosmology(
            cosmo["h"],
            cosmo["omega_matter"],
            omega_baryon=cosmo.get("omega_baryon"),
            sigma8=cosmo.get("sigma8"),
            ns=cosmo.get("ns"),
        )

        finder = reader.get_finder_options()
        self.set_max_iterations(finder.get("max_iterations", self.max_iterations))
        self.set_centre_definition(finder.get("centre_definition", self.centre_definition))

        thr = reader.get_threshold_model_params()
        self.set_free_parameters(
            alpha=thr.get("alpha_threshold"),
            beta=thr.get("beta_threshold"),
            completeness_coefficient=thr.get("completeness_coefficient"),
        )

        shmr = reader.get_shmr_params()
        self.set_shmr(
            method=shmr.get("method", "Li"),
            constant_ratio=shmr.get("custom_constant_mass_to_mass_ratio"),
        )

        mock = reader.get_mock_comparison_options()
        if "group_n_threshold" in mock:
            self.set_bijective_matching_multiplicity_threshold(mock["group_n_threshold"])
        return self


def _as_config_reader(config):
    if isinstance(config, ConfigReader):
        if config.config is None:
            config.load_config()
        return config
    if isinstance(config, dict):
        return ConfigReader.from_dict(config)
    reader = ConfigReader(config)
    reader.load_config()
    return reader


def run_from_config(config):
    """
    Run kelpie end-to-end as described by a YAML config file (or ConfigReader/dict):
    load the catalogue, optionally optimise alpha/beta on the mock, run the
    finder, save outputs and, if requested, compute the S-score against the
    catalogue's group_id column.

    Returns the :class:`RedshiftCatalog` so results can be inspected; after an
    optimisation the summary is in ``cat.optimisation``.
    """
    reader = _as_config_reader(config)
    run_options = reader.get_run_options()
    cat = RedshiftCatalog.from_config(reader)

    optimise = run_options.get("optimise_on_mock", run_options.get("optimse_on_mock", False))
    wants_score = run_options.get("run_mock_comparison") or optimise
    if wants_score and cat.id_group_sky is None:
        raise ValueError("Mock comparison requires column_names.group_id to point at a group id column.")

    if optimise:
        mock = reader.get_mock_comparison_options()
        kwargs = {}
        if "optimiser_initial_step" in mock:
            kwargs["initial_step"] = mock["optimiser_initial_step"]
        if "optimiser_max_evaluations" in mock:
            kwargs["max_evaluations"] = mock["optimiser_max_evaluations"]
        cat.optimisation = cat.optimise_on_mock(**kwargs)
        print(
            f"Optimised on mock: alpha={cat.optimisation['alpha']} "
            f"beta={cat.optimisation['beta']} S-score={cat.optimisation['s_score']:.4f} "
            f"({cat.optimisation['n_runs']} runs)"
        )
    elif run_options.get("run_group_finder", True):
        cat.run()
    else:
        logger.info("run_options.run_group_finder is False; nothing to do.")
        return cat

    files = reader.get_file_locations()
    cat.save(files["galaxy_group_path"], files.get("group_properties_path"))

    if wants_score:
        cat.s_score()
    return cat
