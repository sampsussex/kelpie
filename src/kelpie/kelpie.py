# Yang 07/21 groupfinder
import numpy as np
from astropy.table import Table
from numba_kdtree import KDTree
import logging
from pathlib import Path
import matplotlib.pyplot as plt
from cosmo_funcs import (
    get_all_comoving_distance,
    find_all_spherical_to_cartesian,
)
from group_properties_funcs import (
    get_group_centres,
)
from luminosity_mass_funcs import (
    linear_stellar_mass2halo_mass,
    stellar2halo_mass_van_kampen,
    stellar2halo_mass_li,
    compute_smf_magnitude_limit_empirical_grid, 
    get_stellar_mass_correction_factors_array
)
from group_finding_funcs import update_group_membership_halofinder
from halo_p_M_funcs import find_halo_r
from bijective_matching import s_score

# To do list - For MVP
# Need to rejig redsfhit sm boosting to be a look up/interpolation, rather than a direct calculation, to speed up massively. 
# //TODO logarithmic mean instead of straight mean for group stellar mass. BUG!!!


# ------------------------
# Set up logging
# ------------------------
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


# ------------------------
# Halofinder Class
# ------------------------
class HaloFinder:
    _shared_cache = {}

    def __init__(self, galaxy_ids, ras, decs, zobs, is_reds, stellar_masses, completeness = None,
                 id_group_sky = None, shmr_method = 'Li', centre_definition = 'iter_centre', red_b_threshold = 1.9, blue_b_threshold = 4.1, 
                 completeness_coefficient = 0.35, max_iterations = 5, omega_matter = 0.3, h = 0.6751):
        """
        Initialize HaloFinder with configuration from ConfigReader.

        Args:
            config_reader (ConfigReader): An instance of ConfigReader with loaded configuration
        """
        logging.info("Initializing HaloFinder...")

        # Initialize iteration tracking
        self.iteration_counter = 0
        self.iteration_group_membership = {}
        self.iteration_central_assignment = {}
        self.iteration_satellite_assignment = {}
        self.active_group_ids = None
        # self.iteration_central_is_red = {}
        # Get cosmology options from config

        self.h = h

        self.omega_matter = omega_matter


        self.max_iterations = max_iterations
        self.centre_definition = centre_definition
        if self.centre_definition not in ("bcg", "iter_centre"):
            raise ValueError(
                f"Unsupported centre_definition='{self.centre_definition}'. "
                "Expected one of: bcg, iter_centre."
            )
        self.centre_definition_code = 0 if self.centre_definition == "bcg" else 1

        self.red_b_threshold = red_b_threshold
        self.blue_b_threshold = blue_b_threshold
        self.completeness_coefficient = completeness_coefficient

        self.bijective_matching_group_n_threshold = 5


        self.gal_ids = np.array(galaxy_ids, dtype="int64")
        self.zobs = np.array(zobs, dtype="float64")
        self.ra = np.array(ras, dtype="float64")
        self.dec = np.array(decs, dtype="float64")
        self.is_red = np.array(is_reds, dtype=bool)
        self.completeness = np.array(completeness) if completeness is not None else None
        self.stellar_mass = np.array(stellar_masses, dtype="float64")


    def get_all_comoving_distances(self):
        logging.info("Generating comoving distances for each galaxy...")
        self.gal_DMs = get_all_comoving_distance(self.zobs, self.omega_matter)
        logging.info("Comoving distances generated.")


    def create_KDE_tree(self):
        logging.info("Creating KDE of catalouge...")
        coords = find_all_spherical_to_cartesian(self.ra, self.dec, self.gal_DMs)
        self.gal_kde_tree = KDTree(coords)
        logging.info("KDE Tree successfully created")

    
    def generate_smhr_redshift_correction_factor_grid(self):
        logging.info("Generating SHMR redshift correction factor grid...")
        self.shmr_correction_z_grid, self.shmr_correction_stellarmass_grid = compute_smf_magnitude_limit_empirical_grid(self.zobs, np.log10(self.stellar_mass))
        logging.info("SHMR redshift correction factor grid generated.")


    def initial_group_central_satellite_assignment(self):
        """
        Assign all galaxies as centrals in the first iteration.
        """
        logging.info("Assigning initial central and satellite galaxies...")
        self.gal_is_central = np.ones(
            len(self.gal_ids), dtype=bool
        )  # All galaxies are considered centrals initially
        self.gal_is_satellite = np.zeros(
            len(self.gal_ids), dtype=bool
        )  # No satellites initially
        self.group_ids = np.arange(
            len(self.gal_ids), dtype="int64"
        )  # Each galaxy is its own group initially
        self.iteration_group_membership[str(self.iteration_counter)] = (
            self.group_ids.copy()
        )
        self.iteration_central_assignment[str(self.iteration_counter)] = (
            self.gal_is_central.copy()
        )
        self.iteration_satellite_assignment[str(self.iteration_counter)] = (
            self.gal_is_satellite.copy()
        )
        logging.info("Initial central and satellite assignment complete.")

    def update_group_luminosity_and_centres(self):
        logging.info(
            "Updating group properites and centres..."
        )
        (
            self.unique_groups,
            self.group_centres_ra,
            self.group_centres_dec,
            self.group_centres_z,
            self.group_luminosities,
            self.group_stellar_masses,
            self.group_stellar_mass_3_biggest,
            self.group_bcg_abs_mag,
            self.group_sizes,
            self.group_bcg_is_red,
        ) = get_group_centres(
            self.stellar_mass,
            self.is_red,
            self.ra,
            self.dec,
            self.zobs,
            self.group_ids,
            self.omega_matter,
            self.h,
            self.centre_definition_code,
        )
        logging.info("Group properties and centres updated.")

    def update_group_halo_masses(self):

        logging.info('Finding stellar mass correction factor')
        stellar_mass_corr_factors = get_stellar_mass_correction_factors_array(self.group_centres_z, self.shmr_correction_z_grid, self.shmr_correction_stellarmass_grid)
        self.group_stellar_masses = self.group_stellar_masses * stellar_mass_corr_factors
        
        logging.info('Stellar mass correction factor found')
        if self.shmr_method == "van_Kampen":
            self.group_halo_masses = stellar2halo_mass_van_kampen(self.group_stellar_mass_3_biggest, self.h)

        if self.shmr_method == "Li":
            self.group_halo_masses = stellar2halo_mass_li(self.group_stellar_masses, self.h)
        else:
            self.group_halo_masses = linear_stellar_mass2halo_mass(
                self.group_stellar_masses,
                self.shmr_intercept,
                self.shmr_slope,
            )
        logging.info("Halo masses updated.")


    def apply_halo_finder(self):
        logging.info("Performing iteration of group finder")
        use_active_groups = self.active_group_ids is not None
        if use_active_groups:
            logging.info(
                "Restricting group updates to %d groups with prior membership changes",
                len(self.active_group_ids),
            )
        active_group_ids = (
            self.active_group_ids
            if use_active_groups
            else np.empty(0, dtype=np.int64)
        )

        self.new_members, self.gal_is_central, self.gal_is_satellite = (
            update_group_membership_halofinder(
                self.ra,
                self.dec,
                self.zobs,
                self.completeness,
                self.group_ids,
                self.unique_groups,
                self.group_centres_ra,
                self.group_centres_dec,
                self.group_centres_z,
                self.group_sizes,
                self.group_halo_masses,
                self.gal_kde_tree,
                self.gal_is_central,
                self.gal_is_satellite,
                self.is_red,
                self.red_b_threshold,
                self.blue_b_threshold,
                self.omega_matter,
                self.h,
                self.completeness_coefficient,
                active_group_ids,
                use_active_groups,
            )
        )
        logging.info(
            f"Groupfinder iteration complete, number of groups found: {len(np.unique(self.new_members))}"
        )


    def save_galaxy_groups(self, galaxy_group_save_path, group_properties_save_path):
        logging.info(f"Saving galaxy groups at the location: {galaxy_group_save_path}")
        galaxy_groups_table = Table(
            {
                "galaxy_id": self.gal_ids,
                "group_id_finder": self.group_ids,
            }
        )
        galaxy_groups_table.write(
            galaxy_group_save_path, format="parquet", overwrite=True
        )

        logging.info(
            f"Saving group properties at the location: {group_properties_save_path}"
        )
        group_radii_mpc = find_halo_r(
            self.group_halo_masses, self.group_centres_z, self.omega_matter
        ) / self.h
        group_properties_table = Table(
            {
                "group_id": self.unique_groups,
                "centre_ra": self.group_centres_ra,
                "centre_dec": self.group_centres_dec,
                "centre_redshift": self.group_centres_z,
                "halo_mass": self.group_halo_masses,
                "luminosity": self.group_luminosities,
                "stellar_mass": self.group_stellar_masses,
                "stellar_mass_3_biggest": self.group_stellar_mass_3_biggest,
                "bcg_abs_mag": self.group_bcg_abs_mag,
                "multiplicity": self.group_sizes,
                "bcg_is_red": self.group_bcg_is_red,
                "radius": group_radii_mpc,
            }
        )
        group_properties_table.write(
            group_properties_save_path,
            format="parquet",
            overwrite=True,
        )

    def iterate_halo_finder(self):
        self.active_group_ids = None

        while self.iteration_counter < self.max_iterations:
            self.iteration_counter += 1
            logging.info(f"Starting iteration number : {self.iteration_counter}...")
            self.apply_halo_finder()
            changed_group_values = np.sum(self.new_members != self.group_ids)
            logging.info(
                f"{changed_group_values} galaxies have changed group membership last iteration"
            )
            if changed_group_values == 0:
                logging.info(
                    f"Ending finder iteration, no changes in membership detected"
                )
                break
            else:
                changed_mask = self.new_members != self.group_ids
                groups_with_removed_members = self.group_ids[changed_mask]
                groups_with_added_members = self.new_members[changed_mask]
                self.active_group_ids = np.unique(
                    np.concatenate(
                        (groups_with_removed_members, groups_with_added_members)
                    )
                )

                self.iteration_group_membership[str(self.iteration_counter)] = (
                    self.new_members.copy()
                )
                self.group_ids = self.new_members.copy()
                self.update_group_luminosity_and_centres()
                self.update_group_halo_masses()
                logging.info(f"Iteration number : {self.iteration_counter} complete")
                if self.iteration_counter >= self.max_iterations:
                    logging.info("Max number of iterations complete, ending finder.")
        self.save_galaxy_groups()

    def s_score(self):
        """
        Calculate the s-score for the current group assignment.
        The s-score is a measure of the quality of the group assignment.
        """
        logging.info("Calculating s-score for current group assignment...")

        # Calculate S-score
        score, e_tot, q_tot = s_score(self.group_ids, self.id_group_sky, 5)
        logging.info(
            f"S-score calculated: {score:.6f}, e_tot: {e_tot:.6f}, q_tot: {q_tot:.6f}"
        )

        self.s_tot = score


# ------------------------
# Example Usage
# ------------------------


class kelpie(HaloFinder):
    def __init__(self, gal_ids, ras, decs, zobs, is_reds, stellar_masses, completeness = None,
                 shmr_method = 'Li', red_b_threshold = 1.9, blue_b_threshold = 4.1, 
                 completeness_coefficient = 0.35, max_iterations = 5, omega_matter = 0.3, h = 0.6751):
        self.ra = np.array(ras)
        self.dec = np.array(decs)
        self.zobs = np.array(zobs)
        self.is_red = np.array(is_reds)
        self.stellar_mass = np.array(stellar_masses)
        self.completeness = np.array(completeness) if completeness is not None else np.ones(len(gal_ids), dtype="float64")
        self.gal_ids = np.array(gal_ids)
        self.omega_matter = omega_matter
        self.h = h
        self.red_b_threshold = red_b_threshold
        self.blue_b_threshold = blue_b_threshold
        self.completeness_coefficient = completeness_coefficient
        self.shmr_method = shmr_method
        self.max_iterations = max_iterations

    
    def set_custom_linear_shmr_params(self, slope, intercept):
        self.shmr_slope = slope
        self.shmr_intercept = intercept
        self.shmr_method = "linear"


    def run(self):
        logging.info("Running the Halo Finder...")
        self.generate_smhr_redshift_correction_factor_grid()
        self.get_all_comoving_distances()
        self.create_KDE_tree()
        self.initial_group_central_satellite_assignment()
        self.update_group_luminosity_and_centres()
        self.update_group_halo_masses()
        logging.info(f"Tunable parameters for this run:")
        logging.info(f"Red b threshold: {self.red_b_threshold}")
        logging.info(f"Blue b threshold: {self.blue_b_threshold}")
        logging.info(f"Completeness coefficient: {self.completeness_coefficient}")
        self.iterate_halo_finder()


    def optimise_on_mock(self, fiducial_ids):
        self.id_group_sky = np.array(fiducial_ids)
        best_score = -1
        best_params = None

    
    def score_on_mock(self, fiducial_ids):
        self.id_group_sky = np.array(fiducial_ids)
        self.s_score()

