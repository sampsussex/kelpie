# Yang 07/21 groupfinder
import numpy as np
from astropy.table import Table
from numba_kdtree import KDTree
import logging
from pathlib import Path
import matplotlib.pyplot as plt
from cosmology import (
    get_all_comoving_distance,
    find_all_spherical_to_cartesian,
)
from group_membership import (
    get_group_centres,
)
from group_membership import update_group_membership_halofinder_gridded, stellar2halo_mass_li, build_smf_correction_grid, apply_smf_correction
from cosmology import find_halo_r, build_lookup_grids
from utils import ConfigReader
from bijective_matching import s_score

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

    def __init__(self):
        logging.info("Initializing HaloFinder...")

        # Initialize iteration tracking
        self.iteration_counter = 0
        self.iteration_group_membership = {}
        self.iteration_central_assignment = {}
        self.iteration_satellite_assignment = {}
        self.active_group_ids = None
        self.max_iterations = 10
    

    def set_shmr(method, slope = None, interecpt = None, constant_ratio = None):
        return NotImplementedError


    def set_centre_definition(centre_definition):
        raise NotImplementedError


    def set_max_iterations(max_iterations):
        raise NotImplementedError


    def set_free_parameters(alpha, beta, completeness_gamma):
        raise NotImplementedError


    def set_mock_ids(mock_ids):
        raise NotImplementedError


    def set_bijective_matching_multilicity_threshold(multiplicty_comparison_threshold):
        raise NotImplementedError


    def set_cosmology(h, omega_matter):
        raise NotImplementedError
    

    def load_from_config(self, config_reader):
        """
        Initialize HaloFinder with configuration from ConfigReader.

        Args:
            config_reader (ConfigReader): An instance of ConfigReader with loaded configuration
        """
        logging.info("Loading using config...")

        # Get run options from config
        run_options = config_reader.get_run_options()
        self.make_plots = run_options.get("make_plots", True)
        self.use_shared_cache = run_options.get(
            "optimise_on_mock", False
        )

        self.mass_assignment_mode = run_options["mode"]
        self.run_mock_comparion = run_options["run_mock_comparison"]
        self.optimse_on_mock = run_options["optimse_on_mock"]
        # Get cosmology options from config
        cosmology = config_reader.get_cosmology()
        self.h = cosmology["h"]

        self.omega_matter = cosmology["omega_matter"]

        # Get setup options from config
        finder_options = config_reader.get_finder_options()
        threshold_options = config_reader.get_threshold_model_params()
        shmr_params = config_reader.get_shmr_params()


        self.max_iterations = finder_options["max_iterations"]
        self.centre_definition = finder_options.get("centre_definition", "bcg").lower()
        if self.centre_definition not in ("bcg", "iter_centre"):
            raise ValueError(
                f"Unsupported finder_options.centre_definition='{self.centre_definition}'. "
                "Expected one of: bcg, iter_centre."
            )
        self.centre_definition_code = 0 if self.centre_definition == "bcg" else 1

        self.alpha_threshold = threshold_options["alpha_threshold"]
        self.beta_threshold = threshold_options["beta_threshold"]
        self.completeness_coefficient = threshold_options.get(
            "completeness_coefficient", 0.0
        )

        self.shmr_slope = shmr_params["shmr_slope"]
        self.shmr_intercept = shmr_params["shmr_intercept"]
        self.shmr_method = shmr_params.get("method", "linear")


        # Get file paths from config
        file_locations = config_reader.get_file_locations()
        self.data_load_path = file_locations["galaxy_catalog_path"]
        configured_group_save_path = Path(file_locations["galaxy_group_path"])
        self.save_path = str(configured_group_save_path.with_suffix(".parquet"))
        default_group_properties_path = str(
            Path(self.save_path).with_suffix("").with_name(
                f"{Path(self.save_path).with_suffix('').name}_properties"
            )
        ) + ".parquet"
        configured_group_properties_path = file_locations.get(
            "group_properties_path", default_group_properties_path
        )
        self.group_properties_save_path = str(
            Path(configured_group_properties_path).with_suffix(".parquet")
        )
        self.plot_save_dir = file_locations["plots_dir"]

        # Get mock comparison options
        mock_options = config_reader.get_mock_comparison_options()
        self.bijective_matching_group_n_threshold = mock_options["group_n_threshold"]

        # Store the config reader for potential future use
        self.config_reader = config_reader


        self.mass_to_mass_ratio_constant = # TODO
        
        logging.info(f"Max iterations set to {self.max_iterations}")
        logging.info(f"Mass assignemnt mode set to {self.mass_assignment_mode}")
        logging.info(f"Data load path: {self.data_load_path}")
        logging.info(f"Save path: {self.save_path}")
        logging.info(f"HaloFinder Initialised.")

    def _cache_key(self):
        return (
            self.data_load_path,
            self.omega_matter,
            self.h,
            self.mass_assignment_mode,
            self.config_reader.get_column_names().get("completeness"),
        )

    def _get_cache(self):
        if not self.use_shared_cache:
            return None
        return self._shared_cache.setdefault(self._cache_key(), {})

    def load_catalogue_data(self):
        """
        Load catalogue data using configuration from ConfigReader.
        Supports different data formats based on column mappings in config.
        """
        logging.info(f"Loading catalogue data from: {self.data_load_path}")

        cache = self._get_cache()
        if cache and "catalogue" in cache:
            cached = cache["catalogue"]
            self.gal_ids = cached["gal_ids"].copy()
            self.zobs = cached["zobs"].copy()
            self.ra = cached["ra"].copy()
            self.dec = cached["dec"].copy()
            self.completeness = cached["completeness"].copy()
            self.stellar_mass = cached["stellar_mass"].copy()
            self.id_group_sky = cached["id_group_sky"].copy()
            logging.info("Loaded catalogue data from cache.")
            return

        # Load the data
        data = Table.read(self.data_load_path)
        logging.info(f"Data loaded with {len(data)} rows")

        # Get column name mappings from config
        column_names = self.config_reader.get_column_names()

        # Extract data using configured column names
        try:
            # Required columns
            self.gal_ids = np.array(data[column_names["galaxy_id"]], dtype="int64")
            self.zobs = np.array(data[column_names["redshift"]], dtype="float64")
            self.ra = np.array(data[column_names["ra"]], dtype="float64")
            self.dec = np.array(data[column_names["dec"]], dtype="float64")
            completeness_column = column_names.get("completeness")
            if completeness_column is None:
                self.completeness = np.ones(len(self.gal_ids), dtype="float64")
            else:
                self.completeness = np.array(
                    data[completeness_column], dtype="float64"
                )
            if self.mass_assignment_mode == "shmr":
                self.stellar_mass = np.array(
                    data[column_names["stellar_mass"]], dtype="float64"
                )

            # Handle group ID - might be same as galaxy ID for some datasets
            if "group_id" in column_names and column_names["group_id"] in data.colnames:
                self.id_group_sky = np.array(
                    data[column_names["group_id"]], dtype="int64"
                )
            else:
                run_options = self.config_reader.get_run_options()
                if (
                    run_options.get("run_mock_comparison")
                    or run_options.get("optimise_on_mock")
                ):
                    raise ValueError(
                        "Mock comparison requires a group_id column in the input data."
                    )
                logging.warning("No group ID column found")


        except KeyError as e:
            logging.error(f"Column not found in data: {e}")
            logging.error(f"Available columns: {data.colnames}")
            raise KeyError(f"Required column {e} not found in catalogue data")

        # Clean up memory
        del data

        # Log what was loaded
        logging.info(f"Galaxy data extracted: {len(self.gal_ids)} galaxies")

        if cache is not None:
            cache_catalogue = {
                "gal_ids": self.gal_ids.copy(),
                "zobs": self.zobs.copy(),
                "ra": self.ra.copy(),
                "dec": self.dec.copy(),
                "completeness": self.completeness.copy(),
                "id_group_sky": self.id_group_sky.copy(),
                "stellar_mass": self.stellar_mass.copy()
            }
            cache["catalogue"] = cache_catalogue


    def get_all_comoving_distances(self):
        logging.info("Generating comoving distances for each galaxy...")
        cache = self._get_cache()
        if cache and "comoving_distances" in cache:
            self.gal_DMs = cache["comoving_distances"].copy()
            logging.info("Loaded comoving distances from cache.")
            return
        self.gal_DMs = get_all_comoving_distance(self.zobs, self.omega_matter)
        logging.info("Comoving distances generated.")
        if cache is not None:
            cache["comoving_distances"] = self.gal_DMs.copy()

    def create_KDE_tree(self):
        logging.info("Creating KDE of catalouge...")
        cache = self._get_cache()
        if cache and "kde_tree" in cache:
            self.gal_kde_tree = cache["kde_tree"]
            logging.info("Loaded KDE Tree from cache.")
            return
        coords = find_all_spherical_to_cartesian(self.ra, self.dec, self.gal_DMs)
        self.gal_kde_tree = KDTree(coords)
        logging.info("KDE Tree successfully created")
        if cache is not None:
            cache["kde_tree"] = self.gal_kde_tree


    
    def generate_smhr_redshift_correction_factor_grid(self):
        logging.info("Generating SHMR redshift correction factor grid...")
        self.shmr_correction_z_grid, self.shmr_correction_stellarmass_grid = build_smf_correction_grid(self.zobs, np.log10(self.stellar_mass))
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

        stellar_mass = self.stellar_mass if self.mass_assignment_mode == "shmr" else np.ones_like(self.gal_luminosities)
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
            self.gal_luminosities,
            stellar_mass,
            self.abs_mag,
            self.is_red,
            self.ra,
            self.dec,
            self.zobs,
            self.group_ids,
            self.lf_phi_star,
            self.lf_M_star,
            self.lf_alpha,
            self.mag_limit,
            self.omega_matter,
            self.h,
            self.abs_mag_sun,
            self.centre_definition_code,
        )
        logging.info("Group properties and centres updated.")

    def update_group_halo_masses(self):

        logging.info('Finding stellar mass correction factor')
        stellar_mass_corr_factors = apply_smf_correction(self.group_centres_z, self.shmr_correction_z_grid, self.shmr_correction_stellarmass_grid)

        self.group_stellar_masses = self.group_stellar_masses * stellar_mass_corr_factors
        
        logging.info('Stellar mass correction factor found')

        if self.shmr_method == "Li":
            logging.info("Using Li SHMR with group stellar mass galaxies as input")
            self.group_halo_masses = stellar2halo_mass_li(self.group_stellar_masses, self.h)

        if self.shmr_method == "constant":
            logging.info("Using constant SHMR ML ratio with group stellar mass galaxies as input")
            self.group_halo_masses = np.log10(self.group_stellar_masses * self.mlratio_constant)

        logging.info("Halo masses updated.")

    
    def build_halofinder_lookup_grids(self):
        logging.info("Building lookup grids for halo finder...")
        cache = self._get_cache()
        # Check if lookup grids are already cached
        if cache and "lookup_grids" in cache:
            cached = cache["lookup_grids"]
            self.lookupgrid_logM = cached["lookgrid_logM"].copy()
            self.lookupgrid_z = cached["lookgrid_z"].copy()
            self.lookupgrid_rs_dm = cached["lookgrid_rs_dm"].copy()
            self.lookupgrid_rs_sat = cached["lookgrid_rs_sat"].copy()
            self.lookupgrid_delta_bar_dm = cached["lookgrid_delta_bar_dm"].copy()
            self.lookupgrid_sigma_jeans = cached["lookgrid_sigma_jeans"].copy()
            logging.info("Loaded lookup grids from cache.")
            return
        (self.lookupgrid_logM, self.lookupgrid_z, self.lookupgrid_rs_dm, 
         self.lookupgrid_rs_sat, self.lookupgrid_delta_bar_dm, self.lookupgrid_delta_bar_sat, 
         self.lookupgrid_sigma_yang, self.lookupgrid_sigma_jeans) = build_lookup_grids(h = self.h, omega_matter=self.omega_matter, z_range = (self.zobs.min(), self.zobs.max()))
        logging.info("Lookup grids built.")
        if cache is not None:
            cache["lookup_grids"] = {
                "lookgrid_logM": self.lookupgrid_logM.copy(),
                "lookgrid_z": self.lookupgrid_z.copy(),
                "lookgrid_rs_dm": self.lookupgrid_rs_dm.copy(),
                "lookgrid_rs_sat": self.lookupgrid_rs_sat.copy(),
                "lookgrid_delta_bar_dm": self.lookupgrid_delta_bar_dm.copy(),
                "lookgrid_sigma_jeans": self.lookupgrid_sigma_jeans.copy(),
            }



    def apply_halo_finder(self):
        logging.info("Performing iteration of group finder")
        if self.mass_assignment_mode in ("shmr", "lhmr", "red_blue_lhmr"):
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
        else:
            active_group_ids = np.empty(0, dtype=np.int64)
            use_active_groups = False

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
                self.stellar_mass,
                self.alpha_threshold,
                self.beta_threshold,
                self.completeness_coefficient,
                self.omega_matter,
                self.h,
                active_group_ids,
                use_active_groups,
                self.lookupgrid_logM,
                self.lookupgrid_z,
                self.lookupgrid_rs_sat,
                self.lookupgrid_delta_bar_sat,
                self.lookupgrid_sigma_jeans,
            )
        )
        logging.info(
            f"Groupfinder iteration complete, number of groups found: {len(np.unique(self.new_members))}"
        )
            

    def save_galaxy_groups(self):
        logging.info(f"Saving galaxy groups at the location: {self.save_path}")
        galaxy_groups_table = Table(
            {
                "galaxy_id": self.gal_ids,
                "kelpie_group_id": self.group_ids,
            }
        )
        galaxy_groups_table.write(
            self.save_path, format="parquet", overwrite=True
        )

        logging.info(
            f"Saving group properties at the location: {self.group_properties_save_path}"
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
                "radius": group_radii_mpc,
                "stellar_mass": self.group_stellar_masses,
                "multiplicity": self.group_sizes,
            }
        )
        group_properties_table.write(
            self.group_properties_save_path,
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


class RunHaloFinder(HaloFinder):
    def __init__(self, config_reader):
        """
        Initialize HaloFinder with configuration from ConfigReader.

        Args:
            config_reader (ConfigReader): An instance of ConfigReader with loaded configuration
        """
        super().__init__(config_reader)

    def run(self):
        logging.info("Running the Halo Finder...")
        self.load_catalogue_data()


        self.generate_smhr_redshift_correction_factor_grid()
            

        self.get_all_comoving_distances()
        self.create_KDE_tree()
        self.initial_group_central_satellite_assignment()
        self.update_group_halo_masses()
        self.build_halofinder_lookup_grids()
        logging.info(f"Tunable parameters for this run:")
        logging.info(f"alpha threshold: {self.alpha_threshold}")
        logging.info(f"beta threshold: {self.beta_threshold}")
        logging.info(f"Completeness coefficient: {self.completeness_coefficient}")
        self.iterate_halo_finder()
        if self.run_mock_comparion == True:
            self.s_score()
        elif self.optimse_on_mock == True:
            self.s_score()
        logging.info("Halo Finder run complete.")

    def load(self):
        logging.info("Running the Halo Finder...")
        self.load_catalogue_data()


    def run_no_load(self):
        logging.info("Running the Halo Finder...")
        if self.mass_assignment_mode == "abundance_match":
            self.generate_hmf()
        if self.mass_assignment_mode == 'shmr':
            self.generate_smhr_redshift_correction_factor_grid()
            

        self.get_all_comoving_distances()
        self.create_KDE_tree()
        self.initial_group_central_satellite_assignment()
        self.update_group_luminosity_and_centres()

        self.update_group_halo_masses()
        self.build_halofinder_lookup_grids()
        logging.info(f"Tunable parameters for this run:")
        logging.info(f"alpha threshold: {self.alpha_threshold}")
        logging.info(f"beta threshold: {self.beta_threshold}")

        logging.info(f"Completeness coefficient: {self.completeness_coefficient}")
        self.iterate_halo_finder()
        if self.run_mock_comparion == True:
            self.s_score()
        elif self.optimse_on_mock == True:
            self.s_score()
        logging.info("Halo Finder run complete.")



    def run_cached_cat_hmf_comoving_KDE(self):
        self.initial_group_central_satellite_assignment()
        self.update_group_luminosity_and_centres()
        self.update_group_halo_masses()
        logging.info(f"Tunable parameters for this run:")
        logging.info(f"alpha threshold: {self.alpha_threshold}")
        logging.info(f"beta threshold: {self.beta_threshold}")
        logging.info(f"Completeness coefficient: {self.completeness_coefficient}")
        self.iterate_halo_finder()
        if self.run_mock_comparion == True:
            self.s_score()
        elif self.optimse_on_mock == True:
            self.s_score()
        logging.info("Halo Finder run complete.")


class RedshiftCatalog(RunHaloFinder):
    def __init__(self, redshift, ra, dec, completeness, stellar_mass):
        super().__init__()
        self.redshift = redshift
        self.ra = ra
        self.dec = dec
        self.completeness = completeness
        self.stellar_mass = stellar_mass

