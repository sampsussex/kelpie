import yaml
from pathlib import Path
from typing import Dict, List, Any


class ConfigReader:
    """
    A class to read and parse YAML configuration files for astronomical data processing.
    """

    def __init__(self, config_path: str):
        """
        Initialize the config reader with a path to the YAML file.

        Args:
            config_path (str): Path to the YAML configuration file
        """
        self.config_path = Path(config_path) if config_path is not None else None
        self.config = None

    @classmethod
    def from_dict(cls, config: Dict[str, Any]) -> "ConfigReader":
        """Create a ConfigReader from an already-parsed configuration dict."""
        reader = cls(None)
        reader.config = config
        return reader

    def load_config(self) -> Dict[str, Any]:
        """
        Load the YAML configuration file.

        Returns:
            Dict[str, Any]: Parsed configuration dictionary

        Raises:
            FileNotFoundError: If the config file doesn't exist
            yaml.YAMLError: If there's an error parsing the YAML
        """
        try:
            with open(self.config_path, "r") as file:
                self.config = yaml.safe_load(file)
                return self.config
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        except yaml.YAMLError as e:
            raise yaml.YAMLError(f"Error parsing YAML file: {e}")

    def get_run_options(self) -> Dict[str, bool]:
        """Get all run options."""
        return self.config.get("run_options") or {}

    def get_cosmology(self) -> Dict[str, float]:
        """Get HMF (Halo Mass Function) options."""
        return self.config["cosmology"]

    def get_column_names(self) -> Dict[str, str]:
        """Get the column name mappings."""
        return self.config["column_names"]

    def get_file_locations(self) -> Dict[str, str]:
        """Get all file output locations."""
        return self.config["file_locations"]

    def get_setup_options(self) -> Dict[str, Any]:
        """Get general finder setup options (legacy alias for finder_options)."""
        if "finder_options" in self.config:
            return self.config["finder_options"] or {}
        return self.config.get("setup_options") or {}

    def get_finder_options(self) -> Dict[str, Any]:
        """Get general finder setup options."""
        return self.get_setup_options()
    

    def get_threshold_model_params(self) -> Dict[str, float]:
        """Get the free parameters of the membership threshold model."""
        return self.config.get("threshold_model_params") or {}

    def get_shmr_params(self) -> Dict[str, Any]:
        """Get SHMR relation parameters."""
        return self.config.get("shmr_params") or {}

    def get_mock_comparison_options(self) -> Dict[str, Any]:
        """Get bijective matching options."""
        return self.config.get("mock_comparison_options") or {}

    def should_run_module(self, module_name: str) -> bool:
        """
        Check if a specific module should be run.

        Args:
            module_name (str): Name of the module (e.g., 'hmf', 'lf', 'group_finder')

        Returns:
            bool: True if the module should be run
        """
        run_key = f"run_{module_name}"
        return self.get_run_options().get(run_key, False)

    def validate_config(self) -> bool:
        raise NotImplementedError("Configuration validation not implemented yet.")

    def print_config_summary(self):
        raise NotImplementedError("Configuration summary printing not implemented yet.")
