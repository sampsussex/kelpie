"""kelpie: the kelpie galaxy group finder."""

from .kelpie import Kelpie, RedshiftCatalog, RunKelpie, run_from_config
from .utils import ConfigReader

__all__ = ["RedshiftCatalog", "run_from_config", "ConfigReader", "Kelpie", "RunKelpie"]
__version__ = "0.3.2"
