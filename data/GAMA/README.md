# GAMA group catalogue

Group catalogue for the GAMA survey galaxies, produced with kelpie. It is two
parquet files, linked by group id:

| File | Rows | Contents |
|---|---|---|
| `GAMA_kelpie_group_membership.parquet` | 152,236 galaxies | `galaxy_id` and the `kelpie_group_id` of the group each belongs to |
| `GAMA_kelpie_group_properties.parquet` | 106,942 groups (18,445 with 2 or more members) | centre position and redshift, halo mass and radius, group stellar mass, multiplicity |

Group centre redshifts span 0.002-0.30.

`kelpie_group_id` in the membership file matches `group_id` in the properties
file. Every column carries its astropy unit and description, which are stored in
the parquet files. Halo masses are M200m in Msun/h and radii are R200m in
physical Mpc/h; group stellar masses are in plain Msun. See the
[Outputs section of the main README](../../README.md#outputs) for the full
column table and unit conventions.

```python
import astropy.units as u
import astropy.cosmology.units as cu
from astropy.table import Table, join

u.add_enabled_units(cu)   # lets astropy read the `littleh` unit

members = Table.read("GAMA_kelpie_group_membership.parquet")
groups = Table.read("GAMA_kelpie_group_properties.parquet")

# attach each galaxy's group properties
galaxies = join(members, groups, keys_left="kelpie_group_id", keys_right="group_id")
```

These files are in the GitHub repository only: they are not part of the
`pip install kelpie-groupfinder` download.
