"""RedshiftCatalog / Kelpie API, config mode and optimiser."""
import numpy as np
import pytest
import yaml
from astropy.table import Table

import kelpie
from kelpie import ConfigReader, Kelpie, RedshiftCatalog, RunKelpie, run_from_config
from kelpie.kelpie import _round_sf

from conftest import H, OMEGA_M, make_mock


# ---- construction and validation ------------------------------------------

def test_class_hierarchy():
    assert issubclass(RedshiftCatalog, RunKelpie)
    assert issubclass(RunKelpie, Kelpie)


def test_defaults_and_shapes(mock):
    cat = RedshiftCatalog(mock["ra"], mock["dec"], mock["z"], mock["stellar_mass"])
    assert len(cat) == len(mock["ra"])
    np.testing.assert_array_equal(cat.gal_ids, np.arange(len(cat)))
    np.testing.assert_array_equal(cat.completeness, 1.0)
    np.testing.assert_array_equal(cat.redshift, mock["z"])
    assert cat.id_group_sky is None


def test_log_stellar_mass_is_rejected(mock):
    with pytest.raises(ValueError, match="linear"):
        RedshiftCatalog(mock["ra"], mock["dec"], mock["z"], np.log10(mock["stellar_mass"]))
    with pytest.raises(TypeError):
        RedshiftCatalog(mock["ra"], mock["dec"], mock["z"], mock["stellar_mass"], stellar_mass_is_log=True)


@pytest.mark.parametrize("bad", [
    dict(dec=[0.0]),                       # length mismatch
    dict(stellar_mass=[1e10, -1.0, 1e10]),  # non-positive mass
    dict(stellar_mass=[1e10, np.nan, 1e10]),
    dict(completeness=[1.0, 0.0, 1.0]),
])
def test_invalid_input_raises(bad):
    kw = dict(ra=[1.0, 2.0, 3.0], dec=[0.0, 0.0, 0.0], redshift=[0.1, 0.1, 0.1],
              stellar_mass=[1e10, 1e10, 1e10])
    kw.update(bad)
    with pytest.raises(ValueError):
        RedshiftCatalog(**kw)


def test_empty_catalogue_raises():
    with pytest.raises(ValueError):
        RedshiftCatalog([], [], [], [])


def test_setters_chain_and_validate(mock):
    cat = RedshiftCatalog(mock["ra"], mock["dec"], mock["z"], mock["stellar_mass"])
    assert cat.set_free_parameters(alpha=5, beta=2, completeness_coefficient=0.1) is cat
    assert (cat.alpha_threshold, cat.beta_threshold, cat.completeness_coefficient) == (5, 2, 0.1)
    cat.set_free_parameters(alpha=4)                     # others unchanged
    assert (cat.alpha_threshold, cat.beta_threshold) == (4, 2)
    assert cat.set_centre_definition("BCG").centre_definition_code == 0
    with pytest.raises(ValueError):
        cat.set_centre_definition("centroid")
    with pytest.raises(ValueError):
        cat.set_shmr("custom_linear")
    with pytest.raises(ValueError):
        cat.set_shmr("custom_constant")                  # missing ratio
    assert cat.set_shmr("custom_constant", constant_ratio=50).shmr_method == "custom_constant"
    with pytest.raises(ValueError):
        cat.set_mock_ids([1, 2, 3])


def test_results_before_run_raise(mock):
    cat = RedshiftCatalog(mock["ra"], mock["dec"], mock["z"], mock["stellar_mass"])
    with pytest.raises(RuntimeError):
        cat.groups
    with pytest.raises(ValueError):
        cat.s_score()                                     # no mock ids


def test_from_table_column_mapping(mock):
    t = Table({"RA": mock["ra"], "DEC": mock["dec"], "Z": mock["z"], "SM": mock["stellar_mass"],
               "ID": np.arange(len(mock["ra"])) + 100, "GID": mock["group_id"]})
    cols = {"ra": "RA", "dec": "DEC", "redshift": "Z", "stellar_mass": "SM",
            "galaxy_id": "ID", "group_id": "GID", "completeness": None}
    cat = RedshiftCatalog.from_table(t, cols)
    np.testing.assert_array_equal(cat.gal_ids, t["ID"])
    np.testing.assert_array_equal(cat.id_group_sky, mock["group_id"])
    with pytest.raises(KeyError, match="NOPE"):
        RedshiftCatalog.from_table(t, {**cols, "ra": "NOPE"})


def test_round_sf():
    assert _round_sf(6.234) == 6.2
    assert _round_sf(2.349) == 2.3
    assert _round_sf(9.96) == 10.0
    assert _round_sf(1.04) == 1.0
    assert _round_sf(0.0) == 0.0


# ---- running ---------------------------------------------------------------

def test_run_recovers_mock_groups(run_catalog, mock):
    groups, members = run_catalog.groups, run_catalog.galaxy_groups
    assert len(members) == len(mock["ra"])
    assert members["kelpie_group_id"].min() >= 0
    # every galaxy is in exactly one group, and multiplicities add up
    assert groups["multiplicity"].sum() == len(mock["ra"])
    assert set(members["kelpie_group_id"]) == set(groups["group_id"])
    assert np.all(groups["halo_radius"] > 0)
    assert np.all(np.isfinite(groups["halo_mass"]))
    # halo masses are linear, not log10
    assert np.all(groups["halo_mass"] > 1e9)
    # most of the 30 injected groups come back with >= 3 members
    assert (groups["multiplicity"] >= 3).sum() >= 20
    assert run_catalog.s_score() > 0.2


def test_group_centre_is_a_member(run_catalog):
    g = run_catalog.groups
    m = run_catalog.galaxy_groups
    gid_of = dict(zip(m["galaxy_id"], m["kelpie_group_id"]))
    assert all(gid_of[c] == gid for c, gid in zip(g["centre_galaxy_id"], g["group_id"]))


def test_run_is_deterministic(mock, run_catalog):
    cat = RedshiftCatalog(mock["ra"], mock["dec"], mock["z"], mock["stellar_mass"],
                          completeness=mock["completeness"])
    cat.set_cosmology(H, OMEGA_M).run()
    np.testing.assert_array_equal(cat.group_ids, run_catalog.group_ids)
    # and running again on the same object gives the same answer
    np.testing.assert_array_equal(cat.run().group_ids, run_catalog.group_ids)


def test_precomputations_cached_and_invalidated():
    m = make_mock(n_groups=5, n_field=100, seed=3)
    cat = RedshiftCatalog(m["ra"], m["dec"], m["z"], m["stellar_mass"]).run()
    tree = cat._precomputed["kde_tree"]
    cat.set_free_parameters(alpha=3.0).run()
    assert cat._precomputed["kde_tree"] is tree             # reused
    cat.set_cosmology(0.7, 0.3)
    assert "kde_tree" not in cat._precomputed               # invalidated
    assert "smf_correction" not in cat._precomputed         # depends on h via stellar-mass units
    cat.run()
    assert cat._precomputed["kde_tree"] is not tree


def test_shmr_and_centre_options_run():
    m = make_mock(n_groups=5, n_field=100, seed=4)
    cat = RedshiftCatalog(m["ra"], m["dec"], m["z"], m["stellar_mass"])
    cat.run()
    const = cat.set_shmr("custom_constant", constant_ratio=100).run().groups
    # ratio applies to masses in Msun; halo mass is reported in Msun/h
    np.testing.assert_allclose(const["halo_mass"], const["group_stellar_mass"] * 100 * cat.h)
    cat.set_centre_definition("bcg").run()


def test_save_writes_parquet(run_catalog, tmp_path):
    members_path, groups_path = run_catalog.save(tmp_path / "out" / "members")
    assert members_path.name == "members.parquet"
    assert groups_path.name == "members_properties.parquet"
    assert len(Table.read(members_path)) == len(run_catalog)
    assert len(Table.read(groups_path)) == len(run_catalog.groups)


# ---- optimiser -------------------------------------------------------------

def test_optimise_on_mock_improves_score():
    m = make_mock(n_groups=15, n_field=300, seed=5)
    cat = RedshiftCatalog(m["ra"], m["dec"], m["z"], m["stellar_mass"], mock_group_ids=m["group_id"])
    start = cat.run().s_score()
    best = cat.optimise_on_mock(max_evaluations=40)
    assert best["s_score"] >= start
    assert best["n_runs"] <= 40
    for a, b, _ in best["history"]:
        assert 1.0 <= a <= 10.0 and 0.1 <= b <= 10.0
        assert a == _round_sf(a) and b == _round_sf(b)
    # catalogue left at the best parameters
    assert (cat.alpha_threshold, cat.beta_threshold) == (best["alpha"], best["beta"])
    assert cat.s_tot == pytest.approx(best["s_score"])


def test_optimise_on_mock_needs_mock_ids():
    m = make_mock(n_groups=3, n_field=20, seed=6)
    cat = RedshiftCatalog(m["ra"], m["dec"], m["z"], m["stellar_mass"])
    with pytest.raises(ValueError):
        cat.optimise_on_mock()


# ---- config mode -----------------------------------------------------------

def _write_config(tmp_path, mock, **run_options):
    t = Table({"uberID": np.arange(len(mock["ra"])) + 1000, "RAcen": mock["ra"], "Deccen": mock["dec"],
               "Z": mock["z"], "stellar_mass": mock["stellar_mass"],
               "completeness": mock["completeness"], "id_fof": mock["group_id"]})
    cat_path = tmp_path / "cat.parquet"
    t.write(cat_path)
    with open(_example_config()) as f:
        cfg = yaml.safe_load(f)
    cfg["column_names"]["group_id"] = "id_fof"
    cfg["file_locations"] = {"galaxy_catalog_path": str(cat_path),
                             "galaxy_group_path": str(tmp_path / "members.parquet"),
                             "group_properties_path": str(tmp_path / "groups.parquet")}
    cfg["run_options"].update(run_options)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path, cfg


def _example_config():
    from pathlib import Path
    return Path(__file__).resolve().parents[1] / "examples" / "example_config.yaml"


def test_example_config_parses():
    reader = ConfigReader(_example_config())
    reader.load_config()
    assert reader.get_cosmology()["h"] == pytest.approx(0.6751)
    assert reader.get_threshold_model_params()["alpha_threshold"] == 6.3
    assert reader.get_shmr_params()["method"] == "Li"


def test_config_reader_from_dict_defaults():
    reader = ConfigReader.from_dict({"cosmology": {"h": 0.7, "omega_matter": 0.3}})
    assert reader.get_run_options() == {}
    assert reader.get_mock_comparison_options() == {}
    assert reader.get_finder_options() == {}


def test_run_from_config_matches_python_api(tmp_path, mock, run_catalog):
    path, cfg = _write_config(tmp_path, mock, run_mock_comparison=True)
    cat = run_from_config(path)
    assert (tmp_path / "members.parquet").exists() and (tmp_path / "groups.parquet").exists()
    np.testing.assert_array_equal(cat.gal_ids, np.arange(len(mock["ra"])) + 1000)
    # same parameters as the example config -> same answer as the python API run
    api = RedshiftCatalog(mock["ra"], mock["dec"], mock["z"], mock["stellar_mass"],
                          completeness=mock["completeness"], mock_group_ids=mock["group_id"])
    api.apply_config(cfg).run()
    np.testing.assert_array_equal(cat.group_ids, api.group_ids)
    assert cat.s_tot == pytest.approx(api.s_score())


def test_run_from_config_dict_and_no_run(tmp_path, mock):
    _, cfg = _write_config(tmp_path, mock, run_group_finder=False)
    cat = run_from_config(cfg)
    assert not hasattr(cat, "unique_groups")
    assert not (tmp_path / "members.parquet").exists()


def test_run_from_config_mock_comparison_needs_group_id(tmp_path, mock):
    _, cfg = _write_config(tmp_path, mock, run_mock_comparison=True)
    cfg["column_names"]["group_id"] = None
    with pytest.raises(ValueError, match="group_id"):
        run_from_config(cfg)


def test_cli(tmp_path, capsys):
    m = make_mock(n_groups=5, n_field=100, seed=7)
    path, _ = _write_config(tmp_path, m, run_mock_comparison=True)
    from kelpie.__main__ import main
    assert main(["-q", str(path)]) == 0
    assert "S-score" in capsys.readouterr().out


# ---- concentration cosmology -----------------------------------------------

def test_concentration_cosmology_defaults(mock):
    cat = RedshiftCatalog(mock["ra"], mock["dec"], mock["z"], mock["stellar_mass"])
    cc = cat.concentration_cosmology
    assert cc["sigma8"] == 0.8150 and cc["ns"] == 0.9653
    assert cc["omega_baryon"] == pytest.approx(0.02226 / 0.6751**2)
    # derived baryon density follows h unless set explicitly
    cat.set_cosmology(0.7, 0.3)
    assert cat.concentration_cosmology["omega_baryon"] == pytest.approx(0.02226 / 0.7**2)


def test_set_cosmology_extra_params_optional_and_sticky(mock):
    cat = RedshiftCatalog(mock["ra"], mock["dec"], mock["z"], mock["stellar_mass"])
    cat.set_cosmology(0.7, 0.3, omega_baryon=0.045, sigma8=0.8, ns=0.96)
    cat.set_cosmology(0.7, 0.3)                       # not required; keeps the earlier values
    assert (cat.omega_baryon, cat.sigma8, cat.ns) == (0.045, 0.8, 0.96)
    cat.set_cosmology(0.7, 0.3, sigma8=0.75)
    assert (cat.omega_baryon, cat.sigma8, cat.ns) == (0.045, 0.75, 0.96)
    with pytest.raises(ValueError):
        cat.set_cosmology(0.7, 0.3, omega_baryon=0.4)  # more baryons than matter
    with pytest.raises(ValueError):
        cat.set_cosmology(0.7, 0.3, sigma8=0.0)


def test_extra_params_reach_colossus_and_only_rebuild_grids():
    from colossus.cosmology import cosmology as colossus_cosmology
    m = make_mock(n_groups=5, n_field=100, seed=8)
    cat = RedshiftCatalog(m["ra"], m["dec"], m["z"], m["stellar_mass"]).run()
    c = colossus_cosmology.getCurrent()
    assert (c.sigma8, c.ns) == (0.8150, 0.9653)
    assert c.Ob0 == pytest.approx(0.02226 / 0.6751**2)

    tree, grids = cat._precomputed["kde_tree"], cat._precomputed["lookup_grids"]
    cat.set_cosmology(cat.h, cat.omega_matter, sigma8=0.7, ns=0.95, omega_baryon=0.05)
    assert "lookup_grids" not in cat._precomputed
    assert cat._precomputed["kde_tree"] is tree       # distances/tree unaffected
    cat.run()
    c = colossus_cosmology.getCurrent()
    assert (c.sigma8, c.ns, c.Ob0) == (0.7, 0.95, 0.05)
    # lower sigma8 -> different concentrations -> different scale radii
    assert not np.allclose(cat._precomputed["lookup_grids"][2], grids[2])

    cat.set_cosmology(cat.h, cat.omega_matter)        # nothing changed -> cache kept
    assert "lookup_grids" in cat._precomputed


def test_config_extra_cosmology_keys(mock):
    cfg = {"cosmology": {"h": 0.7, "omega_matter": 0.3, "sigma8": 0.78, "ns": 0.97, "omega_baryon": 0.046}}
    cat = RedshiftCatalog(mock["ra"], mock["dec"], mock["z"], mock["stellar_mass"]).apply_config(cfg)
    assert (cat.sigma8, cat.ns, cat.omega_baryon) == (0.78, 0.97, 0.046)
    cat2 = RedshiftCatalog(mock["ra"], mock["dec"], mock["z"], mock["stellar_mass"])
    cat2.apply_config({"cosmology": {"h": 0.7, "omega_matter": 0.3}})   # optional keys absent
    assert (cat2.sigma8, cat2.ns, cat2.omega_baryon) == (0.8150, 0.9653, None)


# ---- output tables ---------------------------------------------------------

def test_output_columns_units_and_descriptions(run_catalog):
    import astropy.units as u
    from kelpie.kelpie import GALAXY_GROUP_COLUMNS, GROUP_COLUMNS
    for table, spec in ((run_catalog.groups, GROUP_COLUMNS), (run_catalog.galaxy_groups, GALAXY_GROUP_COLUMNS)):
        assert table.colnames == [name for name, _, _ in spec]
        for name, unit, description in spec:
            assert table[name].unit == unit
            assert table[name].description == description
    g = run_catalog.groups
    assert g["halo_mass"].unit.is_equivalent(u.Msun / u.Unit("littleh"))
    assert g["halo_radius"].unit.is_equivalent(u.Mpc / u.Unit("littleh"))
    assert g["group_stellar_mass"].unit == u.Msun
    assert g["centre_ra"].unit == u.deg


def test_halo_radius_consistent_with_halo_mass(run_catalog):
    from kelpie.group_probability import find_halo_r
    g = run_catalog.groups
    r = find_halo_r(np.log10(np.asarray(g["halo_mass"])), np.asarray(g["centre_redshift"]), OMEGA_M)
    np.testing.assert_allclose(g["halo_radius"], r)


def test_units_survive_save(run_catalog, tmp_path):
    members_path, groups_path = run_catalog.save(tmp_path / "m.parquet", tmp_path / "g.parquet")
    g = Table.read(groups_path)
    assert g["halo_mass"].unit == run_catalog.groups["halo_mass"].unit
    assert g["halo_radius"].unit == run_catalog.groups["halo_radius"].unit
    assert g["group_stellar_mass"].description.startswith("Total stellar mass")


def test_readme_documents_every_output_column():
    from pathlib import Path
    from kelpie.kelpie import GALAXY_GROUP_COLUMNS, GROUP_COLUMNS
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    for name, _, _ in GALAXY_GROUP_COLUMNS + GROUP_COLUMNS:
        assert f"| `{name}` |" in readme, f"{name} missing from README output tables"


def test_central_flags_match_group_centres(run_catalog):
    """Every group has exactly one central, it is the reported centre galaxy, and everyone else is a satellite."""
    cat = run_catalog
    np.testing.assert_array_equal(cat.gal_is_satellite, ~cat.gal_is_central)
    centrals = np.where(cat.gal_is_central)[0]
    assert len(centrals) == len(cat.unique_groups)
    np.testing.assert_array_equal(np.sort(centrals), np.sort(cat.group_centre_galaxy_idx))
    # each central belongs to the group it is the centre of
    np.testing.assert_array_equal(cat.group_ids[cat.group_centre_galaxy_idx], cat.unique_groups)
