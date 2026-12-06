import numpy as np
import pytest

from opentracer.lpsf import export_result, read_lpsf, write_lpsf
from opentracer.materials import Material, MaterialLibrary, parse_formula
from opentracer.physics import bethe_stopping
from opentracer.simulation import Layer, SimParams, SimResult, Simulator


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    return MaterialLibrary(path=str(tmp_path_factory.mktemp("cfg") / "materials_user.json"))


@pytest.fixture(scope="module")
def result(lib):
    p = SimParams(layers=[Layer("PMMA", 100.0), Layer("Si", 700000.0)], energy_kev=20.0,
                  n_electrons=4000, seed=7)
    return Simulator(p, lib).run()


def test_parse_formula():
    assert parse_formula("C5H8O2") == {"C": 5, "H": 8, "O": 2}
    assert parse_formula("Ca(OH)2") == {"Ca": 1, "O": 2, "H": 2}
    assert parse_formula("SiO1.5") == {"Si": 1, "O": 1.5}
    with pytest.raises(ValueError):
        parse_formula("Xx2")


def test_stopping_power_matches_estar_water(lib):
    w = lib.get("Water")
    # NIST ESTAR collision stopping power of water, MeV cm^2/g
    for e, ref in ((10e3, 22.56), (20e3, 13.17), (50e3, 6.603)):
        s = bethe_stopping(np.array([e]), w.electron_density(), w.mean_excitation_energy())[0]
        assert s * 1e7 / 1e6 / w.density == pytest.approx(ref, rel=0.02)


def test_user_materials_roundtrip(tmp_path):
    path = str(tmp_path / "m.json")
    lib = MaterialLibrary(path=path)
    lib.add(Material("MyResist", "C8H8", 1.05))
    lib.save_user()
    assert MaterialLibrary(path=path).get("MyResist").formula == "C8H8"
    with pytest.raises(ValueError):
        lib.remove("Si")


def test_energy_is_conserved(result):
    s = result.energy_summary()
    total = s["backscattered"] + s["detected absorbed"] + s["other absorbed"] + s["transmitted"]
    assert total == pytest.approx(s["total"], rel=1e-9)
    assert 0.05 < s["backscatter coefficient"] < 0.3    # silicon at 20 keV


def test_psf_normalization(result):
    """sum(y * ring area) * 1e-9 is the deposited energy per nm depth per electron."""
    zc, e_per_nm = result.depth_profile()
    for iz, z in enumerate(zc):
        x, y, z_out = result.psf(z)
        assert z_out == pytest.approx(z)
        assert x[0] == 0 and y[-1] == 0
        ring = np.sum(y[:-1] * np.pi * np.diff(x ** 2)) * 1e-9
        assert ring == pytest.approx(e_per_nm[iz], rel=1e-9)


def test_lpsf_roundtrip(result, tmp_path):
    path = str(tmp_path / "out.lpsf")
    zc, n = export_result(result, path, 45.0)
    ref = read_lpsf(path)
    x, y, _ = result.psf(45.0)
    assert len(ref.x) == n
    np.testing.assert_allclose(ref.x, x, rtol=1e-15)
    np.testing.assert_allclose(ref.y, y, rtol=1e-15)
    assert ref.z_um == pytest.approx(zc / 1000.0)
    assert ref.energy_kv == 20 and ref.electrons == result.n_done
    assert ref.stack == [("PMMA", 100.0), ("Si", 700000.0)]
    assert ref.comment_value("primary") == result.n_done


def test_write_uncompressed_and_read(tmp_path):
    path = str(tmp_path / "plain.lpsf")
    write_lpsf(path, [0, 1, 2], [5.0, 1.0, 0.0], 50, 0.045, 10, "test 1.0", [("PMMA", 100)],
               ["a & b"], compress=False)
    ref = read_lpsf(path)
    assert ref.comments == ["a & b"]
    assert ref.ring_integral() == pytest.approx((5.0 * np.pi + 1.0 * 3 * np.pi) * 1e-9)


def test_results_npz_roundtrip(result, tmp_path):
    path = str(tmp_path / "r.npz")
    result.save_npz(path)
    back = SimResult.load_npz(path)
    np.testing.assert_array_equal(back.tally, result.tally)
    assert back.params.layers == result.params.layers


def test_auto_depth_mesh(lib):
    p = SimParams(layers=[Layer("PMMA", 1000.0), Layer("Si", 700000.0)])
    s = Simulator(p, lib)
    assert s.dz == 50.0 and s.nz == 20       # auto: min(T/10, 50 nm)
    p = SimParams(layers=[Layer("PMMA", 100.0), Layer("Si", 700000.0)])
    assert Simulator(p, lib).dz == 10.0


def test_validation_errors(lib):
    with pytest.raises(KeyError):
        Simulator(SimParams(layers=[Layer("Unobtainium", 10)]), lib)
    with pytest.raises(ValueError):
        Simulator(SimParams(se_cutoff_ev=40, e_stop_ev=50), lib)
