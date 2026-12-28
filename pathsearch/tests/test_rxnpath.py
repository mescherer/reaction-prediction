import json, sys, pathlib; import numpy as np, pytest; from ase import Atoms, units; from ase.build import molecule; from ase.calculators.emt import EMT
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from toy import DoubleWell; from rxnpath import models, orca, search as S; from rxnpath.cli import main
w = lambda s: Atoms("OHO", [(0, 0, 0), (0, 0, 1.5 + s), (0, 0, 3)])
def test_toy_forces_match_energy():
    a = Atoms("OHO", [(0, .1, 0), (.1, 0, 1.2), (.05, 0, 3.1)]); a.calc = DoubleWell(); f = a.get_forces().copy(); n = np.empty((3, 3)); x = a.positions.copy()
    for i in range(9):
        e = []
        for d in (1e-5, -1e-5): y = x.copy(); y.flat[i] += d; a.positions = y; e.append(a.get_potential_energy())
        n.flat[i] = -(e[0] - e[1]) / 2e-5
    assert np.allclose(f, n, atol=1e-6)
def test_known_barrier(tmp_path):
    r = S.search(w(-.5), w(.5), DoubleWell(), multiplicity=2, out=tmp_path, images=5)
    assert r["passed"], r; assert r["barrier_eV"] == pytest.approx(.5, abs=1e-4); assert abs(r["reaction_energy_eV"]) < 1e-4; assert r["evaluations"] > 0
    assert json.loads((tmp_path / "result.json").read_text())["n_imaginary"] == 1
    orca.write_inputs(tmp_path); assert "*xyz 0 2" in (tmp_path / "orca/ts/ts.inp").read_text(); assert all("SCNL" in (tmp_path / f"orca/{n}/{n}.inp").read_text() for n in orca.NAMES)
def test_orca_compare(tmp_path):
    S.search(w(-.5), w(.5), DoubleWell(), multiplicity=2, out=tmp_path, images=3); orca.write_inputs(tmp_path)
    for n, a in orca.structures(tmp_path).items():
        d = tmp_path / "orca" / n; e = (a.get_potential_energy() + (.1 if n == "ts" else 0)) / units.Hartree; (d / f"{n}.out").write_text(f"FINAL SINGLE POINT ENERGY   {e:.12f}\nORCA TERMINATED NORMALLY"); assert ("EnGrad" in (d / f"{n}.inp").read_text()) == (n == "ts")
        (d / f"{n}.engrad").write_text("# n\n 3\n# e\n %.12f\n# g\n" % e + "\n".join(" %.12f" % g for g in (-a.get_forces() * units.Bohr / units.Hartree).ravel()))
    c = orca.compare(tmp_path); assert c["barrier_error_eV"] == pytest.approx(-.1, abs=1e-6); assert c["ts_max_force_error"] < 1e-6
    (tmp_path / "orca/reactant/reactant.out").write_text("FINAL SINGLE POINT ENERGY -1.0\naborted")
    with pytest.raises(RuntimeError, match="did not finish"): orca.compare(tmp_path)
def test_same_ends_fail_connection(tmp_path): assert not S.search(w(-.5), w(-.49), DoubleWell(), multiplicity=2, out=tmp_path, images=3, steps_path=5)["checks"]["connects_reactant_and_product"]
def test_bad_input(tmp_path):
    with pytest.raises(ValueError, match="same atoms"): S.search(w(0), Atoms("HOO", w(0).positions), DoubleWell(), out=tmp_path)
    with pytest.raises(ValueError, match="electrons"): S.search(w(0), w(0), DoubleWell(), multiplicity=1, out=tmp_path)
    with pytest.raises(TypeError, match="unknown options"): S.search(w(0), w(0), DoubleWell(), multiplicity=2, out=tmp_path, imges=3)
def test_frequencies_match_ase():
    from ase.optimize import BFGS; from ase.vibrations import Vibrations; import tempfile
    a = molecule("H2O"); a.calc = EMT(); BFGS(a, logfile=None).run(1e-4); f, _ = S.frequencies(a, .01)
    v = Vibrations(a, name=tempfile.mkdtemp() + "/v"); v.run(); q = np.sort(v.get_frequencies().real)[-3:]; assert len(f) == 3; assert np.allclose(np.sort(f), q, rtol=.01)
def test_linear_molecule_mode_count():
    a = Atoms("N2", [(0, 0, 0), (0, 0, 1.0)]); a.calc = EMT(); assert len(S.frequencies(a, .01)[0]) == 1
def test_plug_in_from_command_line(tmp_path):
    from ase.io import write; write(tmp_path / "r.xyz", w(-.5)); write(tmp_path / "p.xyz", w(.5)); (tmp_path / "x.toml").write_text('multiplicity = 2\nreactant = "r.xyz"\nproduct = "p.xyz"\n[options]\nimages = 3\n')
    assert main(["run", str(tmp_path / "x.toml"), "--model", "toy:make", "--out", str(tmp_path / "o")]) == 0; assert (tmp_path / "o/x/toy_make/result.json").exists()
def test_checksum_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("RXNPATH_MODELS", str(tmp_path)); (tmp_path / "MACE-POLAR-1-S.model").write_text("bad")
    with pytest.raises(ValueError, match="checksum"): models.weights("mace-polar-s")
def test_cache_saves_work_and_sees_charge():
    c = S.Cached(DoubleWell()); a, b = models.tag(w(-.5), 0, 2), models.tag(w(.1), 0, 2)
    for _ in range(3):
        for x in (a, b): x.calc = c; x.get_potential_energy(); x.get_forces()
    assert c.n == 2; models.tag(a, 1, 1); a.get_potential_energy(); assert c.n == 3
def test_swapped_hydrogens_are_caught():
    a = molecule("CH4"); b = a.copy(); b.positions[[1, 2]] = b.positions[[2, 1]]; assert S.swapped(a, a) == [] and S.swapped(a, b) == [0]
    c = a.copy(); c.positions[[1, 2, 3]] = c.positions[[2, 3, 1]]; assert S.swapped(a, c) == []
def test_drifting_molecules_are_measured():
    a = molecule("CH4"); b = a.copy(); b.translate((8, 0, 0)); assert S.gap(a) == 0; d = (a + b).get_all_distances()[:5, 5:].min(); assert S.gap(a + b) == pytest.approx(d); assert d > S.DEFAULTS["max_gap"]

def test_unsettled_path_is_flagged(): assert S.unsettled([0, 4.9, -.2], .78) and not S.unsettled([0, .785, 0], .78)

def test_sn2_product_is_staggered():
    from ase.io import read; a = read(pathlib.Path(S.__file__).parent.parent / "reactions/sn2_f_etcl_p.xyz"); s = a.get_chemical_symbols(); f = s.index("F"); c = min((i for i, x in enumerate(s) if x == "C"), key=lambda i: a.get_distance(i, f)); m = next(i for i, x in enumerate(s) if x == "C" and i != c)
    assert min(abs((a.get_dihedral(f, c, m, h) + 180) % 360 - 180) for h, x in enumerate(s) if x == "H" and a.get_distance(h, m) < 1.3) == pytest.approx(60, abs=3)

class Springs(S.Calculator):
    """Springs hold bonds and angles at a reference shape; atoms further apart repel, so staggered and anti are lowest."""
    implemented_properties = ["energy", "forces"]
    def __init__(self, ref):
        super().__init__(); n = len(ref); A = np.zeros((n, n), int)
        for i, j in S.bonds(ref): A[i, j] = A[j, i] = 1
        self.near = (A + A @ A > 0) & ~np.eye(n, dtype=bool); self.far = ~self.near & ~np.eye(n, dtype=bool); self.d0 = ref.get_all_distances()
    def calculate(self, atoms=None, properties=("energy",), system_changes=S.all_changes):
        super().calculate(atoms, properties, system_changes); x = atoms.positions; v = x[:, None] - x; d = np.linalg.norm(v, axis=2) + np.eye(len(x))
        e = np.where(self.near, 10 * (d - self.d0) ** 2, 0) + np.where(self.far, 20 / d ** 6, 0); g = np.where(self.near, 20 * (d - self.d0), 0) - np.where(self.far, 120 / d ** 7, 0)
        self.results = {"energy": e.sum() / 2, "forces": -((g / d)[:, :, None] * v).sum(1)}
def relaxed(a):
    from ase.optimize import BFGS; BFGS(a, logfile=None, maxstep=.1).run(1e-4, 2000); return a
def turned(a, angle):
    i, j, side = next(r for r in S.rotors(a) if a.numbers[r[0]] == a.numbers[r[1]] == 6 and (len(a) < 10 or min(len(r[2]), len(a) - len(r[2])) > 4)); b = a.copy(); x = b[side]
    x.rotate(angle, b.positions[j] - b.positions[i], center=b.positions[j]); b.positions[side] = x.positions; return b
def test_eclipsed_guess_is_pushed_off():
    ref = molecule("C2H6"); calc = Springs(ref); good = ref.copy(); good.calc = calc; relaxed(good); bad = turned(good, 60); bad.calc = calc; relaxed(bad)
    gap = bad.get_potential_energy() - good.get_potential_energy(); assert gap > .01 and np.linalg.norm(bad.get_forces(), axis=1).max() < .005  # zero force, wrong structure
    assert S.lower_conformer(bad, relaxed, margin=0)[2] == pytest.approx(-gap, abs=1e-3)  # the bond-turning check sees it on its own
    ok, moves = S.settle(bad, relaxed, cutoff=20); assert ok and len(moves) == 1; assert bad.get_potential_energy() == pytest.approx(good.get_potential_energy(), abs=1e-3)
    assert S.settle(good, relaxed, cutoff=20) == (True, []) and S.lower_conformer(good, relaxed, margin=.05) is None
def test_wrong_conformer_is_reported():
    ref = molecule("trans-butane"); calc = Springs(ref); anti = ref.copy(); anti.calc = calc; relaxed(anti); gauche = turned(anti, 120); gauche.calc = calc; relaxed(gauche)
    assert S.settle(gauche, relaxed, cutoff=20) == (True, [])  # a true minimum, so only turning the bond can reveal it
    low = S.lower_conformer(gauche, relaxed, margin=.05); assert low and low[2] == pytest.approx(anti.get_potential_energy() - gauche.get_potential_energy(), abs=1e-3); assert S.lower_conformer(anti, relaxed, margin=.05) is None
def test_only_single_chain_bonds_turn():
    n = lambda m: len(S.rotors(molecule(m))); assert [n(m) for m in ("CH4", "HCN", "C2H4", "C6H6", "C3H6_D3h", "C2H6", "trans-butane")] == [0, 0, 0, 0, 0, 1, 3]
def test_end_that_is_not_a_minimum_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "settle", lambda *a: (False, [])); r = S.search(w(-.5), w(.5), DoubleWell(), multiplicity=2, out=tmp_path, images=5); assert not r["passed"] and not r["checks"]["ends_are_minima"]
