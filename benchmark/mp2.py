"""MP2/6-311G(d), all electrons correlated (the settings of Experiment 1), on every reactant, transition state and product of the
benchmark. First argument: a reaction, or "check" to compare with our ORCA RI-MP2 energies. PySCF, no RI approximation."""
import json, sys; from pathlib import Path; from ase.io import read; from pyscf import gto, mp, scf
H = Path(__file__).parent; R = H / "../pathsearch/results"; EV = 27.211386245988; KCAL = 23.060548
def energy(a, q, mult, basis="6-311g*"):
    m = gto.M(atom=list(zip(a.get_chemical_symbols(), a.positions)), basis=basis, charge=q, spin=mult - 1, verbose=0, max_memory=1500)
    f = (scf.RHF if mult == 1 else scf.UHF)(m); f.conv_tol = 1e-10; f.kernel(); assert f.converged
    return mp.MP2(f).run().e_tot * EV, (f.spin_square()[0] if mult > 1 else 0.0)
if __name__ == "__main__":
    what = sys.argv[1]; out = {}
    if what == "check":
        a = read(H / "../output/our_path_mp2.xyz", ":"); mine = [energy(x, -1, 1)[0] for x in a]; ref = [x.info["mp2_energy"] for x in a]
        d = [1000 * (m - r) for m, r in zip(mine, ref)]; mean = sum(d) / len(d); out = dict(structures=len(d), mean_offset_meV=mean, largest_deviation_from_offset_meV=max(abs(x - mean) for x in d), our_path_barrier_eV=[max(e[:20]) - e[19] for e in (mine, ref)])
    else:
        for d in sorted((R / what).iterdir()):
            r = json.loads((d / "result.json").read_text()); q, s = r["charge"], r["multiplicity"]; ends = read(d / "ends.xyz", ":")
            (eR, _), (eP, _), (eT, s2) = (energy(x, q, s) for x in (*ends, read(d / "ts.xyz")))
            o = json.loads((d / "orca_check.json").read_text()); out[d.name] = dict(barrier_mp2=(eT - eR) * KCAL, reaction_energy_mp2=(eP - eR) * KCAL, ts_spin_square=float(s2), barrier_model=r["barrier_kcal"], barrier_wb97mv=o["barrier_reference_eV"] * KCAL)
    (H / f"mp2_{what}.json").write_text(json.dumps(out, indent=1)); print(what, json.dumps(out, indent=None))
