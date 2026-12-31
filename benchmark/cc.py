"""Reference barriers at OrbMol v2's structures: CCSD(T)/aug-cc-pVDZ + (MP2/CBS(T,Q) - MP2/aug-cc-pVDZ), frozen core. Argument: a reaction."""
import json, sys, time; from pathlib import Path; from ase.io import read; from pyscf import cc, gto, scf, df; from pyscf.mp import dfmp2, dfump2
H = Path(__file__).parent; EH = 627.509474; core = {"H": 0, "C": 1, "N": 1, "F": 1, "Cl": 5}
def mf(a, q, s, b):
    m = gto.M(atom=list(zip(a.get_chemical_symbols(), a.positions)), basis=b, charge=q, spin=s - 1, verbose=0, max_memory=900)
    f = (scf.RHF if s == 1 else scf.UHF)(m).density_fit(auxbasis=b + "-jkfit"); f.conv_tol = 1e-9; f.kernel(); assert f.converged; return f
def mp2(f, s, b, n): p = (dfmp2.DFMP2 if s == 1 else dfump2.DFUMP2)(f, frozen=n); p.kernel(); return p.e_corr
def parts(a, q, s):
    n = sum(core[x] for x in a.get_chemical_symbols()); r = {}
    for b in ("aug-cc-pvdz", "aug-cc-pvtz", "aug-cc-pvqz"):
        t = time.time(); f = mf(a, q, s, b); r[b] = (f.e_tot, mp2(f, s, b, n)); print("  ", b, f.mol.nao, round(time.time() - t, 1), "s", flush=True)
        if b == "aug-cc-pvdz":
            t = time.time(); c = cc.CCSD(f, frozen=n).run(); assert c.converged; r["cc"] = c.e_corr + c.ccsd_t(); r["mp2_exact"] = c.emp2; print("   CC", round(time.time() - t, 1), "s", flush=True)
    T, Q = r["aug-cc-pvtz"], r["aug-cc-pvqz"]; cbs = Q[0] + (64 * Q[1] - 27 * T[1]) / 37
    return dict(cbs_mp2=cbs, best=cbs + r["cc"] - r["mp2_exact"], tz_best=T[0] + T[1] + r["cc"] - r["mp2_exact"])
if __name__ == "__main__":
    d = H / "../pathsearch/results" / sys.argv[1] / "orbmol-v2"; r = json.loads((d / "result.json").read_text()); q, s = r["charge"], r["multiplicity"]
    A, B = parts(read(d / "ends.xyz", "0"), q, s), parts(read(d / "ts.xyz"), q, s); o = {k: (B[k] - A[k]) * EH for k in A}
    (H / f"cc_{sys.argv[1]}.json").write_text(json.dumps(o, indent=1)); print(sys.argv[1], o)
