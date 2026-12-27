"""Compare new MP2 energies with stored ones, and measure our models' error on our own path."""
import os, re, json, tarfile, warnings; warnings.filterwarnings("ignore")
import numpy as np; from ase.io import read; from ase.units import Hartree, Bohr
import importlib.util, sys
H = os.path.dirname(os.path.abspath(__file__)); A = H + "/../external/organic_neb_mace/03_ethyl_cl_f_al/"; R = H + "/../runs/iter9/"; D = H + "/mp2-paths/"
I = json.load(open(D + "index.json")); T = tarfile.open(D + "results.tar.gz"); E, F = {}, {}
for m in T.getmembers():
    t = T.extractfile(m).read().decode(); i = int(m.name.split("/")[0])
    if m.name.endswith(".out"): assert "ORCA TERMINATED NORMALLY" in t and "SCF NOT CONVERGED" not in t, m.name
    else:
        v = [l.strip() for l in t.splitlines() if not l.startswith("#")]; n = int(v[0]); E[i] = float(v[1]) * Hartree; F[i] = -np.array(v[2:2 + 3 * n], float).reshape(n, 3) * Hartree / Bohr
print("finished", len(E), "of", len({j for x in I.values() for j in x}))
e = {k: np.array([E[j] for j in v]) for k, v in I.items()}; bar = lambda x: x.max() - max(x[0], x[-1])
au, nb, us = read(A + "iter9/neb-mp2.xyz", ":"), read(A + "ab-initio-neb/11-images/neb-mp2.xyz", ":"), read(R + "neb.xyz", ":")
for n, k, s, f in (("authors' MACE path (20)", "authors", [a.info["mp2_energy"] for a in au], [a.arrays["mp2_forces"] for a in au]), ("authors' MP2 path (11)", "mp2neb", [a.get_potential_energy() for a in nb], [a.get_forces(apply_constraint=False) for a in nb])):
    s = np.array(s); d = e[k] - s; print(f"{n}: largest energy difference from stored {1000*abs(d).max():.3f} meV, force {1000*max(abs(F[j]-g).max() for j, g in zip(I[k], f)):.2f} meV/A; barrier ours {bar(e[k]):.4f} stored {bar(s):.4f} eV")
m = np.array([a.get_potential_energy() for a in us]); d = 1000 * (m - e["ours"])
print("our path: model barrier %.4f, MP2 on same structures %.4f eV; raw error max %.2f rmse %.2f meV; reaction energy model %.4f MP2 %.4f" % (bar(m), bar(e["ours"]), abs(d).max(), np.sqrt((d**2).mean()), min(m[0], m[-1]) - max(m[0], m[-1]), min(e["ours"][0], e["ours"][-1]) - max(e["ours"][0], e["ours"][-1])))
print("  error by structure (meV):", np.round(d, 1))
hi = max(e["ours"][0], e["ours"][-1])
for k in ("ours_strict_top", "authors_climb_top"): print(k, "MP2 barrier", np.round(e[k] - hi, 4), "MP2 max force", [round(float(np.linalg.norm(F[j], axis=1).max()), 3) for j in I[k]])
np.savez(D + "results.npz", **e)
