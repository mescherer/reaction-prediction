"""Controlled test of image placement: authors' iter-9 SWA committee held fixed; each 20-image path held fixed;
only the sampling density along it changes (cubic spline through the images). Also endpoints + metadata audit."""
import os, warnings; warnings.filterwarnings("ignore")
import numpy as np; from ase.io import read; from scipy.interpolate import CubicSpline; from mace.calculators import MACECalculator
H = os.path.dirname(os.path.abspath(__file__)); A = H + "/../external/organic_neb_mace/03_ethyl_cl_f_al/"
d = lambda a: (a.get_distance(0, 3), a.get_distance(0, 4))
for f in ("r.xyz", "p.xyz"):
    a = read(A + f); print(f, a.get_chemical_symbols(), "d(C-F) %.3f d(C-Cl) %.3f" % d(a), "E %.4f" % a.get_potential_energy(), {k: a.info.get(k) for k in ("nucleophile", "leaving_group", "label", "rxn", "config")})
for f in ("iter9/train.xyz", "valid.xyz", "iter9/neb.xyz"):
    x = [a for a in read(A + f, ":") if len(a) > 1]; print(f, "symbols", {a.get_chemical_formula() for a in x}, "metadata nu/lg", {(a.info.get("nucleophile"), a.info.get("leaving_group")) for a in x})
c = MACECalculator(model_paths=[A + "iter9/MACE_1_swa.model", A + "iter9/MACE_2_swa.model"], device="cpu", default_dtype="float64")
def E(a, p): b = a.copy(); b.positions = p; b.calc = c; return b.get_potential_energy()
for name, f in (("authors' supplied path", A + "iter9/neb.xyz"), ("authors' climbing path", A + "iter9/neb-climb.xyz"), ("our NEB, authors' models", H + "/../runs/authors-check/neb.xyz"), ("our climbing NEB, authors' models", H + "/../runs/authors-check/neb-climb.xyz")):
    x = read(f, ":"); P = np.array([a.positions for a in x]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0).reshape(len(x) - 1, -1), axis=1))]
    e = np.array([E(x[0], p) for p in P]); base = max(e[0], e[-1]); t = int(e.argmax()); cs = CubicSpline(s, P)
    g = np.linspace(s[t - 1], s[t + 1], 41); eg = np.array([E(x[0], cs(q)) for q in g]); q = g[eg.argmax()]; b = x[0].copy(); b.positions = cs(q)
    print(f"{name:34s} 20 images: {e.max()-base:.4f} | densely sampled same path: {eg.max()-base:.4f} eV | peak is {q-s[t]:+.3f} A from top image (spacing {s[t+1]-s[t]:.3f}) | peak d(C-F) %.3f d(C-Cl) %.3f" % d(b), flush=True)
