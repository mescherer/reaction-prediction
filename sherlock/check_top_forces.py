"""At each path top: model force vs MP2 force, and MP2 forces along the reaction direction vs across it."""
import os, json, tarfile, numpy as np; from ase.io import read; from ase.units import Hartree, Bohr
H = os.path.dirname(os.path.abspath(__file__)); A = H + "/../external/organic_neb_mace/03_ethyl_cl_f_al/"; R = H + "/../runs/iter9/"; D = H + "/mp2-paths/"
I = json.load(open(D + "index.json")); T = tarfile.open(D + "results.tar.gz")
def mp2(i):
    v = [l.strip() for l in T.extractfile(f"{i:03d}/{i:03d}.engrad").read().decode().splitlines() if not l.startswith("#")]; n = int(v[0]); return -np.array(v[2:2+3*n], float).reshape(n, 3) * Hartree / Bohr
def rep(name, x, idx):
    e = [a.get_potential_energy() for a in x]; t = 1 + int(np.argmax(e[1:-1])); f = x[t].get_forces(apply_constraint=False); g = mp2(idx(t)); tau = x[t+1].positions - x[t-1].positions; tau /= np.linalg.norm(tau)
    mx = lambda q: np.linalg.norm(q, axis=1).max(); par = (g * tau).sum(); per = g - par * tau
    w = np.linalg.norm(g - f, axis=1); print(f"{name:26s} stored/model max force {mx(f):.3f} | MP2 max {mx(g):.3f}, along path {abs(par):.3f}, across {mx(per):.3f} | force error by atom {dict(zip([s+str(i) for i, s in enumerate(x[t].get_chemical_symbols())], np.round(w, 3)))} | dCF {x[t].get_distance(0,3):.3f} dCCl {x[t].get_distance(0,4):.3f}")
tight = read(R + "neb-tight.xyz", ":"); rep("ours strict", tight, lambda t: I["ours_strict_top"][0])
rep("authors climb", read(A + "iter9/neb-climb.xyz", ":"), lambda t: I["authors_climb_top"][0])
nb = read(A + "ab-initio-neb/11-images/neb-mp2.xyz", ":"); rep("authors MP2 NEB", nb, lambda t: I["mp2neb"][t])
us = read(R + "neb.xyz", ":"); d = [np.linalg.norm(mp2(j) - a.get_forces(apply_constraint=False), axis=1).max() for j, a in zip(I["ours"], us)]; print("our path, largest force error per structure:", np.round(d, 2))
k = max(range(11), key=lambda i: abs(mp2(I["mp2neb"][i]) - nb[i].get_forces(apply_constraint=False)).max()); q = mp2(I["mp2neb"][k]) - nb[k].get_forces(apply_constraint=False); print("MP2 path worst image", k, "mean force diff", np.round(q.mean(0), 4), "max after removing", round(abs(q - q.mean(0)).max(), 5))
tr = [a for a in read(A + "iter9/train.xyz", ":") if len(a) > 1]; print("training structures within 0.25 A of the top (both C-F and C-Cl):", sum(abs(a.get_distance(0,3)-2.10) < .25 and abs(a.get_distance(0,4)-2.17) < .25 for a in tr), "| training range near top:", sorted([(round(a.get_distance(0,3),2), round(a.get_distance(0,4),2)) for a in tr if 1.6 < a.get_distance(0,3) < 2.5 and a.get_distance(0,4) < 2.9]))
