"""MP2 inputs for our path, the authors' two MP2-labelled paths, and the tops of the strict paths. Repeated endpoints run once."""
import os, json, tarfile, io, numpy as np; from ase.io import read, write
H = os.path.dirname(os.path.abspath(__file__)); A = H + "/../external/organic_neb_mace/03_ethyl_cl_f_al/"; R = H + "/../runs/iter9/"; D = H + "/mp2-paths/"
top = lambda x, n: [x[i] for i in sorted(range(1, len(x) - 1), key=lambda i: -x[i].get_potential_energy())[:n]]
S = {"ours": read(R + "neb.xyz", ":"), "authors": read(A + "iter9/neb-mp2.xyz", ":"), "mp2neb": read(A + "ab-initio-neb/11-images/neb-mp2.xyz", ":"), "ours_strict_top": top(read(R + "neb-tight.xyz", ":"), 3), "authors_climb_top": top(read(A + "iter9/neb-climb.xyz", ":"), 1)}
uniq, index = [], {}
for k, x in S.items():
    index[k] = []
    for a in x:
        d = a.get_all_distances(); j = next((i for i, b in enumerate(uniq) if abs(b.get_all_distances() - d).max() < 1e-6 and abs(b.positions - a.positions).max() < 1e-6), None)
        if j is None: j = len(uniq); uniq.append(a)
        index[k].append(j)
json.dump(index, open(D + "index.json", "w"))
with tarfile.open(D + "inputs.tar", "w") as t:
    for i, a in enumerate(uniq):
        assert a.get_chemical_symbols() == uniq[0].get_chemical_symbols()
        xyz = "\n".join("%-2s %18.12f %18.12f %18.12f" % (s, *p) for s, p in zip(a.get_chemical_symbols(), a.positions))
        b = f"! RI-MP2 6-311G(d) autoaux nofrozencore TightSCF engrad\n%scf ConvForced=1 end\n%maxcore 1500\n*xyz -1 1\n{xyz}\n*\n".encode()
        n = tarfile.TarInfo(f"{i:03d}.inp"); n.size = len(b); t.addfile(n, io.BytesIO(b))
print({k: len(v) for k, v in index.items()}, "unique calculations:", len(uniq))
