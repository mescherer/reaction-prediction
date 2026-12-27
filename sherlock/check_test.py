"""Compare our ORCA energy and forces with the authors' stored MP2 values."""
import os, re, numpy as np; from ase.io import read; from ase.units import Hartree, Bohr
D = os.path.dirname(os.path.abspath(__file__)) + "/mp2-test/"; a = read(D + "reference.xyz"); t = open(D + "orca.out").read()
print(re.search(r"Program Version\s+\S+", t)[0], "| normal end:", "ORCA TERMINATED NORMALLY" in t)
v = [l.strip() for l in open(D + "orca.engrad") if not l.startswith("#")]; n = int(v[0]); e = float(v[1]) * Hartree; f = -np.array(v[2:2 + 3 * n], float).reshape(n, 3) * Hartree / Bohr
print("energy  ours %.6f  stored %.6f  difference %+.3f meV" % (e, a.info["mp2_energy"], 1000 * (e - a.info["mp2_energy"]))); print("largest force difference %.3f meV/A" % (1000 * abs(f - a.arrays["mp2_forces"]).max()))
