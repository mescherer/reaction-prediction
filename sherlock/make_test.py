"""One MP2 test: the top structure of the authors' iteration-9 path, with the authors' ORCA settings (scripts/orca_eval.py)."""
import os; from ase.io import read, write
H = os.path.dirname(os.path.abspath(__file__)); x = read(H + "/../external/organic_neb_mace/03_ethyl_cl_f_al/iter9/neb-mp2.xyz", ":")
a = max(x[1:-1], key=lambda b: b.info["mp2_energy"]); write(H + "/mp2-test/reference.xyz", a)
xyz = "\n".join("%-2s %18.12f %18.12f %18.12f" % (s, *p) for s, p in zip(a.get_chemical_symbols(), a.positions))
open(H + "/mp2-test/orca.inp", "w").write(f"! RI-MP2 6-311G(d) autoaux nofrozencore TightSCF engrad\n%pal nprocs 8 end\n%scf ConvForced=1 end\n%maxcore 1500\n*xyz -1 1\n{xyz}\n*\n")
print(a.get_chemical_formula(), "stored MP2 energy", a.info["mp2_energy"])
