"""Build the example reactions from textbook geometries: one neutral, one anion, one radical."""
import os; import numpy as np; from ase import Atoms; from ase.build import molecule; from ase.io import write
H = os.path.dirname(os.path.abspath(__file__)) + "/"
def save(n, r, p, q, m, note):
    write(f"{H}{n}_r.xyz", r, format="xyz"); write(f"{H}{n}_p.xyz", p, format="xyz")
    open(f"{H}{n}.toml", "w").write(f'# {note}\nname = "{n}"\ncharge = {q}\nmultiplicity = {m}\nreactant = "{n}_r.xyz"\nproduct = "{n}_p.xyz"\n')
save("hcn", Atoms("HCN", [(0, 0, -1.07), (0, 0, 0), (0, 0, 1.15)]), Atoms("HCN", [(0, 0, 2.17), (0, 0, 0), (0, 0, 1.17)]), 0, 1, "Neutral: HCN -> HNC, hydrogen shift")
# SN2: the attacked carbon turns inside out, so its groups move to the other side; the methyl turns as one piece (mirroring it would swap its hydrogens)
a = molecule("CH3CH2Cl"); s = np.array(a.get_chemical_symbols()); cl = int(np.where(s == "Cl")[0][0]); d = a.get_all_distances()
c = min(np.where(s == "C")[0], key=lambda i: d[i, cl]); a.positions -= a.positions[c]; u = a.positions[cl] / d[c, cl]
r = a + Atoms("F", [-2.6 * u]); p = r.copy(); me = int(np.where(s == "C")[0][np.where(s == "C")[0] != c][0]); methyl = [i for i in range(len(a)) if d[me, i] < 1.2]; rest = [i for i in range(len(a)) if d[c, i] < 1.2 and i != c]
p.positions[rest] -= 2 * np.outer(p.positions[rest] @ u, u); g = p[methyl]; g.rotate(r.positions[me], r.positions[me] - 2 * (r.positions[me] @ u) * u, center=(0, 0, 0)); p.positions[methyl] = g.positions; p.positions[cl] = 3.2 * u; p.positions[-1] = -1.40 * u
# the flip leaves the methyl eclipsed with C-F, the top of its rotation barrier: turn it 60 degrees to the staggered minimum
g = p[methyl]; g.rotate(60, p.positions[me], center=p.positions[me]); p.positions[methyl] = g.positions
save("sn2_f_etcl", r, p, -1, 1, "Anion: F- + CH3CH2Cl -> CH3CH2F + Cl-")
# CH3 + CH4 -> CH4 + CH3 along z; atom 4 is the hydrogen that moves
t = lambda z, dz: [(1.03 * np.cos(k), 1.03 * np.sin(k), z + dz) for k in 2 * np.pi * np.arange(3) / 3]
save("ch3_ch4", Atoms("CH3HCH3", [(0, 0, 0), *t(0, -.36), (0, 0, 1.09), (0, 0, 3.4), *[(-x, -y, z) for x, y, z in t(3.4, 0)]]), Atoms("CH3HCH3", [(0, 0, 0), *t(0, 0), (0, 0, 2.31), (0, 0, 3.4), *[(-x, -y, z) for x, y, z in t(3.4, .36)]]), 0, 2, "Radical: CH3 + CH4 -> CH4 + CH3, hydrogen-atom transfer")
