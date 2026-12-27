"""Fig. 8 of the report, plus our own path structures with model and MP2 energies and forces (output/our_path_mp2.xyz)."""
import os, json, tarfile, numpy as np; from ase.io import read, write; from ase.units import Hartree, Bohr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from PIL import Image
H = os.path.dirname(os.path.abspath(__file__)); R = H + "/../runs/iter9/"; D = H + "/mp2-paths/"; O = H + "/../output/"
I = json.load(open(D + "index.json")); T = tarfile.open(D + "results.tar.gz")
def mp2(i):
    v = [l.strip() for l in T.extractfile(f"{i:03d}/{i:03d}.engrad").read().decode().splitlines() if not l.startswith("#")]; n = int(v[0])
    return float(v[1]) * Hartree, -np.array(v[2:2 + 3 * n], float).reshape(n, 3) * Hartree / Bohr
def label(a, i, name):
    e, f = mp2(i); b = a.copy(); b.info = {"structure": name, "mace_energy": a.get_potential_energy(), "mp2_energy": e, "charge": -1}
    b.arrays["mace_forces"] = a.get_forces(apply_constraint=False); b.arrays["mp2_forces"] = f; return b
us, ti = read(R + "neb.xyz", ":"), read(R + "neb-tight.xyz", ":"); top = max(range(1, len(ti) - 1), key=lambda i: ti[i].get_potential_energy())
P = [label(a, i, f"path_{n:02d}") for n, (a, i) in enumerate(zip(us, I["ours"]))]; S = label(ti[top], I["ours_strict_top"][0], "strict_search_top"); write(O + "our_path_mp2.xyz", P + [S], format="extxyz")
q = lambda a: a.get_distance(0, 4) - a.get_distance(0, 3); g = lambda k, x: np.array([a.info[k] for a in x])
x, m, r = np.array([q(a) for a in P]), g("mace_energy", P), g("mp2_energy", P); k = 0 if x[0] < x[-1] else -1  # reactant = F- + EtCl, smallest coordinate
OURS, INK = "#C8553D", "#222222"; plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555", "legend.frameon": False})
f, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8)); s = q(S)
a.plot(x, m - m[k], "-s", c=OURS, ms=4, lw=1.3, label="Our models"); a.plot(x, r - r[k], "D", c=INK, ms=5, label="MP2, same structures")
a.plot(s, S.info["mace_energy"] - ti[k].get_potential_energy(), "*", c=OURS, ms=13, label="Our models, top of strict search"); a.plot(s, S.info["mp2_energy"] - r[k], "*", c=INK, ms=13, label="MP2, top of strict search")
a.set_xlim(-.6, .6); a.set_ylim(.05, .345); a.set_ylabel("Energy relative to reactants (eV)"); a.legend(fontsize=7.5, loc="upper left", ncols=2)
b.plot(x, 1000 * (m - r), "-s", c=OURS, ms=4, lw=1.2); b.plot(s, 1000 * (S.info["mace_energy"] - S.info["mp2_energy"]), "*", c=OURS, ms=13); b.axhline(0, c=INK, lw=.8); b.axhspan(-20, 20, color="#EFEFEF", zorder=0); b.set_ylim(-24, 24); b.text(b.get_xlim()[1], 20.6, "paper's 20 meV accuracy claim", ha="right", fontsize=8, color="#555"); b.set_ylabel("Our models minus MP2 (meV)")
for z, t in ((a, "A"), (b, "B")): z.set_xlabel("C–Cl distance minus C–F distance (Å)"); z.text(-.14, 1.03, t, transform=z.transAxes, fontsize=13, fontweight="bold")
f.tight_layout(); n = O + "figures/fig8_mp2_check.png"; f.savefig(n, dpi=200, bbox_inches="tight", facecolor="white"); Image.open(n).convert("RGB").quantize(128).save(n, optimize=True)
hi = r[k]; print("barrier model %.4f MP2 %.4f | strict top model %.4f MP2 %.4f | max err %.2f rmse %.2f | max MP2 force %.3f" % (m.max() - m[k], r.max() - hi, S.info["mace_energy"] - ti[k].get_potential_energy(), S.info["mp2_energy"] - hi, 1000 * abs(m - r).max(), 1000 * np.sqrt(((m - r) ** 2).mean()), np.linalg.norm(S.arrays["mp2_forces"], axis=1).max()))
print("error per structure, reactant first", np.round(1000 * (m - r)[::1 if k == 0 else -1], 1), "strict", round(1000 * (S.info["mace_energy"] - S.info["mp2_energy"]), 1))
