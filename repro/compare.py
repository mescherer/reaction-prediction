"""Final table + figure. All 'barrier' = E(peak) - E(F- + EtCl endpoint, p.xyz)."""
import os, json; import numpy as np; from ase.io import read
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); A = H + "/../external/organic_neb_mace/03_ethyl_cl_f_al/"; O = H + "/../output/"; os.makedirs(O, exist_ok=True)
def path(f, key=None):
    x = read(f, ":")[::-1]                      # reversed: start at chemical reactant F- + EtCl
    assert x[0].get_distance(0, 4) < 1.9 and x[-1].get_distance(0, 3) < 1.5
    e = np.array([a.info[key] if key else a.get_potential_energy() for a in x]); return np.array([a.get_distance(0, 4) - a.get_distance(0, 3) for a in x]), e - e[0]
P = {"MP2 NEB, authors (climbing)": path(A + "ab-initio-neb/11-images/neb-mp2.xyz"), "Authors' stored MACE path": path(A + "iter9/neb.xyz"), "MP2 on authors' stored path": path(A + "iter9/neb-mp2.xyz", "mp2_energy"),
     "Authors' weights, our NEB": path(H + "/../runs/authors-check/neb.xyz"), "Our weights, our NEB": path(H + "/../runs/iter9/neb.xyz")}
if os.path.exists(H + "/../runs/iter9/neb-tight.xyz"): P["Our weights, tight climbing NEB"] = path(H + "/../runs/iter9/neb-tight.xyz")
res = {k: dict(barrier_eV=round(float(e.max()), 4), reaction_energy_eV=round(float(e[-1]), 4)) for k, (q, e) in P.items()}
json.dump(res, open(O + "results.json", "w"), indent=1); print(json.dumps(res, indent=1))
f, (a, b) = plt.subplots(1, 2, figsize=(10, 4)); st = {"MP2 NEB, authors (climbing)": dict(c="k", marker="D", ls="none"), "Authors' weights, our NEB": dict(c="#1f77b4", marker="o", ms=4), "Our weights, our NEB": dict(c="#d62728", marker="s", ms=4)}
for ax in (a, b):
    for k, s in st.items(): ax.plot(*P[k], label=k, lw=1.2, **s)
    ax.set_xlabel("d(C-Cl) - d(C-F) / Å"); ax.set_ylabel("Energy relative to F⁻ + EtCl / eV")
a.legend(fontsize=8); b.set_xlim(-0.5, 0.6); b.set_ylim(0.0, 0.3); b.set_title("Barrier region", fontsize=10); f.tight_layout(); f.savefig(O + "barrier_comparison.png", dpi=170)
