"""How well do our MACE models' forces match MP2 along our path? Data: output/our_path_mp2.xyz (20 path structures + top of the strict search)."""
from pathlib import Path; import json, numpy as np; from ase.io import read; import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = Path(__file__).parent; a = read(H / "../output/our_path_mp2.xyz", ":"); C, F, L = 0, 3, 4
xi = np.array([x.get_distance(C, L) - x.get_distance(C, F) for x in a]); M, Q = (np.array([x.arrays[k] for x in a]) for k in ("mace_forces", "mp2_forces")); D = M - Q; X = [x.positions for x in a]
def direction(k):  # unit step along the path towards the products (stored order runs products -> reactants)
    if k == 20: i = int(np.searchsorted(-xi[:20], -xi[20])); t = X[i - 1] - X[i]
    else: t = X[max(k - 1, 0)] - X[min(k + 1, 19)]
    return t / np.linalg.norm(t)
T = np.array([direction(k) for k in range(21)]); along = lambda f: (f * T).sum((1, 2)); sM, sQ = along(M), along(Q); dA = sM - sQ; dX = np.sqrt((D ** 2).sum((1, 2)) - dA ** 2)
p = slice(0, 20); rms = lambda v: float(np.sqrt((np.asarray(v) ** 2).mean())); near = np.where(np.abs(xi[p]) < .3)[0]
top = a[20]; b = [(X[20][i] - X[20][C]) / np.linalg.norm(X[20][i] - X[20][C]) for i in (F, L)]
r = dict(component_rmse_meV_A=1e3 * rms(D[p]), typical_mp2_component_meV_A=1e3 * rms(Q[p]), correlation=float(np.corrcoef(M[p].ravel(), Q[p].ravel())[0, 1]), slope_rmse_eV_A=rms(dA[p]), slope_max_mp2=float(np.abs(sQ[p]).max()), slope_correlation=float(np.corrcoef(sM[p], sQ[p])[0, 1]),
         across_rms_eV_A=rms(dX[p]), near_barrier=[dict(xi=float(xi[k]), along=float(dA[k]), across=float(dX[k])) for k in [*near, 20]], top_mp2_largest_atom_force=float(np.linalg.norm(Q[20], axis=1).max()), top_model_largest_atom_force=float(np.linalg.norm(M[20], axis=1).max()),
         top_mp2_radial_force_on_F_Cl=[float(Q[20][i] @ u) for i, u in zip((F, L), b)], atom_rmse_meV_A={f"{s}{i}": 1e3 * rms(D[p, i]) for i, s in enumerate(top.get_chemical_symbols())})
(H / "forces.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))
OURS, INK, BLUE = "#C8553D", "#222222", "#2B6CB0"; plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
f, x = plt.subplots(1, 3, figsize=(11.5, 3.6)); m = 1.08 * max(np.abs(Q[p]).max(), np.abs(M[p]).max())
x[0].plot([-m, m], [-m, m], c="#999", lw=1, zorder=0); x[0].scatter(Q[p].ravel(), M[p].ravel(), s=12, c=OURS, alpha=.6, lw=0); x[0].set(xlabel="MP2 force (eV/Å)", ylabel="Our models' force (eV/Å)", xlim=(-m, m), ylim=(-m, m), title="Every force component"); x[0].set_aspect("equal")
x[1].axhline(0, c="#bbb", lw=.8); x[1].plot(xi[p], sQ[p], "D", c=INK, ms=5, label="MP2"); x[1].plot(xi[p], sM[p], "-s", c=OURS, ms=4, lw=1.3, label="Our models", zorder=0); x[1].legend(loc="upper left"); x[1].set(ylabel="Force along the path (eV/Å)", title="Along the path: push towards products")
x[2].plot(xi[p], np.abs(dA[p]), "-o", c=BLUE, ms=4, lw=1.3, label="Error along the path"); x[2].plot(xi[p], dX[p], "-s", c=OURS, ms=4, lw=1.3, label="Error across the path"); x[2].plot(xi[20], dX[20], "*", c=OURS, ms=14, mec="white", label="Across, strict-search top"); x[2].set_ylim(-.01, .72); x[2].legend(loc="upper right", numpoints=1, fontsize=8.5); x[2].set(ylabel="Size of force error (eV/Å)", title="Where the error is")
for k, s in enumerate("ABC"): x[k].text(-.16, 1.08, s, transform=x[k].transAxes, fontsize=13, fontweight="bold")
for k in (1, 2): x[k].set_xlabel("C–Cl minus C–F distance (Å)\nreactants  →  products"); x[k].axvline(xi[20], c="#ccc", ls=":", zorder=0)
f.tight_layout(); f.savefig(H / "fig_forces.png", dpi=180, facecolor="white")
