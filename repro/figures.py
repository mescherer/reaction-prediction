"""Figures 1-7 for the working document (PNG + one PDF). Barrier = E(peak) - E(F- + EtCl endpoint)."""
import os, re, json, warnings; warnings.filterwarnings("ignore")
from PIL import Image; import numpy as np; from ase.io import read; from scipy.interpolate import CubicSpline
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.backends.backend_pdf import PdfPages
H = os.path.dirname(os.path.abspath(__file__)); A = H + "/../external/organic_neb_mace/03_ethyl_cl_f_al/"; RUN = H + "/../runs/"; O = H + "/../output/figures/"
OURS, AUTH, INK, GREY = "#C8553D", "#2B6CB0", "#222222", "#8A8A8A"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555", "legend.frameon": False, "savefig.dpi": 200, "pdf.fonttype": 42})
figs = []
def done(f, n): f.savefig(O + n + ".png", bbox_inches="tight", facecolor="white"); Image.open(O + n + ".png").convert("RGB").quantize(128).save(O + n + ".png", optimize=True); figs.append(f)
def tag(ax, s, x=-0.14): ax.text(x, 1.04, s, transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom")
def load(f, key=None):  # start at the chemical reactant, F- + EtCl
    x = read(f, ":"); x = x[::-1] if x[0].get_distance(0, 3) < 1.6 else x
    e = np.array([a.info[key] if key else a.get_potential_energy() for a in x]); return x, np.array([a.get_distance(0, 4) - a.get_distance(0, 3) for a in x]), e
ox, oq, oe = load(RUN + "iter9/neb.xyz"); tx, tq, te = load(RUN + "iter9/neb-tight.xyz"); ax_, aq, ae = load(RUN + "authors-check/neb.xyz")
mx, mq, me = load(A + "ab-initio-neb/11-images/neb-mp2.xyz"); sx, sq, se = load(A + "iter9/neb.xyz"); lx, lq, le = load(A + "iter9/neb-mp2.xyz", "mp2_energy")
from mace.calculators import MACECalculator
calc = {k: MACECalculator(model_paths=[d + "MACE_1_swa.model", d + "MACE_2_swa.model"], device="cpu", default_dtype="float64") for k, d in (("ours", RUN + "iter9/"), ("auth", A + "iter9/"))}
def E(k, a, p=None): b = a.copy(); b.positions = a.positions if p is None else p; b.calc = calc[k]; return b.get_potential_energy()

# Fig 1: structures
C = {"H": ("#F4F4F4", .30), "C": ("#4A4A4A", .46), "F": ("#58B368", .46), "Cl": ("#D9A441", .62)}
def mol(ax, a, title, dash):
    p = a.positions - a.positions[0]; u = p[4] - p[3]; u /= np.linalg.norm(u); v = p[1] - (p[1] @ u) * u; v /= np.linalg.norm(v); w = np.cross(u, v)
    r = -.62; v, w = v * np.cos(r) + w * np.sin(r), w * np.cos(r) - v * np.sin(r); q = np.c_[p @ u, p @ v, p @ w]; S = a.get_chemical_symbols()
    for i in range(len(a)):
        for j in range(i):
            d = np.linalg.norm(p[i] - p[j]); hal = {i, j} & {3, 4}
            if (hal and d < 1.95 and {i, j} & {0}) or (not hal and d < (1.7 if S[i] == S[j] == "C" else 1.25)):
                ax.plot(*zip(q[i, :2], q[j, :2]), c="#777", lw=5, solid_capstyle="round", zorder=5 + (q[i, 2] + q[j, 2]) / 2)
    for k in dash: ax.plot(*zip(q[0, :2], q[k, :2]), c="#777", lw=2, ls=(0, (2, 1.5)), zorder=1)
    for i in range(len(a)):
        c, R = C[S[i]]; ax.add_patch(plt.Circle(q[i, :2], R, fc=c, ec="#333", lw=.9, zorder=5.2 + q[i, 2])); 
        if S[i] != "H": ax.text(*q[i, :2], S[i], ha="center", va="center", color="white" if S[i] == "C" else "black", fontweight="bold", zorder=20)
    for k, n in ((3, "C–F"), (4, "C–Cl")): ax.text(q[k, 0] * .55, -1.5, f"{n}\n{np.linalg.norm(p[k]):.2f} Å", ha="center", va="top", fontsize=8.5)
    ax.set_xlim(-4.1, 4.3); ax.set_ylim(-2.4, 2.5); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=10)
f, a = plt.subplots(1, 3, figsize=(10.5, 3.2)); t = int(te.argmax())
for x, m, ti, da, s in zip(a, (tx[0], tx[t], tx[-1]), ("Reactants: F⁻ + ethyl chloride\n0 eV", f"Transition state\n+{te[t]-te[0]:.3f} eV", f"Products: ethyl fluoride + Cl⁻\n{te[-1]-te[0]:.3f} eV"), ((3,), (3, 4), (4,)), "ABC"): mol(x, m, ti, da); x.text(-.02, 1.2, s, transform=x.transAxes, fontsize=13, fontweight='bold', va='top')
done(f, "fig1_reaction")

# Fig 2: training curves
f, axs = plt.subplots(1, 3, figsize=(11, 3.4))
for m, s, c in ((1, 19, OURS), (2, 20, "#7A4B94")):
    R = [json.loads(l) for l in open(RUN + f"iter9/results/MACE_{m}_run-{s}_train.txt")]; ev = [r for r in R if r["mode"] == "eval" and r["epoch"] is not None]; ep = [r["epoch"] for r in ev]
    op = {}; [op.setdefault(r["epoch"], []).append(r["loss"]) for r in R if r["mode"] == "opt"]
    axs[0].semilogy(list(op), [np.mean(v) for v in op.values()], c=c, lw=1.1, label=f"Model {m}")
    axs[1].semilogy(ep, [1000 * r["rmse_e"] for r in ev], c=c, lw=1.1); axs[2].semilogy(ep, [1000 * r["rmse_f"] for r in ev], c=c, lw=1.1)
for ax, y, s in zip(axs, ("Training loss", "Validation energy error (meV)", "Validation force error (meV/Å)"), "ABC"): ax.axvline(200, c=GREY, ls=":", lw=1); ax.set_xlabel("Epoch"); ax.set_ylabel(y); tag(ax, s, -.2)
axs[0].legend(); axs[2].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); axs[2].set_yticks([10, 20, 50, 100, 200, 500], ["10", "20", "50", "100", "200", "500"]); axs[1].text(206, axs[1].get_ylim()[1] * .55, "energy weight\nraised", fontsize=8, color="#555", va="top"); f.tight_layout(); done(f, "fig2_training")

# Fig 3: energy profile and barriers
f = plt.figure(figsize=(10, 6.4)); G = f.add_gridspec(2, 2, height_ratios=[1.35, 1]); a, b, c = f.add_subplot(G[0, 0]), f.add_subplot(G[0, 1]), f.add_subplot(G[1, :])
for ax in (a, b):
    ax.plot(aq, ae - ae[0], "-o", c=AUTH, ms=4, lw=1.3, label="Authors' models, our path search"); ax.plot(oq, oe - oe[0], "-s", c=OURS, ms=4, lw=1.3, label="Our models, same path search")
    ax.plot(mq, me - me[0], "D", c=INK, ms=6, label="Authors' MP2 path (reference)", zorder=5); ax.set_xlabel("C–Cl distance minus C–F distance (Å)"); ax.set_ylabel("Energy relative to reactants (eV)")
a.legend(fontsize=8); b.set_xlim(-.55, .55); b.set_ylim(.05, .30); b.set_title("Close-up of the barrier", fontsize=10); tag(a, "A"); tag(b, "B")
B = [("Paper text, MP2", .262, INK), ("Authors' MP2 path file", me.max() - me[0], INK), ("Paper text, MACE", .261, AUTH), ("Authors' models, our search", ae.max() - ae[0], AUTH), ("Our models, same search", oe.max() - oe[0], OURS), ("Authors' models, strict search", .2703, AUTH), ("Our models, strict search", te.max() - te[0], OURS)]
for i, (n, v, col) in enumerate(B): c.plot(v, -i, "o", c=col, ms=8); c.text(v + .0006, -i, f"{v:.3f}", va="center", fontsize=8.5)
c.set_yticks([-i for i in range(len(B))], [n for n, _, _ in B]); c.set_ylim(-6.6, .6); c.set_xlim(.255, .285); c.grid(axis="x", c="#E5E5E5"); c.set_xlabel("Barrier (eV)"); tag(c, "C", -.07)
f.tight_layout(); done(f, "fig3_energy_profile")

# Fig 4: error per structure
f, b = plt.subplots(figsize=(8.5, 3.6)); ez = {k: 1000 * (np.array([E(k, x) for x in lx]) - le) for k in calc}
for k, col, n in (("auth", AUTH, "Authors' models"), ("ours", OURS, "Our models")): b.plot(lq, ez[k], "-o", c=col, ms=4, lw=1.2, label=f"{n} (largest {abs(ez[k]).max():.1f})")
b.axhline(0, c=INK, lw=.8); b.axhspan(-11, 11, color="#EFEFEF", zorder=0); b.set_xlim(-.95, 2.2); b.text(2.2, 11.4, "paper's ±11 meV", ha="right", fontsize=8, color="#555"); b.set_xlabel("C–Cl distance minus C–F distance (Å)"); b.set_ylabel("Model minus MP2 energy (meV)"); b.set_ylim(-15, 21); b.legend(fontsize=8, loc="upper left"); f.tight_layout(); done(f, "fig4_error")

# Figs 5-7: top of the path, stopping rule, active-learning rounds
f5, a = plt.subplots(figsize=(8, 3.4)); f6, b = plt.subplots(figsize=(8, 3.2)); f7, c = plt.subplots(figsize=(8, 3.2))
P = np.array([x.positions for x in sx]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0).reshape(len(P) - 1, -1), axis=1))]; cs = CubicSpline(s, P)
k = int(se.argmax()); g = np.linspace(s[k - 1], s[k + 1], 41); e0 = E("auth", sx[0]); eg = np.array([E("auth", sx[0], cs(z)) for z in g]) - e0; em = np.array([E("auth", x) for x in sx]) - e0
a.plot(g - s[k], eg, c=AUTH, lw=1.5, label="Energy along the path"); w = (s >= g[0] - 1e-9) & (s <= g[-1] + 1e-9); a.plot(s[w] - s[k], em[w], "o", c=INK, ms=6, label="Authors' path points", zorder=6); j = int(eg.argmax()); a.plot(g[j] - s[k], eg[j], "*", c=OURS, ms=13, label=f"Actual top of this path, {eg[j]:.3f} eV", zorder=6); a.annotate(f"highest point\nused, {em[k]:.3f} eV", (0, em[k]), (-.012, em[k] - .09), fontsize=8, arrowprops=dict(arrowstyle="-", color="#777"))
a.set_ylim(.02, eg[j] + .03); a.legend(fontsize=7.5, loc="lower left"); a.set_xlabel("Distance along path from top point (Å)"); a.set_ylabel("Energy (eV)")
L = [l for l in open(RUN + "logs/tight_test.log") if l.startswith("ours")]; F = [float(re.search(r"fmax<([\d.]+)", l)[1]) for l in L]; V = [float(re.search(r"barrier ([\d.]+)", l)[1]) for l in L]; T = [int(re.search(r"\[\d+, (\d+)", l)[1]) for l in L]
b.plot(range(3), V, "-o", c=AUTH); b.set_xticks(range(3), [f"{x:g}" for x in F]); b.set_xlim(-.4, 2.5); b.set_ylim(.268, .281); b.set_xlabel("Stopping force (eV/Å), looser → stricter"); b.set_ylabel("Barrier (eV)")
for i in range(3): b.text(i + .06, V[i] + .0006, f"{V[i]:.3f} eV\nmethyl angle {T[i]}°", fontsize=8, va="bottom")
it = range(18); y = [(lambda e: e.max() - e[0])(load(A + f"iter{i}/neb.xyz")[2]) for i in it]
c.plot(it, y, "-o", c=AUTH, ms=4); c.plot(9, y[9], "o", ms=11, mfc="none", mec=OURS, mew=1.8); c.annotate("round used\nin the paper", (9, y[9]), (6.6, .165), fontsize=8, arrowprops=dict(arrowstyle="-", color="#777")); c.set_xticks(range(0, 18, 3)); c.set_xlabel("Active-learning round (authors' files)"); c.set_ylabel("Barrier (eV)")
for f, n in ((f5, "fig5_path_top"), (f6, "fig6_stopping_rule"), (f7, "fig7_rounds")): f.tight_layout(); done(f, n)
with PdfPages(O + "figures.pdf") as pdf: [pdf.savefig(x, bbox_inches="tight") for x in figs]
print("max err", {k: round(abs(v).max(), 2) for k, v in ez.items()}, "| stored top %.4f dense %.4f shift %.3f" % (em.max(), eg[j], g[j] - s[k]), "| iters 9-17", round(min(y[9:]), 4), round(max(y[9:]), 4), np.round(np.std(y[9:], ddof=1), 4), "| torsion", list(zip(F, V, T)), "| TS d", tx[t].get_distance(0, 3), tx[t].get_distance(0, 4))
q = sx[k]; pk = cs(g[j]); d = pk - pk[0]; print("top image dCF %.3f dCCl %.3f; path peak %.3f %.3f" % (q.get_distance(0, 3), q.get_distance(0, 4), np.linalg.norm(d[3]), np.linalg.norm(d[4])))
for m, r in ((1, 19), (2, 20)):
    v = {z["epoch"]: z for z in map(json.loads, open(RUN + f"iter9/results/MACE_{m}_run-{r}_train.txt")) if z["mode"] == "eval"}; print("model", m, [(q, round(1000 * v[q]["rmse_e"], 1), round(1000 * v[q]["rmse_f"], 1)) for q in (198, 398)])
