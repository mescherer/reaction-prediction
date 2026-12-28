"""Barrier error of each model against ORCA, from the stored orca_check.json files."""
import json, pathlib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = pathlib.Path(__file__).parent; KCAL = 23.0605; BLUE = "#2B6CB0"
N = {"orbmol-v2": "OrbMol v2", "dpa4-plus": "DPA4 Plus", "dpa4-air": "DPA4 Air", "mace-polar-m": "MACE-POLAR-1 medium", "mace-omol": "MACE-OMOL-0", "orbmol-v1": "OrbMol v1", "mace-polar-s": "MACE-POLAR-1 small"}
R = {"hcn": "HCN to HNC\n(neutral)", "sn2_f_etcl": "Fluoride + ethyl chloride\n(ion)", "ch3_ch4": "CH₃ + CH₄\n(radical)"}
err = {m: [json.loads((H / r / m / "orca_check.json").read_text())["barrier_error_eV"] * KCAL for r in R] for m in N}
mean = {m: sum(map(abs, v)) / len(v) for m, v in err.items()}; order = sorted(N, key=mean.get)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#555", "savefig.dpi": 200})
f, axs = plt.subplots(1, 3, figsize=(10, 3.5), sharex=True, sharey=True)
for i, (ax, t) in enumerate(zip(axs, R.values())):
    ax.axvline(0, c="#222", lw=1); ax.grid(axis="x", c="#E8E8E8", lw=.7); ax.set_axisbelow(True)
    for y, m in enumerate(order):
        e = err[m][i]; ax.plot([0, e], [y, y], c=BLUE, lw=2); ax.plot(e, y, "o", c=BLUE, ms=8)
        ax.text(e + (.3 if e >= 0 else -.3), y, f"{e:+.1f}".replace("-", "−"), va="center", ha="left" if e >= 0 else "right", color="#222")
    ax.set_title(t, fontsize=10); ax.set_xlim(-1.3, 7); ax.text(0, 1.2, "ABC"[i], transform=ax.transAxes, fontsize=13, fontweight="bold", va="top"); ax.tick_params(axis="y", length=0)
axs[0].set_yticks(range(len(order)), [N[m] for m in order]); axs[0].invert_yaxis()
f.supxlabel("Barrier error, model minus ORCA (kcal/mol)", fontsize=9); f.tight_layout()
(H / "figures").mkdir(exist_ok=True); f.savefig(H / "figures/fig1_model_error.png", facecolor="white")
for m in order: print(f"{N[m]:22}", *(f"{e:+.2f}" for e in err[m]), f"mean {mean[m]:.2f}")
