"""MP2, DFT and the seven models against the coupled-cluster reference barriers. Reads mp2_*.json and cc_*.json."""
import json; from pathlib import Path; import numpy as np; import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = Path(__file__).parent; R = {"hcn": "HCN to HNC\n(neutral)", "sn2_f_etcl": "Fluoride + ethyl chloride\n(ion)", "ch3_ch4": "CH₃ + CH₄\n(radical)"}
out = {}; per = {}
for r in R:
    m = json.loads((H / f"mp2_{r}.json").read_text()); ref = json.loads((H / f"cc_{r}.json").read_text())["best"]; g = lambda k: np.array([v[k] for v in m.values()])
    out[r] = dict(reference=ref, **{k: dict(at_orbmol_v2=m["orbmol-v2"][k], low=g(k).min(), high=g(k).max(), error=m["orbmol-v2"][k] - ref) for k in ("barrier_mp2", "barrier_wb97mv")}, model_errors={n: v["barrier_model"] - ref for n, v in m.items()}, mp2_minus_dft=float((g("barrier_mp2") - g("barrier_wb97mv")).mean()))
mean = {k: float(np.mean([abs(out[r][k]["error"]) for r in R])) for k in ("barrier_mp2", "barrier_wb97mv")}; mm = {n: float(np.mean([abs(out[r]["model_errors"][n]) for r in R])) for n in out["hcn"]["model_errors"]}
o = dict(reactions=out, mean_abs_error_vs_reference=mean, models_mean_abs_error_vs_reference=mm); (H / "compare.json").write_text(json.dumps(o, indent=1, default=float)); print(json.dumps(o, indent=1, default=lambda x: round(float(x), 2)))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False}); f, x = plt.subplots(1, 3, figsize=(10.5, 2.9), sharex=True, sharey=True)
for i, (a, r) in enumerate(zip(x, R)):
    a.axvline(0, c="#222", lw=1); a.grid(axis="x", c="#E8E8E8", lw=.7); a.set_axisbelow(True); d = out[r]
    for y, k, c, s in ((0, "barrier_mp2", "#222222", "D"), (1, "barrier_wb97mv", "#2B6CB0", "o")):
        e = d[k]["error"]; a.plot([0, e], [y, y], c=c, lw=2); a.plot(e, y, s, c=c, ms=8); a.text(e + (.45 if e > 0 else -.45), y, f"{e:+.1f}".replace("-", "−"), va="center", ha="left" if e > 0 else "right")
    a.plot(list(d["model_errors"].values()), [2] * 7, "o", c="#C8553D", ms=7, alpha=.65, mew=0); a.set_title(R[r], fontsize=10); a.text(0, 1.26, "ABC"[i], transform=a.transAxes, fontsize=13, fontweight="bold", va="top"); a.tick_params(axis="y", length=0)
x[0].set_yticks(range(3), ["MP2/6-311G(d)", "ωB97M-V/def2-TZVPD", "The seven models"]); x[0].set_ylim(2.5, -.5); x[0].set_xlim(-5, 10)
f.supxlabel("Barrier minus coupled-cluster reference (kcal/mol)", fontsize=9); f.tight_layout(); f.savefig(H / "fig_mp2.png", dpi=180, facecolor="white")
