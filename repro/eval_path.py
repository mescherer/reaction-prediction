"""Energies of models on the authors' MP2-labelled iter-9 path + independent ab-initio NEB images. usage: eval_path.py MODEL..."""
import sys, os, warnings; warnings.filterwarnings("ignore")
import numpy as np; from ase.io import read; from mace.calculators import MACECalculator
A = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../external/organic_neb_mace/03_ethyl_cl_f_al/")
sets = {"iter9 path (20)": read(A + "iter9/neb-mp2.xyz", ":"), "ab-initio NEB (11)": read(A + "ab-initio-neb/11-images/neb-mp2.xyz", ":")}
stored = np.array([a.get_potential_energy() for a in read(A + "iter9/neb.xyz", ":")])
allE = {k: [] for k in sets}
def line(tag, k, e):
    x = sets[k]; q = np.array([a.info.get("mp2_energy") or a.get_potential_energy() for a in x]); b = lambda v: v.max() - max(v[0], v[-1])
    raw = 1000 * (e - q); d = 1000 * ((e - e.min()) - (q - q.min())); off = raw.mean()  # raw = paper's |E_MACE - E_MP2|
    s = f" | vs stored author energies max {1000*abs(e-stored).max():.2f} meV" if "iter9" in k else ""
    print(f"{tag:34s} {k:19s} RAW max|err| {abs(raw).max():7.4f} rmse {np.sqrt((raw**2).mean()):6.3f} | mean offset {off:+6.3f} | min-shifted max|err| {abs(d).max():7.4f} rmse {np.sqrt((d**2).mean()):6.3f} meV | barrier at these geometries: model {b(e):.4f} MP2 {b(q):.4f} eV{s}", flush=True)
for m in sys.argv[1:]:
    c = MACECalculator(model_paths=m, device="cpu", default_dtype="float64")
    for k, x in sets.items():
        e = []
        for a in x: a = a.copy(); a.calc = c; e.append(a.get_potential_energy())
        allE[k].append(np.array(e)); line("/".join(m.split("/")[-2:]), k, allE[k][-1])
for k in sets: line("MEAN of the above", k, np.mean(allE[k], axis=0))
