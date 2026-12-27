"""NEB with a two-model committee, reusing the authors' initialize_neb and settings (scripts/train.py, train.sh).
usage: run_neb.py MODEL_DIR OUT.xyz   -- starts from linear interpolation between r.xyz and p.xyz, never from a supplied path."""
import sys, os, glob, warnings; warnings.filterwarnings("ignore")
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "external", "organic_neb_mace")
sys.path.insert(0, os.path.join(R, "scripts"))
from train import initialize_neb
from ase.io import read, write; from ase.optimize import FIRE; from ase.calculators.singlepoint import SinglePointCalculator
from mace.calculators.mace import MACECalculator
import numpy as np
d, out = sys.argv[1:3]; A = os.path.join(R, "03_ethyl_cl_f_al")
models = sorted(glob.glob(os.path.join(d, "MACE_*_swa.model"))); assert len(models) == 2, models
neb = initialize_neb(read(f"{A}/r.xyz"), read(f"{A}/p.xyz"), nimages=20, k=0.02, neb_method="aseneb")
calc = lambda: MACECalculator(model_paths=models, default_dtype="float64", device="cpu")
for im in neb.images: im.calc = calc()
dyn = FIRE(neb, logfile=out.replace(".xyz", ".log")); conv = dyn.run(fmax=0.05, steps=250)
def report(tag, path):
    E = np.array([im.get_potential_energy() for im in neb.images]); sd = np.array([np.sqrt(im.calc.results["energy_var"]) for im in neb.images])
    hi = max(E[0], E[-1]); ts = int(np.argmax(E)); pos = neb.images[ts].positions
    print(f"[{tag}] converged {conv}, total steps {dyn.nsteps}, residual {neb.get_residual():.4f} eV/A | forward barrier {E[ts]-hi:.4f} eV (image {ts}) | reaction energy {min(E[0],E[-1])-hi:.4f} eV | "
          f"TS d(C-F) {np.linalg.norm(pos[0]-pos[3]):.3f} d(C-Cl) {np.linalg.norm(pos[0]-pos[4]):.3f} A | max committee sd {1000*sd[1:-1].max():.2f} meV (paper threshold 9.0)", flush=True)
    frames = []
    for im, e, s in zip(neb.images, E, sd):
        a = im.copy(); a.info = {"mace_energy": e, "committee_sd": s}; a.calc = SinglePointCalculator(a, energy=e, forces=im.get_forces()); frames.append(a)
    write(path, frames)
report("NEB, paper protocol", out)
neb.climb = True; conv = dyn.run(fmax=0.05, steps=500)
report("then climbing image", out.replace(".xyz", "-climb.xyz"))
conv = dyn.run(fmax=0.01, steps=1000)
report("then tight climbing, fmax 0.01", out.replace(".xyz", "-tight.xyz"))
