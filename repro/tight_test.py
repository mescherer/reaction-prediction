"""Same model (authors' iter-9 committee), two starting paths, tight climbing-image convergence: do they reach the same saddle?"""
import os, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np; from ase.io import read, write; from ase.mep.neb import NEB; from ase.optimize import FIRE; from mace.calculators import MACECalculator
H = os.path.dirname(os.path.abspath(__file__)); A = H + "/../external/organic_neb_mace/03_ethyl_cl_f_al/iter9/"
c = MACECalculator(model_paths=[A + "MACE_1_swa.model", A + "MACE_2_swa.model"], device="cpu", default_dtype="float64")
for name, f in (("authors", A + "neb-climb.xyz"), ("ours", H + "/../runs/authors-check/neb-climb.xyz")):
    x = read(f, ":"); n = NEB(x, k=0.02, climb=True, method="aseneb", remove_rotation_and_translation=True, allow_shared_calculator=True)
    for a in x: a.calc = c
    o = FIRE(n, logfile=None)
    for tol in (0.05, 0.02, 0.01):
        ok = o.run(fmax=tol, steps=400); e = np.array([a.get_potential_energy() for a in x]); t = int(e.argmax())
        print(f"{name:8s} fmax<{tol}: converged {ok} steps {o.nsteps} barrier {e.max()-max(e[0],e[-1]):.4f} eV d(C-F) {x[t].get_distance(0,3):.3f} d(C-Cl) {x[t].get_distance(0,4):.3f} F-C-Cl {x[t].get_angle(3,0,4):.1f} F-C-C-H {[round(x[t].get_dihedral(3,0,1,h)) for h in (2,5,6,7,8) if x[t].get_distance(1,h)<1.3]}", flush=True)
