"""Every model: does it load, how fast is it, and do its forces match its energy? usage: check_models.py MODEL..."""
import sys, time, resource, warnings; warnings.filterwarnings("ignore"); import numpy as np; from pathlib import Path; from ase.io import read
from rxnpath.models import calculator, tag
R = Path(__file__).parent / "../reactions"
for name in sys.argv[1:]:
    t = time.time(); a = tag(read(R / "sn2_f_etcl_r.xyz"), -1, 1); a.calc = calculator(name, -1, 1, "cpu"); a.get_forces(); load = time.time() - t
    rng = np.random.default_rng(1); a.rattle(.05, seed=1); d = rng.normal(size=a.positions.shape); d /= np.linalg.norm(d); f = (a.get_forces() * d).sum(); x = a.positions.copy(); e = []; t = time.time()
    for s in (.005, -.005): a.positions = x + s * d; e.append(a.get_potential_energy()); a.get_forces()
    dt = (time.time() - t) / 2; ref = a.get_potential_energy(); q = tag(a.copy(), 0, 2); q.calc = a.calc; q.calc.reset()  # ASE would reuse the old answer: it ignores charge
    g = q.get_potential_energy() - ref
    print(f"RESULT {name:18s} load {load:5.1f} s | {dt:6.2f} s per structure | force {f:+.4f} vs energy slope {-(e[0]-e[1])/.01:+.4f} eV/A | energy {e[0]:.3f} | removing the electron costs {g:+.2f} eV | peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30:.1f} GB", flush=True)
