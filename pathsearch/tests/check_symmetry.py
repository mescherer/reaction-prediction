"""The energy must not depend on how a molecule is oriented or listed. usage: check_symmetry.py MODEL..."""
import sys, warnings; warnings.filterwarnings("ignore"); import numpy as np; from pathlib import Path; from ase.io import read; from scipy.spatial.transform import Rotation
from rxnpath.models import calculator, tag
R = Path(__file__).parent / "../reactions"
for name in sys.argv[1:]:
    out = []
    for r, q, m in (("hcn", 0, 1), ("sn2_f_etcl", -1, 1), ("ch3_ch4", 0, 2)):
        a = tag(read(R / f"{r}_r.xyz"), q, m); a.rattle(.05, seed=2); c = calculator(name, q, m, "cpu"); a.calc = c
        def E(b): c.reset(); return c.get_property("energy", b), c.get_property("forces", b)
        e0, f0 = E(a); rep = max(abs(E(a)[0] - e0) for _ in range(3)); de, df = [], []
        for Q in Rotation.random(12, random_state=0).as_matrix(): b = a.copy(); b.positions = a.positions @ Q.T; e, f = E(b); de.append(e - e0); df.append(np.abs(f - f0 @ Q.T).max())
        p = np.random.default_rng(0).permutation(len(a)); perm = abs(E(a[p])[0] - e0); g = f0.sum(0)
        out.append(f"{r}: repeat {1000*rep:.3f}, rotate {1000*np.ptp(de+[0]):.3f}, relist {1000*perm:.3f} meV; force under rotation {1000*max(df):.2f}, net force {1000*np.abs(g).max():.2f} meV/A")
    print(f"RESULT {name}\n  " + "\n  ".join(out), flush=True)
