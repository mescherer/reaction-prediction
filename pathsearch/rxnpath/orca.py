"""Check a finished search with quantum chemistry: write ORCA inputs, then compare energies and forces."""
import json
from pathlib import Path

import numpy as np
from ase.io import read
from ase.units import Bohr, Hartree

# OMol25's own method and grids (arXiv 2505.08762). It used ORCA 6.0.0.
OMOL25 = "! UKS wB97M-V def2-TZVPD def2/J RIJCOSX DEFGRID3 TightSCF EnGrad"
NAMES = ("reactant", "product", "ts")


def structures(run):
    run = Path(run)
    return dict(zip(NAMES, read(run / "ends.xyz", ":") + [read(run / "ts.xyz")]))


def write_inputs(run, keywords=OMOL25, cores=1, memory_mb=3000):
    """Reactant, product and transition state, each in run/orca/NAME/NAME.inp"""
    r = json.loads((Path(run) / "result.json").read_text())
    for n, a in structures(run).items():
        d = Path(run) / "orca" / n; d.mkdir(parents=True, exist_ok=True)
        xyz = "\n".join(f"{s:2s} {x:18.12f} {y:18.12f} {z:18.12f}" for s, (x, y, z) in zip(a.get_chemical_symbols(), a.positions))
        pal = f"%pal nprocs {cores} end\n" if cores > 1 else ""
        (d / f"{n}.inp").write_text(f"{keywords}\n{pal}%maxcore {memory_mb}\n*xyz {r['charge']} {r['multiplicity']}\n{xyz}\n*\n")


def engrad(path):
    v = [x.strip() for x in Path(path).read_text().splitlines() if x.strip() and not x.startswith("#")]
    n = int(v[0])
    return float(v[1]) * Hartree, -np.array(v[2:2 + 3 * n], float).reshape(n, 3) * Hartree / Bohr


def compare(run):
    """Barrier error, and the force the quantum method still sees at the model's transition state (0 if exact)."""
    s, q = structures(run), {}
    for n in NAMES:
        d = Path(run) / "orca" / n
        if "ORCA TERMINATED NORMALLY" not in (d / f"{n}.out").read_text(errors="replace"):
            raise RuntimeError(f"ORCA did not finish: {d}")
        q[n] = engrad(d / f"{n}.engrad")
    m = {n: a.get_potential_energy() for n, a in s.items()}
    out = dict(barrier_model_eV=m["ts"] - m["reactant"], barrier_reference_eV=q["ts"][0] - q["reactant"][0],
               reaction_energy_model_eV=m["product"] - m["reactant"], reaction_energy_reference_eV=q["product"][0] - q["reactant"][0],
               ts_max_force_reference=float(np.linalg.norm(q["ts"][1], axis=1).max()),
               ts_max_force_error=float(np.linalg.norm(q["ts"][1] - s["ts"].get_forces(), axis=1).max()))
    out["barrier_error_eV"] = out["barrier_model_eV"] - out["barrier_reference_eV"]
    (Path(run) / "orca_check.json").write_text(json.dumps(out, indent=1))
    return out
