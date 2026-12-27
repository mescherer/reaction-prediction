"""Check a finished search with quantum chemistry: write ORCA inputs, then compare energies and forces."""
import json
import re
from pathlib import Path

import numpy as np
from ase.io import read
from ase.units import Bohr, Hartree

# OMol25's own method and grids (arXiv 2505.08762). It used ORCA 6.0.0.
# SCNL: ORCA switches to self-consistent dispersion when it computes forces, so ask for it everywhere to keep energies comparable.
OMOL25 = "! UKS wB97M-V SCNL def2-TZVPD def2/J RIJCOSX DEFGRID3 TightSCF"
NAMES = ("reactant", "product", "ts")


def structures(run):
    run = Path(run)
    return dict(zip(NAMES, read(run / "ends.xyz", ":") + [read(run / "ts.xyz")]))


def write_inputs(run, keywords=OMOL25, cores=1, memory_mb=3000):
    """Reactant, product and transition state, each in run/orca/NAME/NAME.inp. Forces only at the transition state, where they are used."""
    r = json.loads((Path(run) / "result.json").read_text())
    for n, a in structures(run).items():
        d = Path(run) / "orca" / n; d.mkdir(parents=True, exist_ok=True)
        xyz = "\n".join(f"{s:2s} {x:18.12f} {y:18.12f} {z:18.12f}" for s, (x, y, z) in zip(a.get_chemical_symbols(), a.positions))
        pal = f"%pal nprocs {cores} end\n" if cores > 1 else ""
        (d / f"{n}.inp").write_text(f"{keywords}{' EnGrad' if n == 'ts' else ''}\n{pal}%maxcore {memory_mb}\n*xyz {r['charge']} {r['multiplicity']}\n{xyz}\n*\n")


def energy(path):
    t = Path(path).read_text(errors="replace")
    if "ORCA TERMINATED NORMALLY" not in t or "SCF NOT CONVERGED" in t:
        raise RuntimeError(f"ORCA did not finish: {path}")
    return float(re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", t)[-1]) * Hartree


def forces(path):
    v = [x.strip() for x in Path(path).read_text().splitlines() if x.strip() and not x.startswith("#")]
    n = int(v[0])
    return -np.array(v[2:2 + 3 * n], float).reshape(n, 3) * Hartree / Bohr


def compare(run):
    """Barrier error, and the force the quantum method still sees at the model's transition state (0 if exact)."""
    s, d = structures(run), Path(run) / "orca"
    q = {n: energy(d / n / f"{n}.out") for n in NAMES}; f = forces(d / "ts" / "ts.engrad")
    m = {n: a.get_potential_energy() for n, a in s.items()}
    out = dict(barrier_model_eV=m["ts"] - m["reactant"], barrier_reference_eV=q["ts"] - q["reactant"],
               reaction_energy_model_eV=m["product"] - m["reactant"], reaction_energy_reference_eV=q["product"] - q["reactant"],
               ts_max_force_reference=float(np.linalg.norm(f, axis=1).max()),
               ts_max_force_error=float(np.linalg.norm(f - s["ts"].get_forces(), axis=1).max()))
    out["barrier_error_eV"] = out["barrier_model_eV"] - out["barrier_reference_eV"]
    (Path(run) / "orca_check.json").write_text(json.dumps(out, indent=1))
    return out
