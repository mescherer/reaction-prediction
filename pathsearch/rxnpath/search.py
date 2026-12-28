"""Reactant + product -> path -> transition state, with checks. Works with any ASE calculator."""
import json, platform, time
from collections import OrderedDict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
from ase import units
from ase.build import minimize_rotation_and_translation
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.singlepoint import SinglePointCalculator
from ase.data import covalent_radii
from ase.io import write
from ase.mep import NEB
from ase.mep.neb import idpp_interpolate
from ase.optimize import BFGS, FIRE

from .models import tag

KCAL = units.kcal / units.mol
DEFAULTS = dict(images=8, spring=0.1, nudge=0.02, seed=0, allow_inversion=False, check_conformers=True, fmax_ends=0.02, fmax_path=0.30, fmax_climb=0.20, fmax_ts=0.01,
                steps_ends=500, steps_path=200, steps_ts=300, steps_down=500, hessian_step=0.01, imaginary_cutoff=50.0, max_gap=4.0)


class Cached(Calculator):
    """Any ASE calculator, remembering recent structures. ASE itself keeps only the last one, so a path search
    would repeat most of its work, and it ignores charge and spin when deciding whether the answer changed."""
    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(self, calc, size=200):
        super().__init__()
        self.calc, self.size, self.n, self.seen = calc, size, 0, OrderedDict()

    def check_state(self, atoms, tol=0):
        return list(all_changes)  # always come to calculate(), which looks in the cache

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        key = (atoms.numbers.tobytes(), atoms.positions.tobytes(), atoms.info.get("charge"), atoms.info.get("spin"))
        if key not in self.seen:
            self.calc.reset()
            f = np.array(self.calc.get_property("forces", atoms)); e = float(self.calc.get_property("energy", atoms))
            self.n += 1; self.seen[key] = e, f
            if len(self.seen) > self.size:
                self.seen.popitem(last=False)
        e, f = self.seen[key]
        self.results = {"energy": e, "free_energy": e, "forces": f.copy()}


def bonds(atoms, scale=1.25):
    """Set of bonded atom pairs, from covalent radii."""
    r = covalent_radii[atoms.numbers]
    d = atoms.get_all_distances()
    i, j = np.where(np.triu(d < scale * (r[:, None] + r), 1))
    return set(zip(i.tolist(), j.tolist()))


def gap(atoms):
    """Largest distance from one separate molecule to its nearest other one (0 if everything is bonded together)."""
    part = np.arange(len(atoms))
    for i, j in bonds(atoms):
        part[part == part[j]] = part[i]
    d = atoms.get_all_distances()
    return max((d[part == p][:, part != p].min() for p in set(part.tolist())), default=0.0) if len(set(part.tolist())) > 1 else 0.0


def swapped(reactant, product):
    """Atoms whose neighbours are the same four or more in both ends but in mirror-image order. Usually this means
    two equivalent hydrogens are numbered the wrong way round, which forces an absurd path."""
    def hands(a):
        near = {}
        for i, j in bonds(a):
            near.setdefault(i, set()).add(j); near.setdefault(j, set()).add(i)
        x = a.positions
        return {i: (n, np.linalg.det(x[sorted(n)[1:4]] - x[sorted(n)[0]])) for i, n in near.items() if len(n) >= 4}
    A, B = hands(reactant), hands(product)
    return [i for i in A if i in B and A[i][0] == B[i][0] and A[i][1] * B[i][1] < 0]


def frequencies(atoms, step):
    """Harmonic wavenumbers (cm-1, imaginary as negative) and mass-weighted modes; translation and rotation removed."""
    n, x0 = len(atoms), atoms.positions.copy()
    H = np.empty((3 * n, 3 * n))
    for k in range(3 * n):
        f = []
        for s in (step, -step):
            x = x0.copy(); x.flat[k] += s
            atoms.positions = x; f.append(atoms.get_forces().ravel())
        H[k] = (f[1] - f[0]) / (2 * step)
    atoms.positions = x0
    m = np.repeat(atoms.get_masses(), 3); H = (H + H.T) / 2 / np.sqrt(np.outer(m, m))
    c = x0 - atoms.get_center_of_mass()
    rigid = [np.tile(e, n) for e in np.eye(3)] + [np.cross(e, c).ravel() for e in np.eye(3)]
    u, s, _ = np.linalg.svd(np.array(rigid).T * np.sqrt(m)[:, None], full_matrices=False)
    u = u[:, s > 1e-4 * s[0]]  # 5 for a linear molecule, 6 otherwise
    P = np.eye(3 * n) - u @ u.T
    w, v = np.linalg.eigh(P @ H @ P)
    keep = np.argsort(np.abs(u.T @ v).max(axis=0))[: 3 * n - u.shape[1]]; keep.sort()
    k = units._hbar * 1e10 / np.sqrt(units._e * units._amu)  # sqrt(eV/A^2/amu) -> eV
    return np.sign(w[keep]) * np.sqrt(np.abs(w[keep])) * k / units.invcm, v[:, keep]


def settle(a, relax, cutoff=50.0, step=0.01):
    """Relaxing cannot leave a perfectly balanced point, such as an eclipsed methyl: symmetry makes every force zero.
    Push off along the unstable motion and relax again. Returns (is a true minimum, [(wavenumber, energy change in eV)])."""
    moves = []
    for attempt in range(4):
        freq, modes = frequencies(a, step); k = int(np.argmin(freq)) if len(freq) else None
        if k is None or freq[k] >= -cutoff:
            return True, moves
        if attempt < 3:
            e0 = a.get_potential_energy(); d = (modes[:, k] / np.sqrt(np.repeat(a.get_masses(), 3))).reshape(-1, 3)
            a.positions += 0.15 * d / np.linalg.norm(d, axis=1).max(); relax(a)
            moves.append((float(freq[k]), a.get_potential_energy() - e0))
    return False, moves


def rotors(atoms):
    """Single bonds that can turn: [(i, j, atoms on j's side)]. Leaves out rings, double bonds and end atoms."""
    pairs = bonds(atoms); r = covalent_radii[atoms.numbers]; out = []
    for i, j in sorted(pairs):
        side, todo = {j}, [j]
        while todo:
            k = todo.pop()
            for p in pairs - {(i, j)}:
                if k in p:
                    n = p[0] + p[1] - k
                    if n not in side:
                        side.add(n); todo.append(n)
        ends_in_atom = len(side) == 1 or sum(i in p for p in pairs) == 1
        if i not in side and not ends_in_atom and atoms.get_distance(i, j) > 0.9 * (r[i] + r[j]):
            out.append((i, j, sorted(side)))
    return out


def lower_conformer(atoms, relax, margin=0.5):
    """Turn each single bond in steps of 60 degrees, relax the best result, and return (structure, bond, energy change in eV)
    if one lies more than `margin` kcal/mol lower, else None. One bond at a time, so it is a check, not a full conformer search."""
    e0, want, best = atoms.get_potential_energy(), bonds(atoms), None
    for i, j, side in rotors(atoms):
        trials = []
        for angle in range(60, 360, 60):
            b = atoms.copy(); b.calc = atoms.calc; x = b[side]
            x.rotate(angle, b.positions[j] - b.positions[i], center=b.positions[j]); b.positions[side] = x.positions
            trials.append((b.get_potential_energy(), angle, b))
        b = min(trials, key=lambda t: t[:2])[2]; relax(b); de = b.get_potential_energy() - e0
        if bonds(b) == want and de < -margin * KCAL and (best is None or de < best[2]):
            best = b, (i, j), de
    return best


def frozen(atoms, calc, **info):
    """Copy with energy and forces stored, safe to write to a file."""
    a = atoms.copy(); a.calc = calc
    e, f = a.get_potential_energy(), a.get_forces()
    a.info.pop("charge_spin", None); a.info.update(info)
    a.calc = SinglePointCalculator(a, energy=e, forces=f)
    return a


def unsettled(path_energies, ts_energy, margin=2.0):
    """True if the rough path is still far above the refined transition state (margin in kcal/mol)."""
    return bool(max(path_energies) - ts_energy > margin * KCAL)


def search(reactant, product, calc, charge=0, multiplicity=1, out="run", name="reaction", model="custom", meta=None, **options):
    """Run the whole search. Writes path.xyz, ts.xyz and result.json to `out` and returns the result dictionary."""
    unknown = set(options) - set(DEFAULTS)
    if unknown:
        raise TypeError(f"unknown options: {', '.join(sorted(unknown))}")
    o = {**DEFAULTS, **options}
    if list(reactant.numbers) != list(product.numbers):
        raise ValueError("reactant and product must list the same atoms in the same order")
    if (sum(reactant.numbers) - charge - multiplicity) % 2 == 0:
        raise ValueError(f"charge {charge} and multiplicity {multiplicity} do not fit the number of electrons")
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    calc, t0, warn, timing = Cached(calc), time.time(), [], {}
    log = lambda s: str(out / f"{s}.log")

    def clock(stage):
        timing[stage] = round(time.time() - t0 - sum(timing.values()), 1)

    def relax(a, stage, fmax, steps):
        a.calc = calc
        if not BFGS(a, logfile=log(stage), maxstep=0.1).run(fmax=fmax, steps=steps):
            warn.append(f"{stage} did not converge")
        return a

    # 1. Relax both ends, and stop if a bond changed: the search would then be for another reaction.
    R, P = (tag(a.copy(), charge, multiplicity) for a in (reactant, product))
    want, minima_ok = (bonds(R), bonds(P)), True
    relax(R, "reactant", o["fmax_ends"], o["steps_ends"]); relax(P, "product", o["fmax_ends"], o["steps_ends"])
    for a, b, s in ((R, want[0], "reactant"), (P, want[1], "product")):
        ok, moves = settle(a, lambda x: relax(x, s, o["fmax_ends"], o["steps_ends"]), o["imaginary_cutoff"], o["hessian_step"]); minima_ok &= ok
        for f, de in moves:
            warn.append(f"the {s} was balanced on a barrier ({f:.0f} cm-1); pushed off and relaxed again ({de / KCAL:+.1f} kcal/mol)")
        if not ok:
            warn.append(f"the {s} is still not a true minimum")
        (out / f"{s}_lower.xyz").unlink(missing_ok=True)
        if o["check_conformers"] and (low := lower_conformer(a, lambda x: relax(x, f"{s}_conformer", o["fmax_ends"], o["steps_ends"]))):
            write(out / f"{s}_lower.xyz", frozen(low[0], calc))
            warn.append(f"the {s} has a lower conformer ({low[2] / KCAL:+.1f} kcal/mol) after turning bond {low[1][0]}-{low[1][1]}: see {s}_lower.xyz, and use it unless you chose this one on purpose")
        if bonds(a) != b:
            warn.append(f"bonds of the {s} changed during relaxation")
        if gap(a) > o["max_gap"]:
            warn.append(f"molecules in the {s} drifted {gap(a):.1f} A apart: some models jump in energy when molecules leave each other's range")
    ends = bonds(R), bonds(P)
    mirrored = swapped(R, P)
    if mirrored and not o["allow_inversion"]:
        raise ValueError(f"the groups around atom(s) {mirrored} are mirror images in the reactant and product, although no bond there changes. "
                         "Swap two equivalent atoms in one file, or set allow_inversion=true if this is intended")
    minimize_rotation_and_translation(R, P); clock("ends")

    # 2. Nudged elastic band: rough first, then push the highest structure to the top.
    path = [R] + [R.copy() for _ in range(o["images"])] + [P]
    neb = NEB(path, k=o["spring"], method="improvedtangent", allow_shared_calculator=True)
    neb.interpolate()
    noise = np.random.default_rng(o["seed"])  # small and repeatable: stops atoms passing straight through each other
    for a in path[1:-1]:
        a.positions += noise.normal(0, o["nudge"], a.positions.shape)
    idpp_interpolate(path, traj=None, log=None)
    for a in path:
        a.calc = calc
    FIRE(neb, logfile=log("path")).run(fmax=o["fmax_path"], steps=o["steps_path"]); neb.climb = True
    if not FIRE(neb, logfile=log("climb")).run(fmax=o["fmax_climb"], steps=o["steps_path"]):
        warn.append("path did not converge")
    images = [frozen(a, calc, image=i) for i, a in enumerate(path)]; write(out / "path.xyz", images)
    e = np.array([a.get_potential_energy() for a in images]); top = 1 + int(e[1:-1].argmax()); clock("path")
    minima = [i for i in range(1, len(e) - 1) if e[i] < min(e[i - 1], e[i + 1]) - 0.5 * KCAL]
    if minima:
        warn.append(f"possible intermediate at path structure {minima}: consider splitting the reaction")

    # 3. Refine the top to a true saddle point.
    from sella import Sella
    ts = tag(images[top].copy(), charge, multiplicity); ts.calc = calc
    Sella(ts, order=1, internal=False, logfile=log("ts")).run(fmax=0.7 * o["fmax_ts"], steps=o["steps_ts"])
    ts_force = float(np.linalg.norm(ts.get_forces(), axis=1).max())  # measured here: Sella's log runs one step behind
    clock("ts")

    # 4. Checks: one imaginary mode, and sliding down each side reaches the two ends.
    freq, modes = frequencies(ts, o["hessian_step"]); n_imag = int((freq < -o["imaginary_cutoff"]).sum())
    step = (modes[:, 0] / np.sqrt(np.repeat(ts.get_masses(), 3))).reshape(-1, 3); step *= 0.1 / np.linalg.norm(step, axis=1).max()
    down = []
    for sign, s in ((1, "down_a"), (-1, "down_b")):
        a = ts.copy(); a.positions += sign * step; down.append(relax(a, s, o["fmax_ends"] * 2.5, o["steps_down"]))
    found = [bonds(a) for a in down]
    connects = ends[0] != ends[1] and (found == list(ends) or found == list(ends)[::-1])
    clock("checks")

    TS = frozen(ts, calc, imaginary_cm1=float(freq[0])); eR, eP, eT = R.get_potential_energy(), P.get_potential_energy(), TS.get_potential_energy()
    if unsettled(e, eT):
        warn.append(f"path structures lie up to {(e.max() - eT) / KCAL:.0f} kcal/mol above the transition state: the path did not settle, so trust only the transition state and the ends")
    write(out / "ts.xyz", TS); write(out / "ends.xyz", [frozen(R, calc), frozen(P, calc)]); write(out / "down.xyz", [frozen(a, calc) for a in down])

    def v(p):
        try:
            return version(p)
        except PackageNotFoundError:
            return None
    checks = dict(ts_converged=ts_force <= o["fmax_ts"] * 1.001, one_imaginary_mode=n_imag == 1, connects_reactant_and_product=bool(connects), ends_are_minima=minima_ok)
    result = dict(reaction=name, model=model, passed=all(checks.values()), checks=checks, warnings=warn,
                  barrier_eV=eT - eR, reverse_barrier_eV=eT - eP, reaction_energy_eV=eP - eR,
                  barrier_kcal=(eT - eR) / KCAL, reaction_energy_kcal=(eP - eR) / KCAL, path_top_eV=float(e[top] - e[0]),
                  imaginary_cm1=float(freq[0]), n_imaginary=n_imag, ts_max_force=ts_force, charge=charge, multiplicity=multiplicity, formula=str(R.symbols),
                  evaluations=calc.n, seconds=timing, settings=o, meta=meta or {},
                  versions={"python": platform.python_version(), "machine": platform.machine(), **{p: v(p) for p in ("rxnpath", "ase", "sella", "torch", "mace-torch", "orb-models", "deepmd-kit")}})
    (out / "result.json").write_text(json.dumps(result, indent=1))
    return result
