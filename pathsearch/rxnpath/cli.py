"""rxnpath models | run REACTION.toml --model NAME [NAME ...] | table RUNS | orca-write RUN ... | orca-check RUN ..."""
import argparse, json, subprocess, sys, tomllib
from pathlib import Path

from .models import MODELS, calculator


def run(toml, model, out, device, extra):
    from ase.io import read
    from .search import search
    toml = Path(toml); r = tomllib.loads(toml.read_text()); m = MODELS.get(model)
    options = {**(m.options if m else {}), **r.get("options", {}), **extra}; q, s = r.get("charge", 0), r.get("multiplicity", 1); name = r.get("name", toml.stem)
    meta = dict(weights_sha256=m.sha256, licence=m.licence, reference_method=m.reference) if m else {}
    x = search(read(toml.parent / r["reactant"]), read(toml.parent / r["product"]), calculator(model, q, s, device), q, s,
               Path(out) / name / model.replace(":", "_"), name, model, meta, **options)
    print(table([x])); [print("  warning:", w) for w in x["warnings"]]
    return x


def table(results):
    head = f"{'reaction':18s} {'model':18s} {'barrier':>8s} {'reaction E':>10s} {'imag cm-1':>10s} {'evals':>6s} {'min':>6s}  checks"
    row = lambda r: (f"{r['reaction']:18s} {r['model']:18s} {r['barrier_kcal']:8.2f} {r['reaction_energy_kcal']:10.2f} {r['imaginary_cm1']:10.0f} {r['evaluations']:6d} "
                     f"{sum(r['seconds'].values()) / 60:6.1f}  " + ("passed" if r["passed"] else "FAILED: " + ", ".join(k for k, v in r["checks"].items() if not v)))
    return "\n".join([head + "   (energies in kcal/mol)"] + [row(r) for r in results])


def main(argv=None):
    p = argparse.ArgumentParser(prog="rxnpath", description=__doc__); s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("models", help="list models")
    a = s.add_parser("run", help="search one reaction with one or more models"); a.add_argument("toml"); a.add_argument("--model", nargs="+", required=True)
    a.add_argument("--out", default="runs"); a.add_argument("--device", default="auto"); a.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    a = s.add_parser("table", help="summarise finished searches"); a.add_argument("folder", nargs="?", default="runs")
    a = s.add_parser("orca-write", help="write ORCA inputs at the model's own quantum method"); a.add_argument("run", nargs="+"); a.add_argument("--cores", type=int, default=1)
    a = s.add_parser("orca-check", help="compare with finished ORCA calculations"); a.add_argument("run", nargs="+")
    a = p.parse_args(argv)
    if a.cmd == "models":
        for n, m in MODELS.items():
            print(f"{n:18s} --extra {m.family:5s} {m.licence:15s} {m.reference}")
    elif a.cmd == "run":
        extra = {k: json.loads(v) for k, v in (x.split("=", 1) for x in a.set)}
        if len(a.model) == 1:
            return 0 if run(a.toml, a.model[0], a.out, a.device, extra)["passed"] else 1
        # one process per model: frees memory in between, and one failure does not stop the rest
        base = [sys.executable, "-m", "rxnpath.cli", "run", a.toml, "--out", a.out, "--device", a.device] + (["--set", *a.set] if a.set else [])
        return max(subprocess.run(base + ["--model", m]).returncode for m in a.model)
    elif a.cmd == "table":
        print(table([json.loads(f.read_text()) for f in sorted(Path(a.folder).rglob("result.json"))]))
    else:
        from . import orca
        for d in a.run:
            if a.cmd == "orca-write":
                orca.write_inputs(d, cores=a.cores)
            else:
                print(d, json.dumps(orca.compare(d), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
