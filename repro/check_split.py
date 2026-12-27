"""Split integrity by parent reaction, and barrier RMSE for a given model (known geometries, MP2 units eV)."""
import sys, numpy as np, torch, warnings; warnings.filterwarnings("ignore")
from ase.io import read
D = "../data/rattled-0.02/"
S = {k: [a for a in read(D + k + ".xyz", ":") if len(a) > 1] for k in ("train", "valid", "test")}
print("info keys:", list(S["test"][0].info), "| arrays:", list(S["test"][0].arrays))
trip = {}
for k, v in S.items():
    n = len(v) // 3; r, ts, p = v[:n], v[n:2*n], v[2*n:]          # order written by make_sets.py: R, TS, P
    ok = all(list(a.numbers) == list(b.numbers) == list(c.numbers) for a, b, c in zip(r, ts, p))
    trip[k] = (r, ts, p); print(k, len(v), "reactions", n, "R/TS/P species match:", ok)
np.random.seed(123); idx = np.arange(1778)                        # author split procedure
tr = np.random.choice(idx, 1422, replace=False); idx = np.setdiff1d(idx, tr)
va = np.random.choice(idx, 178, replace=False); idx = np.setdiff1d(idx, va); te = np.random.choice(idx, 178, replace=False)
print("index overlap:", len(set(tr) & set(va)), len(set(tr) & set(te)), len(set(va) & set(te)))
def fp(a):                                                        # invariant geometry fingerprint of the TS
    d = a.get_all_distances(); i = np.triu_indices(len(a), 1); return a.get_chemical_formula(), np.sort(d[i])
F = {k: [fp(a) for a in trip[k][1]] for k in trip}
for x, y, tol in (("train", "test", .1), ("valid", "test", .001), ("train", "valid", .1), ("test", "test", .001)):
    near = sum(any(f == g and (x != y or i != j) and np.sqrt(np.mean((u - w) ** 2)) < tol for i, (f, u) in enumerate(F[x])) for j, (g, w) in enumerate(F[y]))
    print(f"TS in {y} with a same-formula {x} TS within {tol} A distance-RMSD: {near}")
if len(sys.argv) > 1:
    from mace.calculators import MACECalculator
    c = MACECalculator(model_paths=sys.argv[1], device="cpu", default_dtype="float64")
    def E(l):
        o = []
        for a in l: a = a.copy(); a.calc = c; o.append(a.get_potential_energy())
        return np.array(o)
    r, ts, p = trip["test"]; ref = lambda l: np.array([a.info["mp2_energy"] for a in l])
    er, et, ep = map(E, (r, ts, p)); R, T, P = map(ref, (r, ts, p)); rm = lambda x: 1000 * np.sqrt(np.mean(x ** 2))
    print(f"MP2 fwd barrier range {(T-R).min():.2f}..{(T-R).max():.2f} eV, rev {(T-P).min():.2f}..{(T-P).max():.2f}")
    print(f"barrier RMSE fwd {rm(et-er-T+R):.1f} meV, rev {rm(et-ep-T+P):.1f}, both {rm(np.r_[et-er-T+R, et-ep-T+P]):.1f}; MAE fwd {1000*np.abs(et-er-T+R).mean():.1f}; energy RMSE R {rm(er-R):.1f} TS {rm(et-T):.1f} P {rm(ep-P):.1f}")
    np.savez(sys.argv[2], er=er, et=et, ep=ep, R=R, T=T, P=P)
