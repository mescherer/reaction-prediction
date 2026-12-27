"""A made-up potential with a known answer: atom 1 (H) moves between two fixed wells. Barrier 0.5 eV at the middle."""
import numpy as np
from ase.calculators.calculator import Calculator, all_changes
class DoubleWell(Calculator):
    implemented_properties = ["energy", "forces"]
    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        a, h, b = self.atoms.positions; k, L, V = 30.0, 3.0, 0.5
        f = np.zeros((3, 3)); e = 0.0
        w = b - a; D = np.linalg.norm(w); u = w / D; e += k * (D - L) ** 2; g = 2 * k * (D - L) * u; f[2] -= g; f[0] += g
        r = h - (a + b) / 2; s = r @ u; perp = r - s * u; w0 = 0.5
        e += V * ((s / w0) ** 2 - 1) ** 2 + k * perp @ perp
        dS = 4 * V * ((s / w0) ** 2 - 1) * s / w0 ** 2 * u + 2 * k * perp       # dE/dr at fixed u
        dU = (4 * V * ((s / w0) ** 2 - 1) * s / w0 ** 2 * r - 2 * k * s * perp)  # dE/du at fixed r
        dU = (dU - (dU @ u) * u) / D
        f[1] -= dS; f[0] += dS / 2 + dU; f[2] += dS / 2 - dU
        self.results = {"energy": e, "forces": f}
def make(charge, multiplicity, device): return DoubleWell()
