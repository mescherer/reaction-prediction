# Which quantum method should be the judge?

An AI agent ran these on a laptop with [PySCF](https://pyscf.org/). Barriers in kcal/mol, at the structures found by OrbMol v2:

| Method | HCN → HNC | F⁻ + CH₃CH₂Cl | CH₃ + CH₄ | Mean error |
|---|---|---|---|---|
| Coupled cluster (reference) | 47.3 | 6.4 | 18.3 | |
| MP2/6-311G(d) | 55.1 | 5.5 | 22.2 | 4.2 |
| ωB97M-V/def2-TZVPD (the models' training method) | 44.5 | 5.8 | 17.4 | 1.4 |

![Error against coupled cluster](fig_mp2.png)

- MP2 is fine for the SN2 reaction but poor for the hydrogen shift and the radical.
- ωB97M-V is too low for all three. The models are mostly too high against ωB97M-V, so the two errors partly cancel.
- Reference: CCSD(T)/aug-cc-pVDZ plus an MP2 correction to the complete-basis limit (aug-cc-pVTZ and aug-cc-pVQZ), frozen core, density fitting. Expect an uncertainty of roughly 0.5 kcal/mol. Three reactions are too few to rank methods in general.
- MP2 here has no RI approximation. It matches our ORCA RI-MP2 energies on 21 structures to within 0.5 meV after a constant shift.

## Forces of our retrained models against MP2

![Forces](fig_forces.png)

Along the path the forces agree closely (slope error 0.05 eV/Å, peak slope 3.7). The error is mostly sideways to the path, and largest at the barrier: MP2 still pulls F and Cl inwards at our transition state, so it is slightly too loose.

## Run it

```sh
uv sync
uv run python mp2.py check          # then: hcn, sn2_f_etcl, ch3_ch4
uv run python cc.py hcn             # then: sn2_f_etcl, ch3_ch4 (1 to 3 minutes each)
uv run python compare.py
uv run python forces.py
```
