# rxnpath: one path search, any model

Give it a reactant and a product. It finds the path between them, refines the transition state, and checks the result. The model is a name on the command line, so the same method runs with every model.

```sh
uv sync --extra mace --extra orb          # MACE and OrbMol
uv run --no-sync rxnpath models           # list the 12 built-in models
uv run --no-sync rxnpath run reactions/sn2_f_etcl.toml --model mace-polar-m orbmol-v2
uv run --no-sync rxnpath table runs
```

Weights download on first use and are checked against a stored fingerprint (SHA-256). Set `RXNPATH_MODELS` to choose the folder. The DPA4 models need libraries that clash with the others, so give them their own environment: `UV_PROJECT_ENVIRONMENT=.venv-dpa uv sync --extra dpa`, then run `.venv-dpa/bin/rxnpath`.

## A reaction

```toml
name = "sn2_f_etcl"
charge = -1
multiplicity = 1            # 1 = all electrons paired, 2 = radical
reactant = "sn2_f_etcl_r.xyz"
product = "sn2_f_etcl_p.xyz"  # same atoms, in the same order
```

## What it does

1. Relaxes both ends and checks them (see below).
2. Finds a rough path (climbing-image nudged elastic band).
3. Refines its highest point to a transition state ([Sella](https://github.com/zadorlab/sella)).
4. Checks four things: the forces are near zero, there is exactly one imaginary vibration, sliding downhill both ways reaches the reactant and the product, and both ends are true minima. A search passes only if all four hold. (The results below were made with the first three; the fourth was added later.)

**Checking your starting structures.** A wrong guess for an end can relax to zero force and still be wrong, and every model will then agree on the wrong answer. So each end is tested in three ways:

- **Is it balanced on a barrier?** Its vibrations are calculated. If one is unstable, the structure is pushed off, relaxed again, and you are told.
- **Is there a lower conformer?** Each single bond is turned in 60° steps. If a structure more than 0.5 kcal/mol lower turns up, it is saved as `reactant_lower.xyz` or `product_lower.xyz` with a warning. It is not swapped in, because you may have chosen the higher one on purpose. Bonds are turned one at a time and rings are skipped, so this is not a full conformer search. Turn it off with `--set check_conformers=false`.
- **Is it still the same molecule?** You are warned if a bond changed or the molecules drifted apart.

Each search saves its structures and a `result.json` with every setting, package version and the model's fingerprint. Barriers are electronic energies measured from the relaxed reactant structure, without temperature or solvent effects.

## Results so far

Three small tests: one neutral reaction, one ion, one radical. Barriers in kcal/mol:

| Model | HCN → HNC | F⁻ + CH₃CH₂Cl → CH₃CH₂F + Cl⁻ | CH₃ + CH₄ → CH₄ + CH₃ |
|---|---|---|---|
| MACE-OMOL-0 | 46.9 | 6.1 | 17.1 |
| MACE-POLAR-1-M | 46.1 | 6.2 | 17.9 |
| MACE-POLAR-1-S | 50.0 | 6.4 | 19.3 |
| OrbMol v2 | 45.4 | 6.3 | 18.0 |
| OrbMol v1 | 47.8 | 6.6 | 17.8 |
| DPA4 Plus | 46.3 | 6.1 | 17.3 |
| DPA4 Air | 45.0 | 6.8 | 18.0 |

All 21 searches passed the three checks, in 0.4 to 1.6 minutes each on an Apple M2 CPU. For the SN2 reaction, our separate MP2 result is 6.3 kcal/mol (0.272 eV).

### Checked against the quantum method they learned from

An AI agent ran 63 ORCA 6.0.0 calculations (ωB97M-V/def2-TZVPD) on the structures each model found. Barrier error in kcal/mol (model minus ORCA, same structures):

| Model | HCN → HNC | F⁻ + CH₃CH₂Cl | CH₃ + CH₄ | Mean size |
|---|---|---|---|---|
| OrbMol v2 | +0.9 | +0.5 | +0.7 | 0.7 |
| DPA4 Plus | +1.8 | +0.3 | −0.1 | 0.7 |
| DPA4 Air | +0.6 | +0.9 | +0.9 (see below) | 0.8 |
| MACE-POLAR-1-M | +1.7 | +0.2 | +0.6 | 0.8 |
| MACE-OMOL-0 | +2.4 | +0.4 | −0.2 | 1.0 |
| OrbMol v1 | +3.3 | +0.7 | +0.4 | 1.5 |
| MACE-POLAR-1-S | +5.6 | +0.6 | +1.4 | 2.5 |
| *ORCA barrier* | *44.4–44.5* | *5.8–5.9* | *17.1–17.9* | |

![Barrier error of seven models against ORCA for three reactions](results/figures/fig1_model_error.png)

- **Shared error is real.** 19 of 21 barriers are too high, and all seven for HCN. Agreement between models did not reveal this. But ORCA's DFT method is itself too low for all three reactions when judged by coupled cluster, so the models land closer to that than this table suggests ([benchmark](../benchmark/README.md)).
- **The structures are better than the energies.** ORCA gives nearly the same barrier whichever model found the structures, so one ORCA calculation per structure repairs most of the error.
- **DPA4 jumps when molecules separate.** For CH₃ + CH₄ the energy drops suddenly once the two molecules leave each other's range (about 6 Å apart, carbon to carbon): by 4.3 kcal/mol for Air and 1.2 for Plus. It should stay flat. The Air search ended with its product past that point, so its reaction energy came out as −4.3 instead of 0, although it passed all three checks. Searches now warn when molecules drift more than 4 Å apart.
- **Corrected 2026-12-28: the SN2 product.** Our first input had its methyl group eclipsed with the C–F bond, the top of a rotation barrier, and relaxing cannot leave a perfectly balanced point. The staggered product is 3 to 4 kcal/mol lower, so the reaction energy is about −27 kcal/mol, not −24. Barriers did not change. Searches now check both ends (see above). The ORCA check covers the barrier only; the new product has not been run with ORCA.
- **One path did not settle.** In the DPA4 Air search for CH₃ + CH₄, the rough path still peaks at 114 kcal/mol, although the transition state refined from it (18.0) is sound and passed all three checks. Do not use that path as a picture of the motion. New searches warn about this.
- Three small reactions are too few to rank the models. ORCA's own transition states were not searched for.

**Turning the molecule should not change its energy.** For some models it does slightly, which limits how precise their barriers can be (`tests/check_symmetry.py`, three molecules, 12 orientations):

| Model | Largest energy change (meV) |
|---|---|
| MACE-OMOL-0, MACE-POLAR-1-S, DPA4 Air and Plus | 0.001 or less |
| MACE-POLAR-1-L | 4 |
| MACE-POLAR-1-M | 6 |
| OrbMol v2 | 8 |
| OrbMol v1 | 9 |

## Add a model

- **Quick:** write a function that takes `(charge, multiplicity, device)` and returns an [ASE](https://ase-lib.org/) calculator, then use `--model my_module:my_function`.
- **Permanent:** add one line to `MODELS` in `rxnpath/models.py`.

## Check with quantum chemistry

`rxnpath orca-write RUN` writes inputs at OMol25's own level (ωB97M-V/def2-TZVPD), with forces only at the transition state, where they are used. After running them, `rxnpath orca-check RUN` reports the barrier error and the force still left at the model's transition state. Job scripts for a Slurm cluster are in `slurm/`: `orca.sh` ran all 63 in 15 minutes on 16 cores; `search.sh` (GPU) has not been run yet.

## Limits

- One step at a time. If the path has a dip, it warns that there may be an intermediate.
- One spin state per search.
- You supply both ends. It does not discover new reactions.

Tests: `uv run --no-sync pytest tests`. Model licences differ from this code's: MACE models are for academic use, DPA4 for non-commercial use, OrbMol is Apache 2.0.
