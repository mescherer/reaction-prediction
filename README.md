Disclaimer: The code, figures, and quantum calculations in this project were all written and submitted by Claude Code. At the moment, the majority of the writing in the READMEs is all AI slop as well. This project is meant to be an investigation into the current capabilities of MLIPs for reaction prediction. So far, I have only played around with calculating single step transition states. As the project advances, I will work to clean up the slop on these pages. Please bear with me :)

# Reaction prediction with machine-learned potentials

Can a machine-learned model of atomic energies and forces predict how a reaction happens, and how much of its training can we generate ourselves? This is an open, in-progress project.

**So far:** we retrained the models from one experiment in [Kuryla et al., *J. Chem. Phys.* **162**, 114122 (2025)](https://doi.org/10.1063/5.0235715) from scratch, and checked them with new quantum-chemistry (MP2) calculations. The reaction is an SN2: F⁻ + CH₃CH₂Cl → CH₃CH₂F + Cl⁻.

![Our models against MP2](output/figures/fig8_mp2_check.png)

**[Watch three reactions in 3D](https://mescherer.github.io/reaction-prediction/)** in your browser: an SN2 reaction, a radical hydrogen transfer, and HCN to HNC.

## Results

| Barrier | eV |
|---|---|
| Paper, model / MP2 (text) | 0.261 / 0.262 |
| Authors' MP2 path file (our rerun gives the same) | 0.272 |
| Authors' models, our path search | 0.274 |
| **Our models, same search** | **0.275** |
| **MP2 on our path** | **0.277** |

- The retrained models match the authors' to about 1 meV, and stay within 15 meV of MP2 along our path.
- They place the transition state slightly wrong: bonds about 0.05 Å too long, and 14 meV too low in energy at that structure.
- We don't know why the paper's text says 0.262 eV when its MP2 file gives 0.272 eV.
- Not tested: the active-learning loop that built the training set. We trained one pair of models, on the authors' finished set.

Full write-up with all figures: [output/report.md](output/report.md)

## What's here

| Folder | Contents |
|---|---|
| `repro/` | Training, path search, evaluation and figures |
| `sherlock/` | MP2 inputs, Slurm jobs and checks (ORCA 5.0.3) |
| `pathsearch/` | [Reusable path search](pathsearch/README.md) that works with any of 12 published models |
| `output/` | Report, figures, and `our_path_mp2.xyz`: our path with model and MP2 energies and forces |

## Reproduce

Needs [uv](https://docs.astral.sh/uv/) and zsh. Training took about an hour on an Apple M2 CPU.

```sh
git clone https://github.com/water-ice-group/organic_neb_mace external/organic_neb_mace
git -C external/organic_neb_mace checkout 4cb980a
(cd repro && uv sync)
PY=repro/.venv/bin/python; A=external/organic_neb_mace/03_ethyl_cl_f_al/iter9
mkdir -p runs/authors-check runs/logs

zsh repro/train_iter.sh 9                          # train two models
$PY repro/run_neb.py runs/iter9 runs/iter9/neb.xyz   # find the path
$PY repro/run_neb.py $A runs/authors-check/neb.xyz   # same search, authors' models
$PY repro/eval_path.py runs/iter9/MACE_*_swa.model   # errors against MP2
$PY repro/tight_test.py > runs/logs/tight_test.log
$PY repro/compare.py && $PY repro/figures.py
```

For the MP2 checks, run `sherlock/make_paths.py`, submit `sherlock/mp2-paths/job.sh` from its folder on a Slurm cluster with ORCA, copy `results.tar.gz` back, then run `check_paths.py` and `export_and_plot.py`. `repro/check_split.py` covers the paper's larger 1,778-reaction set and needs those files in `data/`.

## Credit

The method, training data and path-search code are by Kuryla, Csányi, van Duin and Michaelides. Their repository has no licence, so its code, data and models are not copied here; the steps above download them. The two end structures in `our_path_mp2.xyz` come from their inputs. Please cite their paper. The models use [MACE](https://github.com/ACEsuit/mace).

## License

[MIT](LICENSE) for the code and text in this repository. It does not cover the authors' code, data or models.

Most of the code and text here was written by AI agents (Claude, with checks by Codex), directed by the repository owner.
