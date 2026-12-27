# Reproducing an SN2 result from Kuryla et al. 2025

## Status

**Done (2026-12-23), reorganized 2026-12-24.** Our freshly trained models reproduce the paper's reaction barrier for fluoride + ethyl chloride to within 20 meV, the accuracy the paper claims (Section III.B.1). Their largest error along the reaction path is slightly bigger than the paper's (13 vs 11 meV).

**New MP2 check (2026-12-26).** We ran 54 MP2 calculations on Sherlock. They reproduce the authors' stored energies, and they show our models stay within 15 meV of MP2 on our own path. They also show that the models place the transition state slightly wrong.

## Methods

**Reaction.** Fluoride attacks ethyl chloride and chloride leaves (Fig. 1). All barriers are measured from fluoride + ethyl chloride.

![Fig. 1](figures/fig1_reaction.png)

**Fig. 1. The reaction, from our strict path search.** (A) Reactants. (B) Transition state. (C) Products. Dashed lines are bonds forming or breaking.

**Reference energies (MP2).** MP2 is second-order Møller–Plesset perturbation theory, a quantum chemistry method. It starts from a Hartree–Fock calculation and adds a correction for how electrons avoid each other. Here it is the "right answer" that the models are trained to copy and are judged against. It is an approximation, not an experiment. The authors ran it in ORCA 5.0.3 with the 6-311G(d) basis set. We used their stored values for the first comparison, then ran our own with the same program version and settings (next paragraph).

**Our MP2 calculations.** We ran 54 single-structure calculations on Sherlock, Stanford's computing cluster: one test, then 53 in a batch that took 2 min 39 s. They cover our 20 path structures, the top of our strict search, and the authors' two stored paths as a check.

**Training.** We trained two MACE models from random starting weights for 400 epochs, with the authors' settings, on their 69 labelled structures plus 5 single atoms (Fig. 2). Two models are needed because their disagreement is used as an uncertainty estimate.

**Why the settings change at epoch 200.** Training runs in two stages, a standard MACE option that the authors turned on. The loss is a weighted sum of energy errors and force errors.

- **Epochs 0 to 199, mostly forces:** forces count 100 and energies count 1. Each structure has only one energy but 27 force values (three for each of its nine atoms), so forces teach the model much more about the shape of the energy surface.
- **From epoch 200, mostly energies:** the energy weight rises from 1 to 1,000, forces stay at 100, and the learning rate drops from 0.01 to 0.001. The final model is taken from this stage (epoch 396 for model 1). The aim is to fine-tune the energies, because a barrier is a difference between two energies.

It worked as intended here: between epochs 198 and 398 the validation energy error fell from 28 to 0.9 meV for model 1 and from 75 to 1.7 meV for model 2, while the force errors also improved slightly. The [MACE documentation](https://mace-docs.readthedocs.io/en/latest/guide/training.html) says this setting usually lowers energy errors. The paper doesn't explain the authors' choice, so the reasoning about forces first is our reading. They switch halfway through; the MACE default is the last quarter.

![Fig. 2](figures/fig2_training.png)

**Fig. 2. Training curves for our two models.** (A) Training loss. (B) Energy error and (C) force error on the validation structures. The dotted line marks epoch 200, where the weights change. The loss is calculated differently on each side of it, so the sudden drop in (A) is not all real improvement.

**Path search.** We used the authors' nudged elastic band (NEB) code: 20 structures between reactants and products, starting from a straight line between them.

**Stopping rule.** The search moves the structures until the largest NEB force on any atom, in any structure along the path, is below 0.05 eV/Å, or until 250 steps have passed. The NEB force combines the real force sideways to the path with a spring force that keeps the structures spaced out. Ours stopped after 67 steps, at 0.043 eV/Å. We then ran a separate, stricter search: the top structure was pushed up to the peak (a "climbing image") and the limit was lowered to 0.01 eV/Å.

**Differences from the paper**

- CPU instead of GPU, a newer ASE version, and data field names set to match their files.
- The paper gives a spring constant of 0.2 eV/Å² for 20 structures, but the authors' script uses 0.02. We followed the script.

## Results and discussion

### The barrier is reproduced

| Barrier | eV |
|---|---|
| Paper text, MACE | 0.261 |
| Paper text, MP2 | 0.262 |
| Authors' MP2 path file | 0.2724 |
| Authors' models, our path search | 0.2739 |
| **Our models, same path search** | **0.2749** |
| Authors' models, strict search | 0.2703 and 0.2705 (two starting paths) |
| **Our models, strict search** | **0.2703** |

- With the same search, our models and theirs differ by about 1 meV (Fig. 3).
- Our barrier is 14 meV above the authors' stored path (0.2605 eV). Most of that gap (13 meV) also appears when their own models go through our search, so it comes from the search and not from our training.
- The reaction energy is -1.709 eV, against -1.710 eV from MP2.

![Fig. 3](figures/fig3_energy_profile.png)

**Fig. 3. Energy profile and barriers.** (A) Full reaction path. (B) Close-up of the barrier. Each marker is one structure; lines only connect them. (C) Barriers from the paper, the authors' models and our models.

### The error along the path is slightly larger

On the authors' 20 path structures, which were not in the training set, our largest error is 13.1 meV and theirs is 11.1 meV (Fig. 4). On the separate MP2 path (11 structures) it is 16.2 meV for ours and 12.7 meV for theirs. We trained only one pair of models, so this gap could be ordinary variation between training runs.

![Fig. 4](figures/fig4_error.png)

**Fig. 4. Model error on the authors' 20 path structures.** The grey band is the paper's largest error, 11 meV.

### Did the authors miss the transition state?

No, but their reported barrier is read slightly below the top. They found the right transition state region. Their path has 20 separate points, and the highest one sits about 0.04 Å to one side of the peak. That point gives 0.261 eV, while the top of the same path, with the same models, is 0.271 eV (Fig. 5). The C–F distance is 2.06 Å at their highest point and 2.10 Å at the peak.

![Fig. 5](figures/fig5_path_top.png)

**Fig. 5. The top of the authors' stored path.** The line shows extra points computed along the same path with the authors' models.

The paper says it used no climbing image for these model paths unless stated otherwise, and relied on adding more points if a better estimate was needed. Their files also include a climbing-image path for this reaction, which gives 0.270 eV. The 10 meV shift is within their claimed 20 meV accuracy, so it doesn't change their conclusion.

### The stopping rule also matters

At 0.05 eV/Å the search can stop before the methyl group has finished rotating, because that rotation involves only very small forces. In our climbing-image test with the authors' models, tightening the limit to 0.01 eV/Å turned the methyl group by about 10 degrees and lowered the barrier from 0.278 to 0.271 eV (Fig. 6).

![Fig. 6](figures/fig6_stopping_rule.png)

**Fig. 6. Effect of a stricter stopping rule.** Climbing-image search with the authors' models.

These two effects push in opposite directions: too few points lowers the barrier, and stopping early raises it. For new reactions we should use a climbing image and a stricter limit.

### What active learning did, and what we skipped

The authors did not choose their 69 structures by hand. They built the set in a loop:

1. Start with 60 slightly distorted copies of the reactants and products, labelled with MP2.
2. Train two models and run a path search with them.
3. Find the path structure where the two models disagree most, label it with MP2, and add it to the training set.
4. Repeat until the search converges and the models agree everywhere on the path.

After nine rounds this had added nine structures. We started from that finished set, so we tested the training and the path search, but not whether the loop would find equally useful structures again. Repeating it needs a new MP2 calculation in every round.

- **How much the barrier moves between rounds:** the authors' files contain 18 rounds. From round 9 on, the barrier still ranges from 0.238 to 0.270 eV (Fig. 7). A single round's barrier is therefore uncertain by roughly 10 meV or more.
- **A mismatch to know about:** the paper says the loop stops when the models disagree by less than 1.0 meV per atom (9 meV in total), but the released code uses 0.5 meV per atom (4.5 meV in total). Our models' largest disagreement was 4.3 meV, which passes both.

![Fig. 7](figures/fig7_rounds.png)

**Fig. 7. Barrier after each active-learning round, from the authors' files.**

### Checking our own path with MP2

**The setup is right.** On the authors' 31 stored structures, our MP2 energies match theirs to within 0.015 meV.

**On our own path, the models hold up.** At the same 20 structures, the barrier is 0.275 eV from our models and 0.277 eV from MP2 (Fig. 8A). The largest error anywhere on the path is 14.9 meV, and the typical (root-mean-square) error is 6.9 meV (Fig. 8B).

**At the exact top, they are less accurate.** At the top structure from our strict search, our models give 0.270 eV but MP2 gives 0.284 eV, 14 meV higher (stars in Fig. 8).

- **The structure is slightly off.** At a true transition state the forces are zero. MP2 still finds a force of 0.38 eV/Å there, mostly on fluorine and chlorine. The authors' models have the same problem (0.30 eV/Å).
- **The bonds are too long.** C–F and C–Cl are 2.11 and 2.18 Å in our transition state, and 2.07 and 2.12 Å at the top of the authors' MP2 path.
- **So part of the barrier agreement is luck.** Our strict barrier (0.270 eV) is close to the authors' MP2 barrier (0.272 eV) partly because an error in the structure and an error in the energy cancel.

A likely cause is that only 4 of the 69 training structures are near the transition state. We haven't tested this. For every new reaction, we should recalculate the top structure with the reference method and check the leftover force.

![Fig. 8](figures/fig8_mp2_check.png)

**Fig. 8. Our models against new MP2 calculations.** (A) The barrier region of our path. (B) Error at each structure on the full path. Squares are the 20 path structures and stars are the top of the strict search.

### Criteria set before the results

| Criterion | Result | Met? |
|---|---|---|
| Full training at the authors' settings | 2 models, 400 epochs, random starting weights | Yes |
| Path search converges; models disagree by less than 9 meV | Converged in 67 steps; 4.3 meV | Yes |
| Barrier within 20 meV of MP2 | 13 meV from the paper's text, 2.5 meV from the MP2 file | Yes |
| Largest path error close to the paper's 11 meV | 13.1 meV (authors' models: 11.1) | Slightly worse |

### Limits and open questions

- We haven't searched for the exact MP2 transition state, so we don't know the true size of the structure error.
- The authors' MP2 path file gives 0.272 eV, and our recalculation confirms it, but the paper's text says 0.262 eV. We don't know why.

### Also checked: the larger 1,778-reaction experiment

- The authors' supplied model gives a barrier error of 16.0 meV on the 178 test reactions, matching the paper. This is their model, not our training.
- No reaction appears in more than one of the training, validation and test sets.
- Retraining it fully would take about 11 to 13 days on this Mac at the paper's precision, so a GPU is the practical choice.

## Conclusion

The paper's training recipe and path search work as described: models we trained from scratch give the same barrier as the authors' models to about 1 meV, and agree with MP2 within the claimed 20 meV. New MP2 calculations confirm this on our own path, but show that the models' transition state has bonds about 0.05 Å too long. The active-learning loop itself is still untested here, and barrier differences of about 10 meV should not be over-interpreted at the paper's search settings.

## Next steps

1. Choose the first new reactions.
2. Run an existing trained model on them, and recalculate each top structure with the model's own reference method.
3. Where the model fails, add those structures to its training and repeat.
