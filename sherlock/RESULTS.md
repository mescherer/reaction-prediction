# MP2 checks on Sherlock, 2026-12-26
ORCA 5.0.3, authors' settings. Job 57188602: 53 single points, 8 at a time on single cores, 2 min 39 s, 79% CPU efficiency (0.35 core-hours allocated). Reproduce: make_paths.py, mp2-paths/job.sh, check_paths.py, check_top_forces.py, export_and_plot.py.

- Stored MP2 energies reproduced: largest difference 0.015 meV over the authors' MACE path (20) and MP2 path (11). Barriers 0.2653 and 0.2724 eV as in their files. The paper's 0.262 eV for the MP2 path is not what their file gives; cause still unknown.
- Our path (paper protocol): model barrier 0.2749, MP2 on the same structures 0.2773 eV. Largest energy error 14.9 meV, RMSE 6.9 meV. Reaction energy -1.7088 vs -1.7099 eV.
- Top of our strict path: model 0.2703, MP2 at the same structure 0.2838 eV (13.5 meV higher). The close match between 0.2703 and the MP2 saddle (0.2724) is therefore partly error cancellation.
- The models' transition state is slightly too loose: C-F 2.111 / C-Cl 2.175 A, against 2.068 / 2.121 A at the top of the MP2 path. MP2 leaves a force of 0.38 eV/A there (0.30 for the authors' models at their climbing top), mostly on F and Cl. Only 4 training structures lie within 0.25 A of this region.
