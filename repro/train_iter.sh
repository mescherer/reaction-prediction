#!/bin/zsh
# Fresh training of the two-model committee for one AL iteration (Kuryla 2025, Sec. III.B.1), with the
# flags in the authors' scripts/train.py. Deviations: --device=cpu; energy/forces keys = names in their xyz files.
# usage: train_iter.sh ITER   (seeds = ITER*2+1, ITER*2+2 as in scripts/train.py)
set -e; I=$1; R=${0:A:h}/..; A=$R/external/organic_neb_mace/03_ethyl_cl_f_al; O=$R/runs/iter$I; mkdir -p $O; cd $O
E0s="{1: -13.600517822134075, 6: -1027.5647719688623, 8: -2039.1187770138454, 9: -2711.1240910830328, 17: -12510.40325874303}"
for s in 1 2; do
  [[ -f MACE_${s}_swa.model ]] && continue
  OMP_NUM_THREADS=${T:-4} $R/repro/.venv/bin/mace_run_train --name=MACE_$s --train_file=$A/iter$I/train.xyz --valid_file=$A/valid.xyz --test_file=$A/test.xyz \
    --model=MACE --loss=weighted --E0s="$E0s" --hidden_irreps='128x0e + 128x1o' --batch_size=5 --swa --ema --max_num_epochs=400 --start_swa=200 \
    --ema_decay=0.99 --amsgrad --restart_latest --device=cpu --save_cpu --seed=$((I*2+s)) --forces_key=mp2_forces --energy_key=mp2_energy \
    --default_dtype=float64 > stdout_$s.log 2>&1 &
done; wait; ls -l $O/*_swa.model
