#!/bin/bash
# One tuning rollout on the TRAIN year 2019 (the last training year); 2022 is never used to set constants.
# usage: scripts/tune2019_job.sh <gpu> <tag> <ic_idx> <mid_damp> <t2m_scale> <mslp_scale> [year=2019] [split=train]
# Output: $RESCENE_RESULTS_DIR/rescene_longterm/tune2019/<tag>_ic<idx>.npz (+ .log)
# Environment: RESCENE_ROOT, RESCENE_RESULTS_DIR, RESCENE_RUN_DIR, RESCENE_GEN_CKPT (see scripts/paths.py);
#              CLEAN_CLIM_FILE (output of scripts/build_clean_clim.py); CLIM_PICK (default 4, ignored with CLEAN_CLIM_FILE)
set -e
GPU=$1; TAG=$2; IC=$3; MID=$4; T2M=$5; MSLP=$6; YEAR=${7:-2019}; SPLIT=${8:-train}
R=${RESCENE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$R"
read -r RUN_DIR GEN_CKPT OUT < <(python3 -c "
import sys; sys.path.insert(0, 'scripts')
from paths import RUN_DIR, GEN_CKPT, RESULTS_DIR
print(RUN_DIR, GEN_CKPT, RESULTS_DIR / 'rescene_longterm' / 'tune2019')")
mkdir -p "$OUT"
ICF=$(printf "%s_%04d.h5" "$YEAR" "$IC")
CUDA_VISIBLE_DEVICES=$GPU python3 -B scripts/tune2019_run.py \
  --slow_ckpt "$RUN_DIR/best.pt" \
  --gen_ckpt  "$GEN_CKPT" \
  --split "$SPLIT" --year "$YEAR" --ic "$ICF" --n_members 16 --n_steps 360 \
  --pert_rho 0.9 --pert_kcut 20 --pert_scale 1.0 --mid_damp "$MID" --clim_pick "${CLIM_PICK:-4}" \
  --var_scale "2m_temperature=$T2M,mean_sea_level_pressure=$MSLP" \
  --out "$OUT/${TAG}_ic${IC}.npz" > "$OUT/${TAG}_ic${IC}.log" 2>&1
echo "done $TAG $IC" >> "$OUT/done.txt"
