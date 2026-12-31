#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

# Configurable paths and runtime settings (override via environment variables)
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU="${GPU:-0}"
ROOT_PATH="${ROOT_PATH:-./dataset/ETT-small/}"
DATA_PATH="${DATA_PATH:-ETTm1.csv}"
DIFFUSION_CONFIG="${DIFFUSION_CONFIG:-./model/configs/toy_8gauss.yml}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-./checkpoints/}"
PRETRAIN_DIR="${PRETRAIN_DIR:-./pretrain_checkpoints/}"

SEQ_LEN="${SEQ_LEN:-96}"
LABEL_LEN="${LABEL_LEN:-48}"
PRED_LEN="${PRED_LEN:-192}"
SEED="${SEED:-2021}"
TIMESTEPS="${TIMESTEPS:-100}"
DPM_STEPS="${DPM_STEPS:-20}"
BATCH_SIZE="${BATCH_SIZE:-128}"
TEST_BATCH_SIZE="${TEST_BATCH_SIZE:-32}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-100}"

if [[ ! -f "${ROOT_PATH%/}/${DATA_PATH}" ]]; then
  echo "ERROR: ETTm1 CSV not found at: ${ROOT_PATH%/}/${DATA_PATH}" >&2
  echo "Place ETTm1.csv under ./dataset/ETT-small/ or override ROOT_PATH and DATA_PATH." >&2
  exit 1
fi

mkdir -p "$CHECKPOINTS_DIR" "$PRETRAIN_DIR" "./test_results"

echo "=== Running DBD-MFC on ETTm1 (S=${SEQ_LEN}, H=${PRED_LEN}, branch_mode=dual) ==="

"$PYTHON_BIN" -u runner.py \
  --is_training \
  --diffusion_config_dir "$DIFFUSION_CONFIG" \
  --from_scrach \
  --checkpoints "$CHECKPOINTS_DIR" \
  --pretrain_checkpoints "$PRETRAIN_DIR" \
  --seed "$SEED" \
  --root_path "$ROOT_PATH" \
  --data_path "$DATA_PATH" \
  --model_id "ETTm1_${SEQ_LEN}_${PRED_LEN}" \
  --model point \
  --data ETTm1 \
  --data_name ETTm1 \
  --features M \
  --seq_len "$SEQ_LEN" \
  --label_len "$LABEL_LEN" \
  --pred_len "$PRED_LEN" \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --e_layers_c 2 \
  --n_heads_c 8 \
  --d_model_c 512 \
  --d_ff 512 \
  --dropout 0.4 \
  --fc_dropout 0.4 \
  --head_dropout 0 \
  --depth 1 \
  --d_model_d 128 \
  --num_workers 4 \
  --itr 1 \
  --train_epochs "$TRAIN_EPOCHS" \
  --patience 7 \
  --timesteps "$TIMESTEPS" \
  --batch_size "$BATCH_SIZE" \
  --test_batch_size "$TEST_BATCH_SIZE" \
  --des "Exp_dual" \
  --lradj type1 \
  --denoise_model PatchDN \
  --kernel_size 15 \
  --fourier_factor 1.0 \
  --point 1 \
  --wFFN 0 \
  --num_codebook 1 \
  --codebook_size 256 \
  --type_sampler DPM_solver \
  --DPMsolver_step "$DPM_STEPS" \
  --gpu "$GPU" \
  --parameterization x_start \
  --bias \
  --dynamic_patch 1 \
  --target_patch_num 6 \
  --multi_scale_patch 0 \
  --branch_mode dual