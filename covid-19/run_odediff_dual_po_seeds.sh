#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# ODE-Diff dual-PO experiment runner
# Seeds: 10, 101, 1010, 10101, 101010
# Metrics: validation/test Y0 terminal RMSE, Y1 terminal RMSE, PEHE
# ============================================================

# ---------- User-configurable settings ----------
GPU_ID="${GPU_ID:-1}"          # physical GPU id, e.g., CUDA_VISIBLE_DEVICES=1
INNER_GPU="${INNER_GPU:-0}"    # because CUDA_VISIBLE_DEVICES remaps selected GPU to cuda:0
MILESTONE="${MILESTONE:-10}"
WV="${WV:-0}"
WD="${WD:-0}"
HORIZON="${HORIZON:-30}"

SEEDS=(10 101 1010 10101 101010)

TRAIN_CONFIG="Config/our_covid_split_val_Ours.yaml"

VAL_A0_CONFIG="Config/our_covid_split_val_a0_Ours.yaml"
VAL_A1_CONFIG="Config/our_covid_split_val_a1_Ours.yaml"
TEST_A0_CONFIG="Config/our_covid_split_test_a0_Ours.yaml"
TEST_A1_CONFIG="Config/our_covid_split_test_a1_Ours.yaml"

VAL_DATA_DIR="Data/datasets/our_covid_split/val"
TEST_DATA_DIR="Data/datasets/our_covid_split/test"

RESULT_DIR="results_our_covid_dual_po"
LOG_DIR="${RESULT_DIR}/logs"
CSV_FILE="${RESULT_DIR}/dual_po_metrics_by_seed.csv"
SUMMARY_FILE="${RESULT_DIR}/dual_po_metrics_summary.csv"

mkdir -p "${RESULT_DIR}" "${LOG_DIR}"

source /home/liam/anaconda3/etc/profile.d/conda.sh
conda activate ode-diff

# ---------- Helpers ----------
latest_npy() {
  local dir="$1"
  find "$dir" -maxdepth 1 -type f -name "*.npy" -printf "%T@ %p\n" \
    | sort -nr \
    | head -n 1 \
    | cut -d' ' -f2-
}

run_train() {
  local seed="$1"
  echo "========== [seed=${seed}] Training =========="
  CUDA_VISIBLE_DEVICES="${GPU_ID}" python main.py \
    --name "our_covid_split_seed${seed}" \
    --config_file "${TRAIN_CONFIG}" \
    --gpu "${INNER_GPU}" \
    --train \
    --seed "${seed}" \
    2>&1 | tee "${LOG_DIR}/train_seed${seed}.log"
}

run_sample() {
  local seed="$1"
  local split="$2"     # val or test
  local arm="$3"       # a0 or a1
  local config="$4"
  local out_name="our_covid_split_${split}_${arm}_seed${seed}_wv${WV}_wd${WD}"

  echo "========== [seed=${seed}] Sampling ${split} ${arm} =========="
  rm -rf "OUTPUT/${out_name}"

  CUDA_VISIBLE_DEVICES="${GPU_ID}" python main.py \
    --name "${out_name}" \
    --config_file "${config}" \
    --gpu "${INNER_GPU}" \
    --sample 0 \
    --mode infill \
    --milestone "${MILESTONE}" \
    --seed "${seed}" \
    --w_v "${WV}" \
    --w_d "${WD}" \
    2>&1 | tee "${LOG_DIR}/sample_${split}_${arm}_seed${seed}.log"

  local npy
  npy="$(latest_npy "OUTPUT/${out_name}")"
  if [[ -z "${npy}" || ! -f "${npy}" ]]; then
    echo "[ERROR] Could not find generated .npy in OUTPUT/${out_name}" >&2
    exit 1
  fi

  echo "${npy}"
}

run_eval_dual() {
  local seed="$1"
  local split="$2"      # val or test
  local y0_npy="$3"
  local y1_npy="$4"
  local data_dir="$5"
  local log_file="${LOG_DIR}/eval_${split}_seed${seed}.log"

  echo "========== [seed=${seed}] Evaluating ${split} dual-PO =========="
  CUDA_VISIBLE_DEVICES="${GPU_ID}" python evaluate_our_covid.py \
    --samples_y0 "${y0_npy}" \
    --samples_y1 "${y1_npy}" \
    --data_dir "${data_dir}" \
    --horizon "${HORIZON}" \
    2>&1 | tee "${log_file}"

  echo "${log_file}"
}

extract_metrics_from_log() {
  local log_file="$1"
  python - "$log_file" <<'PY'
import re
import sys
from pathlib import Path

log_path = Path(sys.argv[1])
text = log_path.read_text()

patterns = {
    "Y0_RMSE": r"Y0 terminal RMSE\s*:\s*([-+0-9.eE]+)",
    "Y1_RMSE": r"Y1 terminal RMSE\s*:\s*([-+0-9.eE]+)",
    "PEHE": r"PEHE \(sqrt-MSE τ\)\s*:\s*([-+0-9.eE]+)",
}

vals = {}
for k, pat in patterns.items():
    m = re.search(pat, text)
    if not m:
        raise SystemExit(f"Missing metric {k} in {log_path}")
    vals[k] = float(m.group(1))

print(f"{vals['Y0_RMSE']},{vals['Y1_RMSE']},{vals['PEHE']}")
PY
}

# ---------- Initial data build/check ----------
echo "========== Building split data =========="
python build_our_covid_split.py 2>&1 | tee "${LOG_DIR}/build_split.log"

echo "========== Checking split data =========="
python check_our_covid_data.py --mode split --horizon "${HORIZON}" 2>&1 | tee "${LOG_DIR}/check_split.log"

# ---------- CSV header ----------
echo "seed,split,Y0_RMSE,Y1_RMSE,PEHE" > "${CSV_FILE}"

# ---------- Main loop ----------
for seed in "${SEEDS[@]}"; do
  run_train "${seed}"

  # Validation Y(0), Y(1)
  val_y0="$(run_sample "${seed}" "val" "a0" "${VAL_A0_CONFIG}" | tail -n 1)"
  val_y1="$(run_sample "${seed}" "val" "a1" "${VAL_A1_CONFIG}" | tail -n 1)"
  val_log="$(run_eval_dual "${seed}" "val" "${val_y0}" "${val_y1}" "${VAL_DATA_DIR}" | tail -n 1)"
  val_metrics="$(extract_metrics_from_log "${val_log}")"
  echo "${seed},val,${val_metrics}" >> "${CSV_FILE}"

  # Test Y(0), Y(1)
  test_y0="$(run_sample "${seed}" "test" "a0" "${TEST_A0_CONFIG}" | tail -n 1)"
  test_y1="$(run_sample "${seed}" "test" "a1" "${TEST_A1_CONFIG}" | tail -n 1)"
  test_log="$(run_eval_dual "${seed}" "test" "${test_y0}" "${test_y1}" "${TEST_DATA_DIR}" | tail -n 1)"
  test_metrics="$(extract_metrics_from_log "${test_log}")"
  echo "${seed},test,${test_metrics}" >> "${CSV_FILE}"

  echo "========== [seed=${seed}] Done =========="
done

# ---------- Summary ----------
python - "${CSV_FILE}" "${SUMMARY_FILE}" <<'PY'
import sys
import pandas as pd

csv_file = sys.argv[1]
summary_file = sys.argv[2]

df = pd.read_csv(csv_file)
metrics = ["Y0_RMSE", "Y1_RMSE", "PEHE"]

rows = []
for split, g in df.groupby("split", sort=False):
    row = {"split": split}
    for m in metrics:
        row[f"{m}_mean"] = g[m].mean()
        row[f"{m}_std"] = g[m].std(ddof=1)
    rows.append(row)

summary = pd.DataFrame(rows)
summary.to_csv(summary_file, index=False)

print("\n========== Per-seed metrics ==========")
print(df.to_string(index=False))

print("\n========== Mean ± Std ==========")
print(summary.to_string(index=False))
print(f"\nSaved per-seed metrics to: {csv_file}")
print(f"Saved summary metrics to : {summary_file}")
PY
