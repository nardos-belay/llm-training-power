#!/usr/bin/env bash
# Full pipeline: idle baseline -> compute burn -> communication test -> training -> plots.
# Each phase is timestamped so the report shows exactly where the power jumps.
#
#   MODEL=Qwen/Qwen2.5-7B MICRO_BS=2 GRAD_ACCUM=8 MAX_STEPS=-1 bash run.sh
set -euo pipefail
source .venv/bin/activate

MODEL=${MODEL:-Qwen/Qwen2.5-1.5B}
DATA=${DATA:-data/sharegpt_tok}
MAX_LEN=${MAX_LEN:-2048}
MICRO_BS=${MICRO_BS:-4}
GRAD_ACCUM=${GRAD_ACCUM:-4}
LR=${LR:-1e-5}
MAX_STEPS=${MAX_STEPS:-300}        # -1 = full epoch
SHARDING=${SHARDING:-full}
NGPU=${NGPU:-8}
LOGS=${LOGS:-logs}

export NCCL_DEBUG=${NCCL_DEBUG:-WARN}   # set INFO to see which transport (NVLink/P2P) NCCL picked
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8

mkdir -p "$LOGS"
: > "$LOGS/phases.txt"
phase() { echo "$(date +%s.%N) $1" >> "$LOGS/phases.txt"; echo ">>> $1"; }

# 1) data (skipped if already prepared)
if [ ! -d "$DATA" ]; then
  python data/prepare_sharegpt.py --model "$MODEL" --out "$DATA" --max_len "$MAX_LEN"
fi

# 2) start monitor in the background
python monitor/gpu_monitor.py --out "$LOGS/gpu.csv" --interval 0.5 &
MON_PID=$!
trap 'kill $MON_PID 2>/dev/null || true' EXIT

phase idle;            sleep 15
phase compute_burn;    torchrun --standalone --nproc_per_node=$NGPU benchmarks/matmul_bench.py --seconds 20
phase idle2;           sleep 10
phase nccl_bench;      torchrun --standalone --nproc_per_node=$NGPU benchmarks/nccl_bench.py --out "$LOGS/nccl.json" --sustain_seconds 20
phase idle3;           sleep 10
phase training
torchrun --standalone --nproc_per_node=$NGPU train.py \
  --model "$MODEL" --data "$DATA" --out "checkpoints/$(basename $MODEL)-sharegpt" \
  --micro_bs "$MICRO_BS" --grad_accum "$GRAD_ACCUM" --lr "$LR" --max_steps "$MAX_STEPS" \
  --sharding "$SHARDING" --log_file "$LOGS/train.jsonl" --profile --profile_dir "$LOGS/profile" \
  2>&1 | tee "$LOGS/train.out"
phase cooldown;        sleep 10

kill $MON_PID; wait $MON_PID 2>/dev/null || true
python monitor/plot_metrics.py --logs "$LOGS"
echo "done -> $LOGS/report.png, $LOGS/nccl.png, profiler: tensorboard --logdir $LOGS/profile"
