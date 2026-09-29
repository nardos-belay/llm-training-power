# Fine-tune an LLM on ShareGPT with 8x A100 (Lambda) + watch compute, power and communication

```
llm-train/
├── setup.sh                     # one-time env setup on the Lambda box
├── run.sh                       # whole pipeline: idle → compute burn → NCCL test → training → plots
├── requirements.txt
├── train.py                     # PyTorch FSDP full fine-tune (bf16, activation checkpointing)
├── data/
│   └── prepare_sharegpt.py      # download → clean → ChatML → tokenize → mask non-assistant tokens
├── benchmarks/
│   ├── matmul_bench.py          # pure compute: real TFLOPs per GPU
│   └── nccl_bench.py            # pure communication: all_reduce / all_gather / reduce_scatter bandwidth
└── monitor/
    ├── gpu_monitor.py           # samples power, util, memory, clocks, energy, NVLink every 0.5s → CSV
    └── plot_metrics.py          # report.png + nccl.png + average power per phase
```

## 1. Launch and set up

1. On Lambda Cloud launch `8x A100 (80 GB SXM4)` (or 40 GB), attach a persistent filesystem so data and checkpoints survive.
2. `ssh ubuntu@<ip>`, copy this folder over (`scp -r llm-train ubuntu@<ip>:~`), then:

```bash
cd llm-train
bash setup.sh           # venv + deps, prints GPUs, NVLink topology, torch/NCCL versions
tmux new -s train       # so training survives an SSH disconnect
```

## 2. Smoke test first (small model, ~10 min)

```bash
MODEL=Qwen/Qwen2.5-1.5B MAX_STEPS=100 bash run.sh
```

## 3. Real run

```bash
rm -rf data/sharegpt_tok   # re-tokenize if you switch model family
MODEL=Qwen/Qwen2.5-7B MICRO_BS=2 GRAD_ACCUM=8 MAX_STEPS=-1 bash run.sh
```

| Model | A100 80GB | A100 40GB |
|---|---|---|
| 1.5B | MICRO_BS=8, GRAD_ACCUM=2 | MICRO_BS=4, GRAD_ACCUM=4 |
| 7B/8B | MICRO_BS=2–4, GRAD_ACCUM=4–8 | MICRO_BS=1, GRAD_ACCUM=16 |

Global batch = MICRO_BS × GRAD_ACCUM × 8. Aim for ~64–128 sequences. If you get OOM, halve MICRO_BS and double GRAD_ACCUM.
For Llama-3.1-8B run `huggingface-cli login` first (gated model).

## 4. What you get

`logs/train.out` — live per-step line:
```
step 120/1500 loss 1.0231 | 6.1s/step 43,000 tok/s | 118 TFLOPs/GPU MFU 38% | comm ~72 GB/s/GPU | mem 61GB
```
`logs/report.png` — power, utilization, memory, NVLink and throughput over time, with the phases marked.
`logs/nccl.png` — bus bandwidth vs message size.
Printed at the end — average total power per phase, e.g. idle ≈ 500 W, compute burn ≈ 3000 W, NCCL ≈ 1200 W, training ≈ 2500 W.

Profiler trace (rank 0, steps 8–10): `tensorboard --logdir logs/profile --bind_all`, open the Trace view.
You'll see `ncclKernel_AllGather` / `ncclKernel_ReduceScatter` on their own stream overlapping the matmul kernels. Gaps where compute waits for NCCL = communication-bound time.

## 5. How to read the numbers

**Compute.** `matmul_bench` shows the ceiling (~250–290 TFLOPs per A100). Training MFU of 35–50% is good for FSDP + activation checkpointing. `nvidia-smi` "util %" only means *a kernel was running*, so trust MFU/TFLOPs, not util.

**Communication.** `nccl_bench` all_reduce busbw on 8x A100 SXM with NVSwitch is typically ~200–240 GB/s. FULL_SHARD moves roughly 3 × params × 2 bytes per micro-step per GPU (all-gather fwd, all-gather bwd, reduce-scatter grads); `comm_GBps_per_gpu` in the log is that estimate. If it is close to the nccl_bench number, you're communication-bound → raise MICRO_BS or try `SHARDING=grad_op`.

**Power.** A100 SXM limit is 400 W. Idle ~50–70 W/GPU, communication alone ~120–180 W, full training ~250–400 W. Dips in the training power curve line up with data loading, eval, or checkpoint saving.

**NVLink per-link counters.** If `gpu_monitor` says NVLink counters are not available, use DCGM in another terminal:
```bash
dcgmi dmon -e 155,1002,1004,1011,1012 -d 500     # power, SM active, tensor active, NVLink TX/RX bytes
# or: nvidia-smi nvlink -gt d   (cumulative per-link counters)
```

## 6. Experiments worth trying
- `SHARDING=full` vs `SHARDING=grad_op` → compare comm GB/s, memory, tokens/s.
- `NCCL_DEBUG=INFO` → confirms NCCL uses NVLink (`via P2P/CUMEM` / `NVLS`) rather than PCIe/SHM.
- Remove activation checkpointing (`--no_grad_ckpt` in run.sh) → faster if memory allows.

## 7. Using the trained model
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
path = "checkpoints/Qwen2.5-7B-sharegpt/final"
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype="auto", device_map="auto")
prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nExplain NVLink simply.<|im_end|>\n<|im_start|>assistant\n"
out = model.generate(**tok(prompt, return_tensors="pt").to(model.device), max_new_tokens=200)
print(tok.decode(out[0], skip_special_tokens=True))
```

## Notes on ShareGPT
The data is scraped ChatGPT conversations: multilingual, some HTML remnants and duplicates, and its licence / OpenAI-terms status is unclear, so it's fine for learning and research but check before any commercial use. Cleaner alternatives in the same chat format: `HuggingFaceH4/ultrachat_200k`, `teknium/OpenHermes-2.5`, `allenai/tulu-3-sft-mixture`.
