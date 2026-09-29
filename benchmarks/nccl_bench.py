#!/usr/bin/env python
"""
Measures GPU-to-GPU communication bandwidth (NVLink/NVSwitch) with the same collectives FSDP uses.

    torchrun --standalone --nproc_per_node=8 benchmarks/nccl_bench.py --out logs/nccl.json --sustain_seconds 20

algbw = bytes / time.  busbw = algbw * correction factor (same definition as nvidia's nccl-tests),
which is the number to compare against hardware NVLink bandwidth.
"""
import argparse
import json
import os
import time

import torch
import torch.distributed as dist


def make_op(op, nbytes, world, device):
    numel = (nbytes // 2 // world) * world          # bf16, divisible by world
    if op == "all_reduce":
        x = torch.randn(numel, dtype=torch.bfloat16, device=device)
        return (lambda: dist.all_reduce(x)), 2 * (world - 1) / world
    if op == "all_gather":
        inp = torch.randn(numel // world, dtype=torch.bfloat16, device=device)
        out = torch.empty(numel, dtype=torch.bfloat16, device=device)
        return (lambda: dist.all_gather_into_tensor(out, inp)), (world - 1) / world
    if op == "reduce_scatter":
        inp = torch.randn(numel, dtype=torch.bfloat16, device=device)
        out = torch.empty(numel // world, dtype=torch.bfloat16, device=device)
        return (lambda: dist.reduce_scatter_tensor(out, inp)), (world - 1) / world
    raise ValueError(op)


def time_op(fn, iters, warmup, device):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    t = torch.tensor([s.elapsed_time(e) / 1000 / iters], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)       # slowest rank defines the collective
    return t.item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="logs/nccl.json")
    p.add_argument("--min_mb", type=int, default=1)
    p.add_argument("--max_mb", type=int, default=2048)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--sustain_seconds", type=float, default=0, help="then hammer all_reduce so power/NVLink is visible")
    args = p.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    results = []
    for op in ["all_reduce", "all_gather", "reduce_scatter"]:
        if rank == 0:
            print(f"\n{op}  (world={world})\n{'size':>10} {'time_ms':>10} {'algbw GB/s':>12} {'busbw GB/s':>12}")
        mb = args.min_mb
        while mb <= args.max_mb:
            nbytes = mb * 2**20
            fn, factor = make_op(op, nbytes, world, device)
            t = time_op(fn, args.iters, 5, device)
            algbw = nbytes / t / 1e9
            r = {"op": op, "bytes": nbytes, "time_ms": t * 1e3, "algbw_GBps": algbw, "busbw_GBps": algbw * factor}
            results.append(r)
            if rank == 0:
                print(f"{mb:>8}MB {r['time_ms']:>10.3f} {algbw:>12.1f} {r['busbw_GBps']:>12.1f}")
            del fn
            torch.cuda.empty_cache()
            mb *= 2

    if args.sustain_seconds > 0:
        fn, _ = make_op("all_reduce", 1024 * 2**20, world, device)
        if rank == 0:
            print(f"\nsustained all_reduce for {args.sustain_seconds}s (watch the monitor)...")
        end = time.time() + args.sustain_seconds
        while True:
            for _ in range(10):
                fn()
            torch.cuda.synchronize()
            flag = torch.tensor([time.time() < end], device=device, dtype=torch.int)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            if not flag.item():
                break

    if rank == 0:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)
        best = max(r["busbw_GBps"] for r in results if r["op"] == "all_reduce")
        print(f"\npeak all_reduce busbw: {best:.0f} GB/s  (8x A100 SXM + NVSwitch is typically ~200-240)")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
