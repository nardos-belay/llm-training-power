#!/usr/bin/env python
"""
Pure-compute burn: big bf16 matmuls on every GPU at once. Shows the max TFLOPs each GPU
really reaches and what "100% compute" looks like on the power graph.

    torchrun --standalone --nproc_per_node=8 benchmarks/matmul_bench.py --seconds 20
"""
import argparse
import os
import time

import torch
import torch.distributed as dist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument("--n", type=int, default=8192)
    args = p.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    n = args.n
    a = torch.randn(n, n, dtype=torch.bfloat16, device=device)
    b = torch.randn(n, n, dtype=torch.bfloat16, device=device)
    for _ in range(5):
        a @ b
    torch.cuda.synchronize()
    dist.barrier()

    count, t0 = 0, time.time()
    while time.time() - t0 < args.seconds:
        for _ in range(20):
            a @ b
        torch.cuda.synchronize()
        count += 20
    dt = time.time() - t0
    tflops = torch.tensor([2 * n**3 * count / dt / 1e12], device=device)

    all_t = [torch.zeros_like(tflops) for _ in range(world)]
    dist.all_gather(all_t, tflops)
    if rank == 0:
        vals = [round(t.item(), 1) for t in all_t]
        print(f"bf16 matmul TFLOPs per GPU: {vals}  (A100 peak 312; ~250-290 is normal)")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
