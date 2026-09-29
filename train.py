#!/usr/bin/env python
"""
Full fine-tuning of a causal LM on ShareGPT with PyTorch FSDP (8x A100, one node).

Launch:
    torchrun --standalone --nproc_per_node=8 train.py --model Qwen/Qwen2.5-7B --data data/sharegpt_tok

Every logged step writes to logs/train.jsonl:
    loss, lr, grad_norm, step_time, tokens/s, TFLOPs/GPU, MFU,
    estimated communication volume per GPU and the NVLink bandwidth it implies, peak memory.
"""
import argparse
import contextlib
import functools
import json
import math
import os
import time

import torch
import torch.distributed as dist
from datasets import load_from_disk
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl, apply_activation_checkpointing, checkpoint_wrapper)
from torch.distributed.fsdp import BackwardPrefetch, FullStateDictConfig
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy, StateDictType
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer

A100_BF16_PEAK_TFLOPS = 312.0   # dense bf16 tensor-core peak per A100

SHARDING = {
    "full": ShardingStrategy.FULL_SHARD,        # ZeRO-3: least memory, most communication
    "grad_op": ShardingStrategy.SHARD_GRAD_OP,  # ZeRO-2
    "none": ShardingStrategy.NO_SHARD,          # plain DDP (only fits small models)
}
# collectives per micro-step, in units of "one full copy of the bf16 params"
COMM_UNITS = {"full": 3, "grad_op": 2, "none": 2}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--data", default="data/sharegpt_tok")
    p.add_argument("--out", default="checkpoints/run1")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max_steps", type=int, default=-1, help="stop early (optimizer steps); -1 = full epochs")
    p.add_argument("--micro_bs", type=int, default=2, help="sequences per GPU per forward")
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--min_lr_ratio", type=float, default=0.1)
    p.add_argument("--warmup_steps", type=int, default=50)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--sharding", choices=list(SHARDING), default="full")
    p.add_argument("--no_grad_ckpt", action="store_true", help="disable activation checkpointing")
    p.add_argument("--log_every", type=int, default=1)
    p.add_argument("--eval_every", type=int, default=200)
    p.add_argument("--eval_batches", type=int, default=50)
    p.add_argument("--save_every", type=int, default=0, help="0 = only save at the end")
    p.add_argument("--log_file", default="logs/train.jsonl")
    p.add_argument("--profile", action="store_true", help="torch.profiler trace of a few steps (rank 0)")
    p.add_argument("--profile_dir", default="logs/profile")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ----------------------------------------------------------------------------- helpers
def get_decoder_layer_cls(model):
    names = set(getattr(model, "_no_split_modules", None) or [])
    for m in model.modules():
        if type(m).__name__ in names:
            return type(m)
    raise ValueError(f"could not find decoder layer class (looked for {names})")


def lr_lambda(step, warmup, total, min_ratio):
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


class Collator:
    def __init__(self, pad_id, multiple=64):
        self.pad_id, self.multiple = pad_id, multiple

    def __call__(self, batch):
        L = max(len(b["input_ids"]) for b in batch)
        L = -(-L // self.multiple) * self.multiple          # round up -> friendlier kernel shapes
        n = len(batch)
        ids = torch.full((n, L), self.pad_id, dtype=torch.long)
        labels = torch.full((n, L), -100, dtype=torch.long)
        attn = torch.zeros((n, L), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            labels[i, :k] = torch.tensor(b["labels"])
            attn[i, :k] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": attn}


@torch.no_grad()
def evaluate(model, loader, device, max_batches):
    model.eval()
    tot = torch.zeros(2, device=device)
    for i, b in enumerate(loader):
        if i >= max_batches:
            break
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        out = model(**b)                     # every rank must run the same number of forwards
        n = (b["labels"][:, 1:] != -100).sum()
        if n > 0:
            tot[0] += out.loss.float() * n
            tot[1] += n
    dist.all_reduce(tot)
    model.train()
    return (tot[0] / tot[1].clamp(min=1)).item()


def save_checkpoint(model, tok, out_dir, rank):
    cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
        sd = model.state_dict()
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        sd = {k: v.to(torch.bfloat16) for k, v in sd.items()}
        model.module.config.torch_dtype = torch.bfloat16
        model.module.save_pretrained(out_dir, state_dict=sd, safe_serialization=True)
        tok.save_pretrained(out_dir)
        print(f"saved checkpoint -> {out_dir}", flush=True)
    dist.barrier()


# ----------------------------------------------------------------------------- main
def main():
    args = parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    is_main = rank == 0

    def log(*a):
        if is_main:
            print(*a, flush=True)

    # ---- data
    tok_src = args.data if os.path.exists(os.path.join(args.data, "tokenizer_config.json")) else args.model
    tok = AutoTokenizer.from_pretrained(tok_src)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ds = load_from_disk(args.data)
    train_ds = ds["train"].select_columns(["input_ids", "labels"])
    eval_ds = ds["test"].select_columns(["input_ids", "labels"])

    collate = Collator(pad_id)
    train_sampler = DistributedSampler(train_ds, world, rank, shuffle=True, seed=args.seed)
    eval_sampler = DistributedSampler(eval_ds, world, rank, shuffle=False)
    train_loader = DataLoader(train_ds, batch_size=args.micro_bs, sampler=train_sampler, collate_fn=collate,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    eval_loader = DataLoader(eval_ds, batch_size=args.micro_bs, sampler=eval_sampler, collate_fn=collate,
                             num_workers=args.num_workers, pin_memory=True)

    # ---- model (fp32 master weights on CPU; FSDP shards them onto the GPUs)
    log(f"loading {args.model} ...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32, low_cpu_mem_usage=True, attn_implementation="sdpa")
    if len(tok) > model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tok))
    model.config.use_cache = False
    n_params = sum(p.numel() for p in model.parameters())
    layer_cls = get_decoder_layer_cls(model)
    log(f"params: {n_params/1e9:.2f}B | wrapping {layer_cls.__name__} | sharding={args.sharding}")

    model = FSDP(
        model,
        auto_wrap_policy=functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={layer_cls}),
        mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16),
        sharding_strategy=SHARDING[args.sharding],
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,   # overlap all-gather with backward compute
        device_id=device,
        limit_all_gathers=True,
        use_orig_params=True,
    )
    if not args.no_grad_ckpt:
        apply_activation_checkpointing(
            model,
            checkpoint_wrapper_fn=functools.partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
            check_fn=lambda m: isinstance(m, layer_cls))

    # ---- optimizer / schedule
    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    steps_per_epoch = len(train_loader) // args.grad_accum
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_lambda(s, args.warmup_steps, total_steps, args.min_lr_ratio))

    global_bs = args.micro_bs * args.grad_accum * world
    comm_gb_per_step = (COMM_UNITS[args.sharding] * n_params * 2 * (world - 1) / world
                        * args.grad_accum / 1e9)
    log(f"world={world} | global batch={global_bs} seqs | steps={total_steps} | "
        f"est. comm per GPU per step ~{comm_gb_per_step:.1f} GB")

    # ---- profiler (rank 0 only, a handful of steps)
    if args.profile and is_main:
        prof_ctx = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            schedule=torch.profiler.schedule(wait=5, warmup=2, active=3, repeat=1),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(args.profile_dir))
    else:
        prof_ctx = contextlib.nullcontext()

    log_f = None
    if is_main:
        os.makedirs(os.path.dirname(args.log_file) or ".", exist_ok=True)
        log_f = open(args.log_file, "a")

    # ---- train
    model.train()
    step, micro, done = 0, 0, False
    loss_sum = torch.zeros((), device=device)
    tok_sum = torch.zeros((), device=device)
    t0 = time.time()

    with prof_ctx as prof:
        for epoch in range(args.epochs):
            train_sampler.set_epoch(epoch)
            for batch in train_loader:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                out = model(**batch)
                (out.loss / args.grad_accum).backward()
                loss_sum += out.loss.detach().float()
                tok_sum += batch["attention_mask"].sum()
                micro += 1
                if micro < args.grad_accum:
                    continue
                micro = 0

                gnorm = model.clip_grad_norm_(args.max_grad_norm)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if prof is not None:
                    prof.step()

                if step % args.log_every == 0:
                    torch.cuda.synchronize()
                    dt = (time.time() - t0) / args.log_every
                    stats = torch.stack([loss_sum / (args.grad_accum * args.log_every), tok_sum.float()])
                    dist.all_reduce(stats)
                    loss = stats[0].item() / world
                    tokens_per_s = stats[1].item() / (dt * args.log_every)
                    tflops = 6 * n_params * tokens_per_s / world / 1e12
                    rec = {
                        "time": time.time(), "step": step, "epoch": epoch, "loss": round(loss, 4),
                        "lr": sched.get_last_lr()[0], "grad_norm": round(float(gnorm), 3),
                        "step_time_s": round(dt, 3),
                        "tokens_per_s": round(tokens_per_s), "tokens_per_s_per_gpu": round(tokens_per_s / world),
                        "tflops_per_gpu": round(tflops, 1), "mfu": round(tflops / A100_BF16_PEAK_TFLOPS, 3),
                        "comm_GB_per_gpu": round(comm_gb_per_step, 2),
                        "comm_GBps_per_gpu": round(comm_gb_per_step / dt, 1),
                        "mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 1),
                    }
                    if is_main:
                        log_f.write(json.dumps(rec) + "\n")
                        log_f.flush()
                        log(f"step {step}/{total_steps} loss {rec['loss']:.4f} lr {rec['lr']:.2e} "
                            f"| {rec['step_time_s']:.2f}s/step {rec['tokens_per_s']:,} tok/s "
                            f"| {rec['tflops_per_gpu']} TFLOPs/GPU MFU {rec['mfu']:.0%} "
                            f"| comm ~{rec['comm_GBps_per_gpu']} GB/s/GPU | mem {rec['mem_GB']}GB")
                    loss_sum.zero_()
                    tok_sum.zero_()
                    t0 = time.time()

                if args.eval_every and step % args.eval_every == 0:
                    ev = evaluate(model, eval_loader, device, args.eval_batches)
                    log(f"[eval] step {step} loss {ev:.4f} ppl {math.exp(min(ev, 20)):.2f}")
                    if is_main:
                        log_f.write(json.dumps({"time": time.time(), "step": step, "eval_loss": ev}) + "\n")
                        log_f.flush()
                    t0 = time.time()

                if args.save_every and step % args.save_every == 0:
                    save_checkpoint(model, tok, f"{args.out}/step{step}", rank)
                    t0 = time.time()

                if step >= total_steps:
                    done = True
                    break
            if done:
                break

    save_checkpoint(model, tok, f"{args.out}/final", rank)
    if log_f:
        log_f.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
