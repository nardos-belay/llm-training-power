#!/usr/bin/env python
"""
Turns the logs into pictures:
  logs/report.png  - power / utilization / NVLink / throughput over time with phase markers
  logs/nccl.png    - communication bandwidth vs message size
and prints average power per phase (idle vs compute vs communication vs training).

    python monitor/plot_metrics.py --logs logs
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def read_phases(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            ts, label = line.strip().split(maxsplit=1)
            out.append((float(ts), label))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--logs", default="logs")
    args = p.parse_args()
    L = lambda name: os.path.join(args.logs, name)  # noqa: E731

    gpu = pd.read_csv(L("gpu.csv"))
    t0 = gpu["time"].min()
    gpu["t"] = gpu["time"] - t0
    phases = read_phases(L("phases.txt"))

    has_nvl = gpu["nvlink_tx_GBps"].notna().any()
    train = None
    if os.path.exists(L("train.jsonl")):
        rows = [json.loads(x) for x in open(L("train.jsonl"))]
        train = pd.DataFrame([r for r in rows if "tokens_per_s" in r])
        if len(train):
            train["t"] = train["time"] - t0

    n_panels = 3 + int(has_nvl) + int(train is not None and len(train) > 0)
    fig, axes = plt.subplots(n_panels, 1, figsize=(14, 3.2 * n_panels), sharex=True)
    ax = iter(axes)

    a = next(ax)
    total = gpu.groupby(gpu["time"].round(0))["power_W"].sum() / gpu.groupby(gpu["time"].round(0))["gpu"].count() * gpu["gpu"].nunique()
    a2 = a.twinx()
    for g, d in gpu.groupby("gpu"):
        a.plot(d["t"], d["power_W"], lw=0.8, label=f"GPU{g}")
    a2.plot(total.index - t0, total.values, color="black", lw=1.5, alpha=0.5, label="total")
    a.set_ylabel("Power per GPU (W)")
    a2.set_ylabel("Total power (W)")
    a.legend(ncol=8, fontsize=7, loc="upper left")
    a.set_title("GPU power")

    a = next(ax)
    for g, d in gpu.groupby("gpu"):
        a.plot(d["t"], d["util_gpu_pct"], lw=0.8)
    a.set_ylabel("GPU util (%)")
    a.set_ylim(0, 105)

    a = next(ax)
    for g, d in gpu.groupby("gpu"):
        a.plot(d["t"], d["mem_used_GB"], lw=0.8)
    a.set_ylabel("Memory used (GB)")

    if has_nvl:
        a = next(ax)
        for g, d in gpu.groupby("gpu"):
            a.plot(d["t"], d["nvlink_tx_GBps"], lw=0.8)
        a.set_ylabel("NVLink TX (GB/s)")

    if train is not None and len(train):
        a = next(ax)
        a.plot(train["t"], train["tokens_per_s"], color="tab:blue", label="tokens/s")
        a.set_ylabel("tokens/s", color="tab:blue")
        a2 = a.twinx()
        a2.plot(train["t"], train["mfu"] * 100, color="tab:red", label="MFU %")
        a2.set_ylabel("MFU %", color="tab:red")

    for a in axes:
        for ts, label in phases:
            a.axvline(ts - t0, color="gray", ls="--", lw=0.8)
    for ts, label in phases:
        axes[0].text(ts - t0, axes[0].get_ylim()[1] * 0.95, label, rotation=90, va="top", fontsize=8)
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(L("report.png"), dpi=120)
    print(f"wrote {L('report.png')}")

    # average total power per phase
    if phases:
        bounds = phases + [(gpu["time"].max(), "end")]
        print("\naverage total power by phase:")
        for (s, label), (e, _) in zip(bounds[:-1], bounds[1:]):
            d = gpu[(gpu["time"] >= s) & (gpu["time"] < e)]
            if len(d):
                per_sample = d.groupby(d["time"].round(1))["power_W"].sum().mean()
                print(f"  {label:<20} {per_sample:8.0f} W   ({e - s:6.0f}s)")

    if os.path.exists(L("nccl.json")):
        res = pd.DataFrame(json.load(open(L("nccl.json"))))
        fig, a = plt.subplots(figsize=(8, 5))
        for op, d in res.groupby("op"):
            a.plot(d["bytes"] / 2**20, d["busbw_GBps"], marker="o", label=op)
        a.set_xscale("log", base=2)
        a.set_xlabel("message size (MB)")
        a.set_ylabel("bus bandwidth (GB/s)")
        a.set_title("NCCL collectives on this node")
        a.legend()
        a.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(L("nccl.png"), dpi=120)
        print(f"wrote {L('nccl.png')}")


if __name__ == "__main__":
    main()
