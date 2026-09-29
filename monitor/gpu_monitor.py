#!/usr/bin/env python
"""
Samples every GPU (power, utilization, memory, clocks, temperature, energy, NVLink traffic)
and writes a CSV you can plot later. Also prints a live line so you can watch the power jump.

    python monitor/gpu_monitor.py --out logs/gpu.csv --interval 0.5
Stop with Ctrl+C or `kill <pid>`.
"""
import argparse
import csv
import signal
import sys
import time

import pynvml as nv

HEADER = ["time", "gpu", "power_W", "power_limit_W", "util_gpu_pct", "util_mem_pct", "mem_used_GB",
          "temp_C", "sm_clock_MHz", "energy_J", "nvlink_tx_GBps", "nvlink_rx_GBps"]


class NvLinkCounter:
    """Cumulative NVLink data counters via NVML field values (summed over all links)."""

    def __init__(self, handle):
        self.h = handle
        self.tx_id = getattr(nv, "NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX", None)
        self.rx_id = getattr(nv, "NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX", None)
        self.links = getattr(nv, "NVML_NVLINK_MAX_LINKS", 12)
        self.ok = self.tx_id is not None and self._read() is not None
        self.prev = self._read() if self.ok else None
        self.prev_t = time.time()

    def _read(self):
        try:
            ids = [(self.tx_id, l) for l in range(self.links)] + [(self.rx_id, l) for l in range(self.links)]
            vals = nv.nvmlDeviceGetFieldValues(self.h, ids)
        except Exception:
            return None
        tx = rx = good = 0
        for j, v in enumerate(vals):
            if v.nvmlReturn != 0:
                continue
            good += 1
            if j < self.links:
                tx += v.value.ullVal
            else:
                rx += v.value.ullVal
        return (tx, rx) if good else None       # KiB

    def rate(self):
        if not self.ok:
            return None, None
        now, cur = time.time(), self._read()
        if cur is None:
            return None, None
        dt = max(now - self.prev_t, 1e-6)
        tx = (cur[0] - self.prev[0]) * 1024 / dt / 1e9
        rx = (cur[1] - self.prev[1]) * 1024 / dt / 1e9
        self.prev, self.prev_t = cur, now
        return round(tx, 2), round(rx, 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="logs/gpu.csv")
    p.add_argument("--interval", type=float, default=0.5)
    p.add_argument("--print_every", type=float, default=2.0)
    args = p.parse_args()

    nv.nvmlInit()
    handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())]
    names = {nv.nvmlDeviceGetName(h) for h in handles}
    links = [NvLinkCounter(h) for h in handles]
    print(f"[monitor] {len(handles)} GPUs: {names} | NVLink counters: "
          f"{'yes' if all(l.ok for l in links) else 'not available (use dcgmi dmon, see README)'}",
          file=sys.stderr, flush=True)

    running = True

    def stop(*_):
        nonlocal running
        running = False
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    last_print = 0.0
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        while running:
            tick = time.time()
            powers = []
            for i, h in enumerate(handles):
                power = nv.nvmlDeviceGetPowerUsage(h) / 1000
                limit = nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000
                util = nv.nvmlDeviceGetUtilizationRates(h)
                mem = nv.nvmlDeviceGetMemoryInfo(h)
                temp = nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)
                sm = nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)
                energy = nv.nvmlDeviceGetTotalEnergyConsumption(h) / 1000
                tx, rx = links[i].rate()
                w.writerow([round(tick, 3), i, round(power, 1), round(limit), util.gpu, util.memory,
                            round(mem.used / 1e9, 2), temp, sm, round(energy, 1),
                            "" if tx is None else tx, "" if rx is None else rx])
                powers.append(power)
            f.flush()

            if tick - last_print >= args.print_every:
                print(f"[monitor] total {sum(powers):7.0f} W | per GPU: "
                      + " ".join(f"{x:4.0f}" for x in powers), file=sys.stderr, flush=True)
                last_print = tick
            time.sleep(max(0.0, args.interval - (time.time() - tick)))

    nv.nvmlShutdown()
    print(f"[monitor] wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
