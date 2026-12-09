"""Summarize dynamic exposed-latency runs (paper Fig.13, Neutrino side only).

Per workload/probe: median prologue/kernel/epilogue over [exec] lines in neu/event.log,
skipping the first launch (prologue > 100 ms, includes JIT probing). "original" is the
unprobed time reported by the workload itself in raw.log. Output columns match
static/exposed_latency/*.csv so the two can be compared (ncu column left empty).
Usage: python exposed_latency_summary.py <results dir> [workload ...]   (default: attn gmm conv gemm)
"""
import csv
import os
import re
import statistics as st
import sys

BASE = sys.argv[1]
NAMES = sys.argv[2:] or ["attn", "gmm", "conv", "gemm"]
PROBES = [("block_sched", "thr_sched"), ("tensorop_count", "tensor_count"), ("gmem_bytes", "gmem_bytes")]


def original_ms(name, path):
    text = open(path, errors="ignore").read()
    if name in ("attn", "gmm"):
        return float(re.findall(r"\[perf\] ([0-9.]+)ms", text)[-1])
    rows = [l for l in text.splitlines() if l and l[0].isdigit()]
    if name.startswith("gemm"):
        return float(rows[-1].split(",")[6])   # M,N,K,Alpha,Beta,Pass,Time,GFLOPs
    return float(rows[-1].split(",")[8])       # Idx,N,H,W,C,K,R,S,Runtime,GFLOPs


for name in NAMES:
    out = []
    for probe, label in PROBES:
        d = os.path.join(BASE, name, probe)
        pro, ker, epi = [], [], []
        for line in open(os.path.join(d, "neu", "event.log"), errors="ignore"):
            if line.startswith("[exec] prologue"):
                a = line.split()
                if float(a[2]) > 100:
                    continue
                pro.append(float(a[2])); ker.append(float(a[4])); epi.append(float(a[6]))
        p, k, e = st.median(pro), st.median(ker), st.median(epi)
        orig = original_ms(name, os.path.join(d, "raw.log"))
        out.append({"probe": label, "neutrino": p + k + e, "prologue": p, "kernel": k,
                    "epilogue": e, "original": orig, "ncu": "", "n_launch": len(ker)})
    path = os.path.join(BASE, f"{name}_dynamic.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(out)
    print(name, "  ".join(f"{r['probe']} {r['neutrino']/r['original']:.2f}x "
                          f"(pro {r['prologue']/r['neutrino']:.1%}, kern {r['kernel']:.3f}ms, "
                          f"epi {r['epilogue']:.3f}ms, orig {r['original']:.3f}ms, n={r['n_launch']})"
                          for r in out))
