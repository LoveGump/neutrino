"""Compare max_mem results (static or dynamic layout) with paper Fig.12 labels.
Usage: python compare_max_mem.py <base_dir>   e.g. dynamic/max_mem/results or static/max_mem"""
import os, sys
PAPER = {  # model: orig, block_sched, gmem_bytes(=tensorop_count), dmat
 "resnet-bs32": ("562MB", "6.1MB", "98MB", "7.08GB"), "sd-bs1": ("2.11GB", "3.1MB", "50MB", "1.78GB"),
 "mamba-bs32": ("2.99GB", "5.5MB", "88MB", "2.45GB"), "llama1b-bs32": ("2.57GB", "224KB", "3.5MB", "759MB"),
 "llama3b-bs32": ("6.29GB", "384KB", "6MB", "1.05GB"), "llama8b-bs32": ("15.27GB", "512KB", "8MB", "1.35GB"),
 "llama8b-bs128": ("15.52GB", "2MB", "32MB", "2.75GB"), "llama8b-bs256": ("16.05GB", "4MB", "64MB", "5.50GB")}
COL = {"block_sched": 1, "gmem_bytes": 2, "tensorop_count": 2, "dmat": 3}
def h(b):
    for u, s in (("GB", 2**30), ("MB", 2**20), ("KB", 2**10)):
        if b >= s: return f"{b/s:.3g}{u}"
    return f"{b}B"
base = sys.argv[1]
for model in PAPER:
    mdir = os.path.join(base, model)
    if not os.path.isdir(mdir): continue
    for test in ("block_sched", "gmem_bytes", "tensorop_count", "dmat"):
        tdir = os.path.join(mdir, test)
        if not os.path.isdir(tdir): continue
        orig = mx = 0
        for sub in os.listdir(tdir):
            p = os.path.join(tdir, sub)
            if not os.path.isfile(os.path.join(p, "stdout.log")): continue
            for line in open(os.path.join(p, "stdout.log"), errors="ignore"):
                if line.startswith("max memory:"): orig = max(orig, int(line.split()[-1]))
            for tr in os.listdir(p):
                ev = os.path.join(p, tr, "event.log")
                if os.path.isfile(ev):
                    for line in open(ev, errors="ignore"):
                        if line.startswith("[exec] probe-mem"): mx = max(mx, int(line.split()[2]))
        pp = PAPER[model]
        print(f"{model:14} {test:15} orig {h(orig):>8} (paper {pp[0]:>7})   probe {h(mx):>8} (paper {pp[COL[test]]:>6})")
