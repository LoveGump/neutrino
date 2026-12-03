"""Paper Fig.13 (artifact "Fig.12") collection, Neutrino side only.

Adapted from dynamic/exposed_latency/main.py: the Nsight Compute step is skipped
because this machine has RmProfilingAdminOnly=1 and no sudo (ERR_NVGPUCTRPERM).
Keeps the dry run (raw.log) and the Neutrino run (neu.log + trace dir "neu").
Run from artifact/dynamic/exposed_latency/.
"""
import os
import shutil
import subprocess
import sys

NEUTRINO_TESTS = ["block_sched", "tensorop_count", "gmem_bytes"]
# neutrino main: built-in DSL tools; callbacks off so epilogue only covers trace copy + dump
TOOL = {"block_sched": "block_sched", "tensorop_count": "tensorop", "gmem_bytes": "gmem_bytes"}
COMMANDS = {
    "attn": [sys.executable, "attn.py", "4", "32", "4096", "64", "128", "64", "2", "4"],
    "gmm":  [sys.executable, "gmm.py", "512", "512", "512", "512"],
    "gemm": ["../cutlass/build/examples/benchmark/gemm", "--iterations=100"],
    "conv": ["../cutlass/build/examples/benchmark/conv", "--n=256", "--h=56", "--w=56",
             "--c=128", "--k=128", "--r=3", "--s=3"],
}

for name, command in COMMANDS.items():
    for metric in NEUTRINO_TESTS:
        out = os.path.join(name, metric)
        os.makedirs(out, exist_ok=True)
        print(name, metric, flush=True)
        with open(os.path.join(out, "raw.log"), "w") as f:
            rc = subprocess.call(command, stdout=f, stderr=subprocess.STDOUT)
        print(f"  raw exit={rc}", flush=True)
        with open(os.path.join(out, "neu.log"), "w") as f:
            res = subprocess.run(["neutrino", "-p", TOOL[metric], "--no-callback", "-k", name, *command],
                                 stderr=subprocess.PIPE, stdout=f)
        err = res.stderr.decode(errors="ignore")
        with open(os.path.join(out, "neu.err"), "w") as f:
            f.write(err)
        tracedir = None
        for line in err.split("\n"):
            if line.startswith("[info] trace in"):
                tracedir = line.strip().split(" ")[-1]
                break
        dst = os.path.join(out, "neu")
        if tracedir and os.path.isdir(tracedir):
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            shutil.move(tracedir, dst)
        print(f"  neutrino exit={res.returncode} trace={tracedir}", flush=True)
