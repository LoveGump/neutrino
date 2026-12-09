"""Paper Fig.13 (artifact "Fig.12") collection, Neutrino side only.

Adapted from dynamic/exposed_latency/main.py: the Nsight Compute step is skipped
because this machine has RmProfilingAdminOnly=1 and no sudo (ERR_NVGPUCTRPERM).
Keeps the dry run (raw.log) and the Neutrino run (neu.log + trace dir "neu").
Run from artifact/dynamic/exposed_latency/:

  python exposed_latency_neutrino.py [--tracedir DIR] [--out DIR] [workload ...]

  --tracedir  where neutrino writes traces while running (default ./trace). Use a
              local disk such as /tmp to keep the epilogue (trace dump) off the
              shared filesystem; the epilogue is part of the exposed latency.
  --out       where per-workload results go (default "."), layout <out>/<name>/<probe>/
  workload    subset of COMMANDS keys, e.g. gemm4096 (default: attn gmm gemm conv)
"""
import os
import shutil
import subprocess
import sys

NEUTRINO_TESTS = ["block_sched", "tensorop_count", "gmem_bytes"]
# neutrino main: built-in DSL tools; callbacks off so epilogue only covers trace copy + dump
TOOL = {"block_sched": "block_sched", "tensorop_count": "tensorop", "gmem_bytes": "gmem_bytes"}
GEMM = "../cutlass/build/examples/benchmark/gemm"
COMMANDS = {
    "attn": [sys.executable, "attn.py", "4", "32", "4096", "64", "128", "64", "2", "4"],
    "gmm":  [sys.executable, "gmm.py", "512", "512", "512", "512"],
    "gemm": [GEMM, "--iterations=100"],
    "conv": ["../cutlass/build/examples/benchmark/conv", "--n=256", "--h=56", "--w=56",
             "--c=128", "--k=128", "--r=3", "--s=3"],
    # supplementary: the default 2048^3 gemm runs ~0.1ms, so fixed costs dominate
    "gemm4096": [GEMM, "--m=4096", "--n=4096", "--k=4096", "--iterations=100"],
}
KERNEL_FILTER = {"gemm4096": "gemm"}  # -k substring of the kernel name
DEFAULT = ["attn", "gmm", "gemm", "conv"]


def pop_opt(args, flag, default):
    if flag in args:
        i = args.index(flag)
        val = args[i + 1]
        return val, args[:i] + args[i + 2:]
    return default, args


args = sys.argv[1:]
TRACEDIR, args = pop_opt(args, "--tracedir", "./trace")
OUT, args = pop_opt(args, "--out", ".")
NAMES = args or DEFAULT
print(f"[info] tracedir={TRACEDIR} out={OUT} workloads={NAMES}", flush=True)

for name in NAMES:
    command = COMMANDS[name]
    for metric in NEUTRINO_TESTS:
        out = os.path.join(OUT, name, metric)
        os.makedirs(out, exist_ok=True)
        print(name, metric, flush=True)
        with open(os.path.join(out, "raw.log"), "w") as f:
            rc = subprocess.call(command, stdout=f, stderr=subprocess.STDOUT)
        print(f"  raw exit={rc}", flush=True)
        with open(os.path.join(out, "neu.log"), "w") as f:
            res = subprocess.run(["neutrino", "-p", TOOL[metric], "--no-callback", "--tracedir", TRACEDIR,
                                  "-k", KERNEL_FILTER.get(name, name), *command],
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
