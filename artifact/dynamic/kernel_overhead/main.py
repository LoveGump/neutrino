import os
import sys
import subprocess
import shutil

METRICS = ["block_sched", "tensorop_count", "gmem_bytes", "dmat"]
# METRICS = ["dmat"]
# NOTE filter out distribution kernels (torch.randn) used to initialize test inputs
FILTERED_KERNEL = "distribution:copy"
# NOTE neutrino main: probes are built-in DSL tools, artifact name -> tool name
TOOL = {"block_sched": "block_sched", "tensorop_count": "tensorop", "gmem_bytes": "gmem_bytes", "dmat": "dmat"}

# PyTorch op_benchmark
TORCH_TESTS = ["norm", "softmax", "sum", "pool", "embedding", "gather"]

for test in TORCH_TESTS:
    os.makedirs(test, exist_ok=True)
    for metric in METRICS:
        os.makedirs(os.path.join(test, metric), exist_ok=True)
        print(test, metric)
        with open(os.path.join(test, metric, "stdout.log"), "w") as f:
            res = subprocess.run(
              ["neutrino", "--benchmark", "-p", TOOL[metric], "--filter", FILTERED_KERNEL, sys.executable, "-m", f"pt.{test}_test"], 
              stderr=subprocess.PIPE, stdout=f)
        tracedir = None
        for line in res.stderr.decode().split("\n"):
            if line.startswith("[info] trace in"): 
                tracedir = line.strip().split(" ")[-1]
                break
        if os.path.isdir(os.path.join(test, metric, "trace")):
            print(f"[warning] overwrite {os.path.join(test, metric, 'trace')}")
            shutil.rmtree(os.path.join(test, metric, "trace"))
        os.rename(tracedir, os.path.join(test, metric, "trace"))

# Triton and CUTLASS, modified from exposed_latency/main.py
COMMANDS = {
    "attn": [sys.executable, "attn.py"],
    "gmm":  [sys.executable, "gmm.py"],
    "gemm": ["../cutlass/build/examples/benchmark/gemm", "--iterations=100", "--benchmark"],
    "gemm-streamk": ["../cutlass/build/examples/benchmark/gemm-streamk", "--iterations=100", "--benchmark"],
    "conv": ["../cutlass/build/examples/benchmark/conv", "--iterations=100", "--benchmark"]
}

for test, command in COMMANDS.items():
    os.makedirs(test, exist_ok=True)
    for metric in METRICS:
        os.makedirs(os.path.join(test, metric), exist_ok=True)
        print(test, metric)
        with open(os.path.join(test, metric, "stdout.log"), "w") as f:
            res = subprocess.run(
                ["neutrino", "--benchmark", "-p", TOOL[metric], "--filter", FILTERED_KERNEL, *command], 
                stderr=subprocess.PIPE, stdout=f)
        tracedir = None
        for line in res.stderr.decode().split("\n"):
            if line.startswith("[info] trace in"): 
                tracedir = line.strip().split(" ")[-1]
                break
        if os.path.isdir(os.path.join(test, metric, "trace")):
            print(f"[warning] overwrite {os.path.join(test, metric, 'trace')}")
            shutil.rmtree(os.path.join(test, metric, "trace"))
        os.rename(tracedir, os.path.join(test, metric, "trace"))