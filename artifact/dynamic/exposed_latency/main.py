"""NOTE This shall be executed with `sudo` privilege"""
import os
import sys 
import subprocess

NEUTRINO_TESTS = ["block_sched", "tensorop_count", "gmem_bytes"]
# NOTE neutrino main: probes are built-in DSL tools, callbacks disabled as artifact TOMLs had none
TOOL = {"block_sched": "block_sched", "tensorop_count": "tensorop", "gmem_bytes": "gmem_bytes"}
NSIGHT_TESTS   = ["launch__waves_per_multiprocessor", "sm__inst_executed_pipe_tensor.sum", "sm__sass_data_bytes_mem_global.sum"]
COMMANDS = {
    "attn": [sys.executable, "attn.py",  "4", "32", "4096", "64", "128", "64", "2", "4"],
    "gmm":  [sys.executable, "gmm.py", "512", "512", "512", "512"],
    "gemm": ["../cutlass/build/examples/benchmark/gemm", "--iterations=100"],
    "conv": ["../cutlass/build/examples/benchmark/conv", "--n=256", "--h=56", "--w=56", "--c=128", "--k=128", "--r=3", "--s=3"]
}

for name, command in COMMANDS.items():
    os.makedirs(name, exist_ok=True)
    for ncu_metric, neu_metric in zip(NSIGHT_TESTS, NEUTRINO_TESTS):
        os.makedirs(os.path.join(name, neu_metric), exist_ok=True)
        # Dry Run
        print(name, ncu_metric, neu_metric)
        with open(os.path.join(name, neu_metric, "raw.log"), "w") as f:
            subprocess.call(command, stdout=f)
        # Run Nsight Compute
        with open(os.path.join(name, neu_metric, "ncu.log"), "w") as f:
            if name in ("attn", "gmm"):
                subprocess.call(["ncu", "--clock-control", "none", "--csv", "--metrics", ncu_metric, "-k", f"regex:{name}", *command], stdout=f)
            else:
                subprocess.call(["ncu", "--clock-control", "none", "--csv", "--metrics", ncu_metric, *command], stdout=f)
        # Run Neutrino
        with open(os.path.join(name, neu_metric, "neu.log"), "w") as f:
            res = subprocess.run(["neutrino", "-p", TOOL[neu_metric], "--no-callback", "-k", name, *command], stderr=subprocess.PIPE, stdout=f)
        tracedir = res.stderr.decode().strip().split(" ")[-1]
        os.rename(tracedir, os.path.join(name, neu_metric, "neu"))