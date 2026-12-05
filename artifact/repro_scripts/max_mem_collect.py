"""Fig.11 trace collection, adapted from dynamic.ipynb section 4.

Differences from the notebook cell:
  * results go to max_mem/results/<model>/<probe>/<sub>/ instead of the cwd root
  * only stderr lines starting with "[info] trace in" are treated as trace dirs
    (the original treats every stderr line as a path, which breaks on warnings)
  * traces are moved, not copied, to avoid doubling disk usage
Layout matches static/max_mem, so repro_scripts/fig11_max_mem.py can analyze it
when run with BASE pointing at max_mem/results.
Run from artifact/dynamic/:  python ../repro_scripts/max_mem_collect.py [--filter a:b] [model ...]
"""
import os
import shutil
import subprocess
import sys

BASE = "max_mem/compiled"
OUT = "max_mem/results"
TESTS = ["block_sched", "gmem_bytes", "tensorop_count", "dmat"]
MODELS = ["resnet-bs32", "sd-bs1", "mamba-bs32", "llama1b-bs32", "llama3b-bs32",
          "llama8b-bs32", "llama8b-bs128", "llama8b-bs256"]
# Exclude benchmark-harness kernels so that the max comes from model kernels, as in the
# paper: FillFunctor (inductor L2 flush in benchmark_gpu) and Distribution* (rand_strided
# inputs). Override with `--filter <a:b>`, or `--filter ""` to instrument everything.
FILTER = "distribution:FillFunctor"
args = sys.argv[1:]
if "--filter" in args:
    i = args.index("--filter")
    FILTER = args[i + 1]
    args = args[:i] + args[i + 2:]
if args:
    MODELS = args
print(f"[info] filter = {FILTER!r}, models = {MODELS}", flush=True)

for model in MODELS:
    for test in TESTS:
        for sub in sorted(os.listdir(os.path.join(BASE, model))):
            dst = os.path.join(OUT, model, test, sub[:-3])
            os.makedirs(dst, exist_ok=True)
            cmd = ["neutrino", "-p", {"tensorop_count": "tensorop"}.get(test, test), "--memusage",
                   *(["--filter", FILTER] if FILTER else []), sys.executable, os.path.join(BASE, model, sub)]
            print(" ".join(cmd), flush=True)
            res = subprocess.run(cmd, stderr=subprocess.PIPE, stdout=subprocess.PIPE)
            err = res.stderr.decode(errors="ignore")
            with open(os.path.join(dst, "stdout.log"), "w") as f:
                f.write(res.stdout.decode(errors="ignore"))
            with open(os.path.join(dst, "stderr.log"), "w") as f:
                f.write(err)
            n = 0
            for line in err.split("\n"):
                if line.startswith("[info] trace in"):
                    tracedir = line.strip().split(" ")[-1]
                    if os.path.isdir(tracedir):
                        shutil.move(tracedir, os.path.join(dst, os.path.basename(tracedir)))
                        n += 1
            print(f"  exit={res.returncode} traces={n}", flush=True)
