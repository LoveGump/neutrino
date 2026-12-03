import os
import shutil
import subprocess

BASE = "compiled"
TESTS = ["block_sched", "gmem_bytes", "tensorop_count", "dmat"]
MODELS = ["resnet-bs32", "sd-bs1", "mamba-bs32", "llama1b-bs32", "llama3b-bs32", "llama8b-bs32", "llama8b-bs128", "llama8b-bs256"]

for model in MODELS:
    os.makedirs(os.path.join(model), exist_ok=True)
    for test in TESTS:
        os.makedirs(os.path.join(model, test), exist_ok=True)
        dirs = os.listdir(os.path.join(BASE, model))
        for sub in dirs:
            os.makedirs(os.path.join(model, test, sub[:-3]), exist_ok=True)
            cmd = ["neutrino", "-p", {"tensorop_count": "tensorop"}.get(test, test), "--memusage", "python", os.path.join(BASE, model, sub)]
            print(" ".join(cmd))
            res = subprocess.run(cmd, stderr=subprocess.PIPE, stdout=subprocess.PIPE)
            tracedir = None
            for line in res.stderr.decode().strip().split("\n"):
                if line.startswith("[info] trace in"): 
                    tracedir = line.strip().split(" ")[-1]
                    break
            if os.path.isdir(os.path.join(model, test, sub[:-3], os.path.basename(tracedir))):
                print(f"[warning] overwrite {os.path.join(model, test, sub[:-3], os.path.basename(tracedir))}")
                shutil.rmtree(os.path.join(model, test, sub[:-3], os.path.basename(tracedir)))
            os.rename(tracedir, os.path.join(model, test, sub[:-3], os.path.basename(tracedir)))
            with open(os.path.join(model, test, sub[:-3], "stdout.log"), "w") as f:
                f.write(res.stdout.decode())