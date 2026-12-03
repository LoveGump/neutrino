import os
import sys
import subprocess

BASE = os.path.dirname(__file__)

# Collect Fig.13a 4 32 4096 128 128 128 3 8
cmd = ["neutrino", "-p", "block_sched", "-k", "attn",
       sys.executable, "attn.py", "4", "32", "4096", "128", "128", "128", "3", "8"]
print(" ".join(cmd))
res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
# print(res.stdout, res.stderr)
trace_dir = res.stderr.decode().strip().split(" ")[-1]
# print(trace_dir, os.path.dirname(trace_dir), os.path.join(os.path.dirname(trace_dir), "execlusive_sched"))
os.rename(trace_dir, os.path.join(os.path.dirname(trace_dir), "exclusive_sched"))

# Collect Fig.13b
cmd = ["neutrino", "-p", "block_sched", "-k", "attn",
       sys.executable, "attn.py", "4", "32", "4096", "128", "128", "64", "2", "4"]
print(" ".join(cmd))
res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
# print(res.stdout, res.stderr)
trace_dir = res.stderr.decode().strip().split(" ")[-1]
# print(trace_dir, os.path.dirname(trace_dir), os.path.join(os.path.dirname(trace_dir), "shared_sched"))
os.rename(trace_dir, os.path.join(os.path.dirname(trace_dir), "shared_sched"))

# Collect Fig.13cd
cmd = ["neutrino", "-p", "program_progress", "-k", "attn",
       sys.executable, "attn.py", "4", "32", "4096", "128", "128", "64", "2", "4"]
print(" ".join(cmd))
res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
# print(res.stdout, res.stderr)
trace_dir = res.stderr.decode().strip().split(" ")[-1]
# print(trace_dir, os.path.dirname(trace_dir), os.path.join(os.path.dirname(trace_dir), "shared_acc"))
os.rename(trace_dir, os.path.join(os.path.dirname(trace_dir), "shared_acc"))
