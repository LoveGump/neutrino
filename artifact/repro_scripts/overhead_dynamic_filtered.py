# Extract 

import os
import shutil

BASE = "/cpfs01/projects-HDD/xuyuedong_HDD/xuyuedong/fjq/neutrino/artifact/dynamic/kernel_overhead"
WORKLOADS = ["gemm", "gemm-streamk", "conv", "gmm", "attn", "norm", "softmax", "sum", "pool", "embedding", "gather"]
TESTS = ["block_sched", "gmem_bytes", "tensorop_count", "dmat"]

for op in WORKLOADS:
    op = os.path.join(BASE, op)
    tests = [test for test in os.listdir(op) if os.path.isdir(os.path.join(op, test))]
    for test in ('block_sched', 'tensorop_count', 'gmem_bytes', 'dmat'):
        with open(os.path.join(op, test, "trace", "event.log"), "r", encoding='utf8', errors='ignore') as f:
            event_log = f.read()
        sum_impact, count = 0.0, 0
        for line in event_log.split("\n"):
            if line.startswith("[benchmark] prologue"):
                # [benchmark] prologue 506.046265 kernel 0.096256 epilogue 1.012640 original 0.091968 impact 1.046625 0
                line_list = line.split(" ")
                prologue = float(line_list[2])
                if prologue > 100: continue  # skip first launch (JIT), same as static scripts
                # print(line_list)
                sum_impact += float(line_list[10])
                count += 1
        kernel_dir = os.path.join(op, test, "trace", "kernel")
        diffs = []
        for kernel in os.listdir(kernel_dir):
            content = os.listdir(os.path.join(kernel_dir, kernel))
            if "pruned.bin" in content:
                process_log = open(os.path.join(kernel_dir, kernel, "process.log"), "r", encoding="utf-8", errors="ignore").read().split("\n")
                used_registers = []
                for line in process_log:
                    # print(line)
                    if line.startswith("ptxas info    : Used "):
                        used_registers.append(int(line[21:].split(" ")[0]))
                    elif line.endswith(" bytes spill loads"):
                        spill = int(line[:-18].split(" ")[-1])
                        # if spill != 0:
                        #     print(f"[error] use {spill} bytes register spilling")
                # ptxas order in process.log: probed, pruned (, countd for dmat) -> probed - pruned
                # (the artifact formula for 3 entries gave pruned - probed, i.e. the wrong sign)
                if len(used_registers) >= 2:
                    diffs.append(used_registers[0] - used_registers[1])
            # else:
            #     # print(f"[warning] {kernel} compilation failed, ignored")
        workload = os.path.basename(op)
        print(workload, test, sum_impact / count, sum(diffs) / len(diffs))
        