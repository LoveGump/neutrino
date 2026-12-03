import os
import sys
import math

BASE = sys.argv[1]
os.chdir(BASE)
ops = [op for op in os.listdir(".") if os.path.isdir(op)]
for op in ops:
    tests = [test for test in os.listdir(op) if os.path.isdir(os.path.join(op, test))]
    for test in tests:
        with open(os.path.join(op, test, "event.log"), "r", encoding='utf8', errors='ignore') as f:
            event_log = f.read()
        sum_impact, count = 0.0, 0
        for line in event_log.split("\n"):
            if line.startswith("[benchmark] prologue"):
                # [benchmark] prologue 506.046265 kernel 0.096256 epilogue 1.012640 original 0.091968 impact 1.046625 0
                line_list = line.split(" ")
                prologue = float(line_list[2])
                if prologue > 100: continue
                # print(line_list)
                # some logs (triton flashattnv2) lack the 'impact' field; impact == kernel/original
                impact = float(line_list[10]) if len(line_list) > 10 else float(line_list[4]) / float(line_list[8])
                sum_impact += impact
                count += 1
        kernel_dir = os.path.join(op, test, "kernel")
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
                if len(used_registers) == 2:  # , f"[warning] invalid record {used_registers}, ignored"
                    # print(f"[info] probed: {used_registers[0]}, pruned: {used_registers[1]}, diff = {used_registers[0] - used_registers[1]}")
                    diffs.append(used_registers[0] - used_registers[1])
                else:
                    diffs.append((used_registers[1] - used_registers[2]) - (used_registers[0] - used_registers[2]))
            # else:
            #     # print(f"[warning] {kernel} compilation failed, ignored")
        print(os.path.join(op, test), sum_impact / count, sum(diffs) / len(diffs))
