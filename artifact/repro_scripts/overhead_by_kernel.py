"""Per-kernel breakdown of kernel_overhead results (Table 3).

Each [benchmark] line in event.log is attributed to the kernel whose funcmap
entry it hit, via the preceding "[exec] funcmap-find <ptr>" line and the
"[probe] finish <ptr> name <kernel>" line written when that kernel was JITed.
Skips the first launch of each kernel (prologue > 100ms, includes JIT).
Usage: python overhead_by_kernel.py <workload>/<probe>/trace [...]
"""
import re
import statistics as st
import sys
from collections import defaultdict

for trace in sys.argv[1:]:
    names, cur = {}, None
    impacts = defaultdict(list)
    for line in open(f"{trace}/event.log", errors="ignore"):
        if line.startswith("[probe] finish"):
            m = re.match(r"\[probe\] finish (\S+) name (\S+)", line)
            names[m.group(1)] = m.group(2)
        elif line.startswith("[exec] funcmap-find") or line.startswith("[exec] funcmap-not-find"):
            cur = line.split()[2]
        elif line.startswith("[benchmark] prologue"):
            a = line.split()
            if float(a[2]) > 100:
                continue
            impacts[names.get(cur, cur)].append(float(a[10]))
    print(trace)
    for name, v in sorted(impacts.items(), key=lambda x: -len(x[1])):
        short = name if len(name) < 60 else name[:57] + "..."
        print(f"  n={len(v):5d}  mean={st.mean(v):.4f}  median={st.median(v):.4f}  {short}")
