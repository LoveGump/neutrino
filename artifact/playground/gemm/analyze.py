"""Read a smem_stat.py trace directory and summarize it per kernel.

  python analyze.py trace/<dir>            # SmemStat trace
  python analyze.py trace/<dir> --bench    # --benchmark run: summarize [benchmark] lines instead

Layout of a trace directory:
  event.log        hook log; "[probe] finish <ptr> name <kernel>" marks which kernel is being probed,
                   the launches that follow (and their result/*.bin) belong to it
  read.py          parser generated for this probe: parse(path) -> header, sections, records
  result/<t>.bin   one file per probed launch, <t> = seconds since program start
"""
import collections
import glob
import os
import re
import statistics
import sys

tdir = sys.argv[1].rstrip("/")
sys.path.insert(0, tdir)  # make this trace's read.py importable
import read  # noqa: E402

# 1. map launches to kernel names using event.log order ---------------------------------------
kernel_of_launch = []      # kernel name for each [exec]/[benchmark] launch in order
bench = collections.defaultdict(list)
current = {}               # kernel pointer -> name
last = None
for line in open(os.path.join(tdir, "event.log"), errors="ignore"):
    m = re.match(r"\[probe\] finish (\S+) name (\S+)", line)
    if m:
        current[m.group(1)] = m.group(2)
    m = re.match(r"\[exec\] funcmap-find (\S+) success", line)
    if m:
        last = current.get(m.group(1), m.group(1))
        kernel_of_launch.append(last)
    m = re.match(r"\[benchmark\] prologue \S+ kernel (\S+) epilogue \S+ original (\S+) impact (\S+)", line)
    if m:
        bench[last].append((float(m.group(1)), float(m.group(2)), float(m.group(3))))

if "--bench" in sys.argv:
    for name, rows in bench.items():
        rows = rows[1:]  # first launch includes JIT
        print(f"{name}: {len(rows)} launches, probed {statistics.mean(r[0] for r in rows):.3f} ms, "
              f"original {statistics.mean(r[1] for r in rows):.3f} ms, "
              f"impact {statistics.mean(r[2] for r in rows):.3f}x")
    sys.exit()

# 2. parse each launch's .bin ----------------------------------------------------------------
files = sorted(glob.glob(os.path.join(tdir, "result", "*.bin")), key=lambda p: float(os.path.basename(p)[:-4]))
assert len(files) == len(kernel_of_launch), (len(files), len(kernel_of_launch))
by_kernel = collections.defaultdict(list)
for path, name in zip(files, kernel_of_launch):
    by_kernel[name].append(path)

for name, paths in by_kernel.items():
    header, sections, records = read.parse(paths[-1])  # last launch: warm, no JIT
    # records["SmemStat"][block][warp] is a list of cap records; cap=1 so take [0]
    warps = [w[0] for block in records["SmemStat"] for w in block]
    print(f"== {name}  ({len(paths)} launches, showing the last)")
    print(f"   grid ({header.gridDimX},{header.gridDimY},{header.gridDimZ}) "
          f"block ({header.blockDimX},{header.blockDimY},{header.blockDimZ}) -> {len(warps)} warps")
    print(f"   first warp record: {warps[0]}")
    for field in ("gmem_ops", "smem_ops", "barriers"):
        vals = collections.Counter(getattr(w, field) for w in warps)
        print(f"   {field:9s} per warp: {dict(vals.most_common(3))}")
    el = sorted(w.elapsed for w in warps)
    print(f"   elapsed cycles per warp: min {el[0]}  p50 {el[len(el)//2]}  max {el[-1]}")
    # %clock64 is a per-SM counter, not synchronized across SMs: only compare starts within one SM
    per_sm = collections.defaultdict(list)
    for w in warps:
        per_sm[w.cuid].append(w)
    spans = sorted(max(w.start + w.elapsed for w in ws) - min(w.start for w in ws) for ws in per_sm.values())
    print(f"   busy span per SM (first warp start -> last warp end): min {spans[0]}  max {spans[-1]} cycles")
    sms = collections.Counter(w.cuid for w in warps)
    print(f"   SMs used {len(sms)}, warps per SM min {min(sms.values())} max {max(sms.values())}")
