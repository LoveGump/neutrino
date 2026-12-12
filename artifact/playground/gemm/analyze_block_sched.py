"""Analyze a block_sched trace directory (run with or without --no-callback).

  python analyze_block_sched.py trace/<dir>            # all launches, skip each kernel's first
  python analyze_block_sched.py trace/<dir> --all      # include the first launch (has JIT)

block_sched records one entry per warp: start (%clock64 at kernel entry), elapsed (cycles to
kernel exit), cuid (SM id). Everything below is built from read.parse() of each result/*.bin.

Notes on the numbers
- %clock64 is a per-SM counter, so starts/ends are only compared within one SM.
- A block's start = earliest warp start, end = latest warp end (all warps, the built-in
  callback uses only warp 0).
- "slots": max blocks resident on one SM at the same time. After the first wave fills them,
  the k-th block to finish on an SM frees the slot that the (slots+k)-th block to start takes;
  the gap between the two is the scheduling gap.
- Running / Scheduling reproduce the built-in callback's definition: per SM, sum of block
  durations and sum of scheduling gaps, averaged over SMs.
"""
import collections
import glob
import os
import re
import statistics
import sys

tdir = sys.argv[1].rstrip("/")
include_first = "--all" in sys.argv
sys.path.insert(0, tdir)
import read  # noqa: E402  (the read.py generated for this trace)


def pct(vals, q):
    vals = sorted(vals)
    return vals[min(len(vals) - 1, int(len(vals) * q))]


# ---- 1. event.log: which kernel each launch belongs to, and its kernel time -------------------
names, launches = {}, []          # launches: [(kernel name, kernel ms)] in launch order
for line in open(os.path.join(tdir, "event.log"), errors="ignore"):
    m = re.match(r"\[probe\] finish (\S+) name (\S+)", line)
    if m:
        names[m.group(1)] = m.group(2)
    m = re.match(r"\[exec\] funcmap-find (\S+) success", line)
    if m:
        cur = names.get(m.group(1), m.group(1))
    m = re.match(r"\[exec\] prologue \S+ kernel (\S+)", line)
    if m:
        launches.append((cur, float(m.group(1))))

files = sorted(glob.glob(os.path.join(tdir, "result", "*.bin")),
               key=lambda p: float(os.path.basename(p)[:-4]))
assert len(files) == len(launches), f"{len(files)} .bin files but {len(launches)} launches in event.log"


# ---- 2. one launch -> per-block and per-SM statistics ----------------------------------------
def analyze(path, kernel_ms):
    header, sections, records = read.parse(path)
    blocks = records["block_sched"]          # [block][warp][cap]
    per_sm = collections.defaultdict(list)   # sm -> [(start, end)]
    warp_spread = []
    for ws in blocks:
        w = [x[0] for x in ws]
        start = min(x.start for x in w)
        end = max(x.start + x.elapsed for x in w)
        per_sm[w[0].cuid].append((start, end))
        warp_spread.append(max(x.start for x in w) - start)  # how late the last warp started

    durs, gaps, slots_all, spans = [], [], [], []
    running, scheduling = [], []
    for bl in per_sm.values():
        starts = sorted(s for s, _ in bl)
        ends = sorted(e for _, e in bl)
        # resident blocks over time -> number of slots
        cur = peak = 0
        for _, d in sorted([(s, 1) for s in starts] + [(e, -1) for e in ends]):
            cur += d
            peak = max(peak, cur)
        slots_all.append(peak)
        sm_gaps = [s - e for e, s in zip(ends, starts[peak:])]
        gaps += sm_gaps
        sm_durs = [e - s for s, e in bl]
        durs += sm_durs
        spans.append(ends[-1] - starts[0])
        running.append(sum(sm_durs))
        scheduling.append(sum(sm_gaps))

    counts = [len(v) for v in per_sm.values()]
    return dict(
        grid=(header.gridDimX, header.gridDimY, header.gridDimZ),
        block=(header.blockDimX, header.blockDimY, header.blockDimZ),
        n_blocks=len(blocks), n_sms=len(per_sm),
        blocks_per_sm=(min(counts), max(counts)),
        slots=(min(slots_all), max(slots_all)),
        dur_p50=pct(durs, .5), dur_p99=pct(durs, .99),
        gap_p50=pct(gaps, .5), gap_p90=pct(gaps, .9), gap_mean=statistics.mean(gaps),
        warp_spread_p50=pct(warp_spread, .5),
        span_min=min(spans), span_max=max(spans),
        running=statistics.mean(running), scheduling=statistics.mean(scheduling),
        # cycles of the busiest SM over the kernel's wall time -> effective SM clock
        mhz=max(spans) / (kernel_ms * 1e3),
        kernel_ms=kernel_ms,
    )


# ---- 3. run over all launches, group by kernel -----------------------------------------------
by_kernel = collections.defaultdict(list)
seen = set()
for path, (name, ms) in zip(files, launches):
    first = name not in seen
    seen.add(name)
    if first and not include_first:
        continue
    print(f"parsing {os.path.basename(path)} ({name})", file=sys.stderr, flush=True)
    by_kernel[name].append(analyze(path, ms))

for name, rs in by_kernel.items():
    r0 = rs[-1]
    print(f"\n== {name}: {len(rs)} launches analyzed"
          f"{'' if include_first else ' (first launch skipped)'}")
    print(f"   grid {r0['grid']} block {r0['block']} -> {r0['n_blocks']} blocks on {r0['n_sms']} SMs, "
          f"{r0['blocks_per_sm'][0]}-{r0['blocks_per_sm'][1]} blocks per SM, "
          f"{r0['slots'][0]}-{r0['slots'][1]} resident at once")
    print(f"   {'launch':>6} {'kernel ms':>9} {'block p50':>10} {'block p99':>10} {'gap p50':>8} "
          f"{'gap p90':>8} {'Sched/(Run+Sched)':>17} {'SM imbalance':>12} {'MHz':>6}")
    for i, r in enumerate(rs):
        ratio = r["scheduling"] / (r["running"] + r["scheduling"])
        print(f"   {i:>6} {r['kernel_ms']:9.2f} {r['dur_p50']:10d} {r['dur_p99']:10d} {r['gap_p50']:8d} "
              f"{r['gap_p90']:8d} {ratio:17.3%} {r['span_max'] / r['span_min'] - 1:12.2%} {r['mhz']:6.0f}")
    mean = lambda k: statistics.mean(r[k] for r in rs)  # noqa: E731
    print(f"   mean: Running {mean('running'):.4g}  Scheduling {mean('scheduling'):.4g} cycles per SM, "
          f"gap mean {mean('gap_mean'):.0f} cycles, last warp of a block starts "
          f"{statistics.mean(r['warp_spread_p50'] for r in rs):.0f} cycles after the first (p50)")
