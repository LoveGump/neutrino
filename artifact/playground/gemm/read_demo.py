"""Walk through what read.parse() returns, then analyze one launch with it.

  python read_demo.py trace/<dir> [launch_index]   # default: last launch (by time)
"""
import collections
import glob
import os
import sys

tdir = sys.argv[1].rstrip("/")
sys.path.insert(0, tdir)
import read  # noqa: E402  (the read.py generated in this trace dir)

files = sorted(glob.glob(f"{tdir}/result/*.bin"), key=lambda p: float(os.path.basename(p)[:-4]))
path = files[int(sys.argv[2]) if len(sys.argv) > 2 else -1]
header, sections, records = read.parse(path)

# ---- 1. what parse() returns ------------------------------------------------------------
print("file:", path, os.path.getsize(path), "bytes")
print("header  :", header)       # launch config, from the 32-byte file header
print("sections:", sections)     # one per Map: record size, threads per record (32 = warp), data offset
print("records :", {k: f"{len(v)} blocks x {len(v[0])} warps x {len(v[0][0])} records" for k, v in records.items()})
blocks = records["SmemStat"]
print("records['SmemStat'][0][0][0] =", blocks[0][0][0])

# ---- 2. index -> coordinates ------------------------------------------------------------
# block i is the linear block id: i = by * gridDimX + bx ; warp j is the j-th 32 threads of the block
gx = header.gridDimX
def coord(i): return i % gx, i // gx

# ---- 3. block-level view: a block's start = its earliest warp start, end = latest warp end ----
blk = []
for i, ws in enumerate(blocks):
    w = [x[0] for x in ws]
    blk.append(dict(id=i, sm=w[0].cuid, start=min(x.start for x in w),
                    end=max(x.start + x.elapsed for x in w),
                    warp_spread=max(x.elapsed for x in w) - min(x.elapsed for x in w)))
assert all(len({x[0].cuid for x in ws}) == 1 for ws in blocks), "a block never spans SMs"

# ---- 4. per-SM scheduling: blocks on one SM, ordered by start (clock64 is per-SM) ----------
per_sm = collections.defaultdict(list)
for b in blk:
    per_sm[b["sm"]].append(b)
sm = min(per_sm)                  # look at one SM in detail
bs = sorted(per_sm[sm], key=lambda b: b["start"])
t0 = bs[0]["start"]
print(f"\nSM {sm}: {len(bs)} blocks. first 12 (start/end relative to SM's first block, cycles):")
for b in bs[:12]:
    print(f"  block {b['id']:4d} {str(coord(b['id'])):9s} start {b['start']-t0:8d} end {b['end']-t0:8d} "
          f"dur {b['end']-b['start']:6d}")

# concurrency: how many blocks are resident on this SM at once
events = sorted([(b["start"], 1) for b in bs] + [(b["end"], -1) for b in bs])
cur = peak = 0
for _, d in events:
    cur += d
    peak = max(peak, cur)
print(f"  peak resident blocks on SM {sm}: {peak}")

# waves: a new block starts when an old one ends -> gaps between consecutive starts
starts = [b["start"] - t0 for b in bs]
print(f"  blocks starting within the first 1000 cycles (first wave): {sum(s < 1000 for s in starts)}")

# ---- 5. whole-launch summaries across SMs ---------------------------------------------------
dur = sorted(b["end"] - b["start"] for b in blk)
print(f"\nblock duration (cycles): p50 {dur[len(dur)//2]}  p99 {dur[int(len(dur)*.99)]}  max {dur[-1]}")
sched = []   # gap on the same SM between a block ending and the next block starting = scheduling cost
for bl in per_sm.values():
    # after the first wave fills `peak` slots, the k-th block to end frees the slot that the
    # (peak+k)-th block to start takes: pair them in order
    ends = sorted(b["end"] for b in bl)
    starts = sorted(b["start"] for b in bl)
    for e, s in zip(ends, starts[peak:]):
        sched.append(s - e)
sched.sort()
print(f"gap from a block ending to its replacement starting on the same SM: "
      f"p50 {sched[len(sched)//2]}  p90 {sched[int(len(sched)*.9)]} cycles  (n={len(sched)})")
spread = sorted(b["warp_spread"] for b in blk)
print(f"within a block, slowest warp - fastest warp: p50 {spread[len(spread)//2]} cycles")

# blocks per SM, and which SMs got the most work
cnt = sorted(len(v) for v in per_sm.values())
print(f"blocks per SM: min {cnt[0]} max {cnt[-1]} over {len(cnt)} SMs")
