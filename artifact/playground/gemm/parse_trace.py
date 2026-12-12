"""Generic parser for traces written by any Neutrino probe (built-in or custom DSL).

Command line: summarize every field of every Map, per kernel.
  python parse_trace.py trace/<dir>                    # per-launch table of field means + detail of last launch
  python parse_trace.py trace/<dir> --each             # full per-field detail for every launch
  python parse_trace.py trace/<dir> --all              # also include each kernel's first launch (has JIT)
  python parse_trace.py trace/<dir> -k tiled           # only kernels whose name contains "tiled"
  python parse_trace.py trace/<dir> --csv out.csv      # also dump the last launch's records to CSV

As a library, for your own analysis:
  from parse_trace import Trace
  t = Trace("trace/<dir>")
  for launch in t.launches:                   # in launch order
      launch.kernel, launch.kernel_ms, launch.path
  header, maps = t.load(t.launches[-1])       # maps["SmemStat"]: numpy structured array,
  a = maps["SmemStat"]                        #   shape (blocks, warps or threads per block, cap)
  a["gmem_ops"].sum(), a["elapsed"].mean()

How it works: the record layout comes from probe.toml in the trace dir (the same source read.py
is generated from, neutrino/utils/trace_reading.py), turned into a numpy dtype and read with one
np.fromfile per Map. The file layout is defined in neutrino/src/common.h (trace_header_t,
trace_section_t). This is ~100x faster than read.py, which unpacks one record at a time.
"""
import argparse
import os
import re
import sys

import numpy as np
import toml

HEADER = np.dtype([(n, "<u4") for n in ("gridDimX", "gridDimY", "gridDimZ", "blockDimX", "blockDimY",
                                         "blockDimZ", "sharedMemBytes", "numProbes")])
SECTION = np.dtype([("size", "<u4"), ("warpDiv", "<u4"), ("offset", "<u8")])
NP_TYPE = {"u64": "<u8", "u32": "<u4"}


class Launch:
    def __init__(self, index, kernel, kernel_ms, path):
        self.index, self.kernel, self.kernel_ms, self.path = index, kernel, kernel_ms, path

    def __repr__(self):
        return f"Launch({self.index}, {self.kernel}, {self.kernel_ms} ms, {os.path.basename(self.path)})"


class Trace:
    def __init__(self, tdir):
        self.dir = tdir.rstrip("/")
        probe = toml.load(os.path.join(self.dir, "probe.toml"))
        # Map order in the file = order in probe.toml; field order = order of [map.X.regs]
        self.dtypes = {}
        for name, m in probe.get("map", {}).items():
            if m.get("cap") == "dynamic":
                raise NotImplementedError(f"map {name}: dynamic cap has a different layout")
            self.dtypes[name] = np.dtype([(f, NP_TYPE[v[0]]) for f, v in m["regs"].items()])
        self.launches = self._match_launches()

    def _match_launches(self):
        """Pair result/*.bin (sorted by time) with probed launches in event.log."""
        names, rows, cur = {}, [], None
        for line in open(os.path.join(self.dir, "event.log"), errors="ignore"):
            m = re.match(r"\[probe\] finish (\S+) name (\S+)", line)
            if m:
                names[m.group(1)] = m.group(2)
            m = re.match(r"\[exec\] funcmap-find (\S+) success", line)
            if m:
                cur = names.get(m.group(1), m.group(1))
            m = re.match(r"\[exec\] prologue \S+ kernel (\S+)", line)  # written right before the .bin
            if m:
                rows.append((cur, float(m.group(1))))
        rdir = os.path.join(self.dir, "result")
        files = sorted((f for f in os.listdir(rdir) if f.endswith(".bin")), key=lambda f: float(f[:-4]))
        if len(files) != len(rows):
            raise RuntimeError(f"{len(files)} .bin files but {len(rows)} probed launches in event.log "
                               "(a --benchmark run writes no trace)")
        return [Launch(i, k, ms, os.path.join(rdir, f)) for i, ((k, ms), f) in enumerate(zip(rows, files))]

    def load(self, launch):
        path = launch.path if isinstance(launch, Launch) else launch
        header = np.fromfile(path, HEADER, count=1)[0]
        sections = np.fromfile(path, SECTION, count=int(header["numProbes"]), offset=HEADER.itemsize)
        grid = int(header["gridDimX"]) * int(header["gridDimY"]) * int(header["gridDimZ"])
        block = int(header["blockDimX"]) * int(header["blockDimY"]) * int(header["blockDimZ"])
        maps = {}
        for (name, dt), sec in zip(self.dtypes.items(), sections):
            per_block = block // int(sec["warpDiv"])      # warps (warp-level map) or threads
            cap = int(sec["size"]) // dt.itemsize          # records per warp/thread
            a = np.fromfile(path, dt, count=grid * per_block * cap, offset=int(sec["offset"]))
            maps[name] = a.reshape(grid, per_block, cap)
        return header, maps


def describe(header, maps):
    g = tuple(int(header[k]) for k in ("gridDimX", "gridDimY", "gridDimZ"))
    b = tuple(int(header[k]) for k in ("blockDimX", "blockDimY", "blockDimZ"))
    print(f"   grid {g} block {b}")
    for name, a in maps.items():
        print(f"   map {name}: {a.shape[0]} blocks x {a.shape[1]} per block x cap {a.shape[2]} "
              f"= {a.size} records of {a.dtype.itemsize} B")
        print(f"     {'field':12s} {'min':>16s} {'p50':>16s} {'mean':>18s} {'max':>16s} {'sum':>20s}  values")
        for f in a.dtype.names:
            v = a[f].ravel()
            uniq = np.unique(v[: min(v.size, 1 << 20)])
            vals = ", ".join(map(str, uniq[:4])) if uniq.size <= 4 else f"{uniq.size}+ distinct"
            # sum can overflow u64 for clock fields (e.g. start); show "-" then
            total = int(v.sum(dtype=np.uint64)) if int(v.max()) * v.size < 2**64 else "-"
            print(f"     {f:12s} {v.min():16d} {int(np.median(v)):16d} {v.mean():18.2f} {v.max():16d} "
                  f"{total:>20}  {vals}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tracedir")
    ap.add_argument("-k", "--kernel", default="", help="substring of kernel names to keep")
    ap.add_argument("--each", action="store_true", help="full per-field detail for every launch")
    ap.add_argument("--all", action="store_true", help="include each kernel's first launch (has JIT)")
    ap.add_argument("--csv", help="write the last selected launch's records (first map) to this CSV")
    args = ap.parse_args()

    t = Trace(args.tracedir)
    print(f"{t.dir}: {len(t.launches)} probed launches, maps {', '.join(f'{n}{list(d.names)}' for n, d in t.dtypes.items())}")
    kernels = list(dict.fromkeys(l.kernel for l in t.launches if args.kernel in l.kernel))
    last = None
    for k in kernels:
        ls = [l for l in t.launches if l.kernel == k]
        use = ls if args.all or len(ls) == 1 else ls[1:]
        print(f"\n== {k}: {len(ls)} launches, kernel {np.mean([l.kernel_ms for l in use]):.3f} ms mean over "
              f"{len(use)}{'' if len(use) == len(ls) else ' (first launch skipped)'}")
        # one row per launch: mean of every field of every map
        loaded = [(l, t.load(l)) for l in use]
        cols = [(n, f) for n, d in t.dtypes.items() for f in d.names]
        print(f"   {'launch':>6} {'kernel ms':>10} " + " ".join(f"{f:>14s}" for _, f in cols) + "   (field means)")
        for l, (_, maps) in loaded:
            print(f"   {l.index:>6} {l.kernel_ms:10.3f} " + " ".join(f"{maps[n][f].mean():14.6g}" for n, f in cols))
        for l, (header, maps) in loaded if args.each else loaded[-1:]:
            print(f"-- launch {l.index} ({os.path.basename(l.path)}, {l.kernel_ms:.3f} ms)")
            describe(header, maps)
            last = maps
    if args.csv and last:
        name, a = next(iter(last.items()))
        blk, sub, cap = np.indices(a.shape)
        cols = [blk.ravel(), sub.ravel(), cap.ravel()] + [a[f].ravel() for f in a.dtype.names]
        np.savetxt(args.csv, np.column_stack(cols), fmt="%d", delimiter=",", comments="",
                   header=",".join(["block", "warp_or_thread", "k", *a.dtype.names]))
        print(f"\nwrote {a.size} rows of {name} to {args.csv}")


if __name__ == "__main__":
    main()
