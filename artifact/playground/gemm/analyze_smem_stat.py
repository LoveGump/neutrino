"""Analysis tool for smem_stat.py traces of gemm_naive / gemm_tiled.

  python analyze_smem_stat.py trace/<dir> [--mnk M N K] [--launch i]

  --mnk     problem size passed to ./gemm, enables the expected-count check (TILE=16)
  --launch  index into each kernel's launches (default -1 = last; the first has JIT)

Sections per kernel:
  1. probe cost: registers of probed vs pruned (kernel/*/process.log) -> theoretical blocks per SM,
     against resident blocks measured from the trace
  2. counts per warp (+ check against the formulas for this gemm.cu)
  3. totals and rates: memory instructions per second, requested global bytes vs DRAM bandwidth
  4. per-SM load: warps, blocks and busy span per SM (cuid groups the records)
  5. block timing by wave: first wave / middle / last wave on each SM
Then a naive vs tiled comparison if both kernels are in the trace.

Uses parse_trace.Trace for loading. %clock64 is per SM, so timestamps are only compared within
one cuid. Block start = earliest warp start, end = latest warp end.
"""
import argparse
import glob
import os
import re

import numpy as np

from parse_trace import Trace

TILE = 16
# A100 (sm_80) per-SM limits
SM_THREADS, SM_BLOCKS, SM_REGS, SM_SMEM, REG_UNIT = 2048, 32, 65536, 164 * 1024, 256
DRAM_GBS = 2039  # A100-SXM4-80GB peak HBM bandwidth


def ptxas_info(tdir, kernel):
    """(probed, pruned) registers and static smem bytes, from the kernel's process.log."""
    for d in glob.glob(os.path.join(tdir, "kernel", "*")):
        info = os.path.join(d, "kernel.info")
        if os.path.exists(info) and open(info).readline().strip() == kernel:
            lines = re.findall(r"Used (\d+) registers.*?(?:(\d+) bytes smem)?, \d+ bytes cmem",
                               open(os.path.join(d, "process.log")).read())
            regs = [int(r) for r, _ in lines]  # order: probed, pruned (countd for dmat)
            smem = int(lines[0][1] or 0)
            return regs[0], regs[1], smem
    return None, None, 0


def blocks_per_sm(regs, threads, smem):
    warps = -(-threads // 32)
    regs_per_warp = -(-regs * 32 // REG_UNIT) * REG_UNIT
    limits = {"threads": SM_THREADS // threads, "blocks": SM_BLOCKS,
              "registers": SM_REGS // (warps * regs_per_warp)}
    if smem:
        limits["shared mem"] = SM_SMEM // (smem + 1024)  # 1 KB reserved per block
    lim = min(limits, key=limits.get)
    return limits[lim], lim


def expected(kernel, K):
    t = K // TILE
    if "naive" in kernel:
        return {"gmem_ops": 2 * K + 1, "smem_ops": 0, "barriers": 0}
    if "tiled" in kernel:
        return {"gmem_ops": 2 * t + 1, "smem_ops": t * (2 + 2 * TILE), "barriers": 2 * t}
    return None


def analyze(t, kernel, launch_idx, mnk):
    ls = [l for l in t.launches if l.kernel == kernel]
    l = ls[launch_idx]
    header, maps = t.load(l)
    a = maps["SmemStat"][:, :, 0]                        # (blocks, warps)
    threads = int(header["blockDimX"]) * int(header["blockDimY"]) * int(header["blockDimZ"])
    n_blk, n_warp = a.shape
    print(f"\n== {kernel}  launch {l.index} ({os.path.basename(l.path)}), kernel {l.kernel_ms:.3f} ms")
    print(f"   {n_blk} blocks x {n_warp} warps")

    # ---- 1. probe cost ------------------------------------------------------------------------
    probed, pruned, smem = ptxas_info(t.dir, kernel)
    start = a["start"].astype(np.int64)
    end = start + a["elapsed"].astype(np.int64)
    b_start, b_end, b_sm = start.min(1), end.max(1), a["cuid"][:, 0]
    sms = np.unique(b_sm)
    resident = []
    for s in sms:
        st, en = np.sort(b_start[b_sm == s]), np.sort(b_end[b_sm == s])
        # resident at time st[i] = starts so far - ends so far
        resident.append(int((np.arange(1, st.size + 1) - np.searchsorted(en, st, side="right")).max()))
    res = max(resident)
    if probed is not None:
        bp, lp = blocks_per_sm(probed, threads, smem)
        bo, lo = blocks_per_sm(pruned, threads, smem)
        print(f"1. registers: probed {probed}, original {pruned}, static smem {smem} B")
        print(f"   theoretical blocks per SM: original {bo} (limit: {lo}), probed {bp} (limit: {lp})")
        print(f"   measured resident blocks per SM: {min(resident)}-{res}"
              + ("   <- probe lowered occupancy, elapsed is inflated" if bp < bo else ""))

    # ---- 2. counts ----------------------------------------------------------------------------
    print("2. counts per warp:")
    exp = expected(kernel, mnk[2]) if mnk else None
    for f in ("gmem_ops", "smem_ops", "barriers"):
        u = np.unique(a[f])
        got = ", ".join(map(str, u[:3])) + (" ..." if u.size > 3 else "")
        chk = ""
        if exp:
            chk = "  OK" if u.size == 1 and u[0] == exp[f] else f"  MISMATCH (expected {exp[f]})"
        print(f"   {f:9s} {got}{chk}")

    # ---- 3. totals and rates ------------------------------------------------------------------
    sec = l.kernel_ms / 1e3
    g = int(a["gmem_ops"].sum(dtype=np.uint64))
    s_ = int(a["smem_ops"].sum(dtype=np.uint64))
    req = g * 32 * 4  # warp-level instruction, 32 lanes x fp32
    print("3. totals:")
    print(f"   global mem instructions {g:.3e} ({g / sec / 1e9:.1f} G/s), shared {s_:.3e} ({s_ / sec / 1e9:.1f} G/s)")
    print(f"   requested global bytes {req / 1e9:.1f} GB -> {req / sec / 1e9:.0f} GB/s "
          f"= {req / sec / 1e9 / DRAM_GBS:.1f}x DRAM peak ({DRAM_GBS} GB/s)"
          + (", so most requests hit L1/L2" if req / sec / 1e9 > DRAM_GBS else ""))
    ops = (a["gmem_ops"] + a["smem_ops"]).astype(np.float64)
    print(f"   cycles per memory instruction per warp: p50 {np.median(a['elapsed'] / ops):.1f}")

    # ---- 4. per-SM load -----------------------------------------------------------------------
    w_cnt = np.bincount(a["cuid"].ravel())[sms]
    b_cnt = np.bincount(b_sm)[sms]
    span = np.array([b_end[b_sm == s].max() - b_start[b_sm == s].min() for s in sms])
    print(f"4. per SM ({sms.size} SMs): blocks {b_cnt.min()}-{b_cnt.max()}, warps {w_cnt.min()}-{w_cnt.max()}, "
          f"busy span {span.min():.4g}-{span.max():.4g} cycles (max/min {span.max() / span.min() - 1:.2%}), "
          f"clock {span.max() / (sec * 1e6):.0f} MHz")
    worst = sms[np.argsort(span)[-3:][::-1]]
    print(f"   longest SMs: {', '.join(f'SM{s} {span[sms == s][0]:.4g}' for s in worst)}")

    # ---- 5. block timing by wave --------------------------------------------------------------
    dur = b_end - b_start
    wave = np.empty(n_blk, dtype=object)
    for s in sms:
        idx = np.where(b_sm == s)[0]
        order = idx[np.argsort(b_start[idx])]
        wave[order] = "middle"
        wave[order[:res]] = "first"
        wave[order[-res:]] = "last"
    print(f"5. block duration (cycles) by wave, {res} slots per SM:")
    for w in ("first", "middle", "last"):
        d = dur[wave == w]
        print(f"   {w:6s} wave: {d.size:6d} blocks  p10 {np.percentile(d, 10):9.0f}  p50 {np.median(d):9.0f}"
              f"  p90 {np.percentile(d, 90):9.0f}")
    wspread = start.max(1) - b_start
    print(f"   within a block: last warp starts {np.median(wspread):.0f} cycles after the first (p50), "
          f"slowest minus fastest warp elapsed {np.median(a['elapsed'].max(1) - a['elapsed'].min(1)):.0f} (p50)")
    return dict(ms=l.kernel_ms, g=g, s=s_, dur=np.median(dur), probed=probed, pruned=pruned,
                res=res, theo=blocks_per_sm(pruned, threads, smem)[0] if pruned else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tracedir")
    ap.add_argument("--mnk", type=int, nargs=3, metavar=("M", "N", "K"))
    ap.add_argument("--launch", type=int, default=-1)
    args = ap.parse_args()
    t = Trace(args.tracedir)
    if "SmemStat" not in t.dtypes:
        raise SystemExit(f"not a smem_stat trace: maps {list(t.dtypes)}")
    out = {k: analyze(t, k, args.launch, args.mnk) for k in dict.fromkeys(l.kernel for l in t.launches)}

    nv = next((v for k, v in out.items() if "naive" in k), None)
    tl = next((v for k, v in out.items() if "tiled" in k), None)
    if nv and tl:
        print("\n== naive vs tiled")
        print(f"   global mem instructions: tiled / naive = {tl['g'] / nv['g']:.4f} (1/{nv['g'] / tl['g']:.1f})")
        print(f"   block duration p50: tiled / naive = {tl['dur'] / nv['dur']:.3f}")
        print(f"   kernel time (probed): tiled / naive = {tl['ms'] / nv['ms']:.3f}")
        if tl["res"] < tl["theo"]:
            # blocks finish at rate resident/duration; scale tiled back to its unprobed occupancy
            print(f"   tiled ran with {tl['res']} resident blocks instead of {tl['theo']} "
                  f"(registers {tl['pruned']} -> {tl['probed']}); timings above are for the probed kernel,"
                  " use a block_sched trace for unprobed timing")


if __name__ == "__main__":
    main()
