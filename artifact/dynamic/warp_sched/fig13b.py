import struct
import os
import sys
import numpy as np
from typing import NamedTuple, List, Tuple, Dict
import io

import sys
import numpy as np
import matplotlib.pyplot as plt
import struct
from dataclasses import dataclass
from typing import List

plt.rcParams["figure.autolayout"] = True

@dataclass
class SchedRecord:
    global_start: int
    global_end:   int
    local_start:  int
    local_end:    int
    blockIdxX:    int
    blockIdxY:    int
    blockIdxZ:    int
    smid:         int
    threadIdxX:   int
    threadIdxY:   int
    threadIdxZ:   int
    gridid:       int

def parse_sched_log(path: str):
    with open(path, "rb") as f:
        # data = f.read()
        grid_size, block_size, sched_size, host_start, host_end, M, N, K = struct.unpack("QQQQQQQQ", f.read(64))
        sched_records: List[SchedRecord] = []
        # print(f"[info] {path}: grid {grid_size} block {block_size} sched_size {sched_size} start {host_start} end {host_end}")
        # print(f"[info] FLOPS: {(2 * M * N * K / ((host_end - host_start) / 1e9)) / 1e12} M {M} N {N} K {K}")
        for i in range(sched_size // 64):
            global_start, global_end, local_start, local_end = struct.unpack("QQQQ", f.read(32))
            blockIdxX, blockIdxY, blockIdxZ, smid = struct.unpack("IIII", f.read(16))
            threadIdxX, threadIdxY, threadIdxZ, gridid = struct.unpack("IIII", f.read(16))
            sched_records.append(SchedRecord(global_start, global_end, local_start, local_end, blockIdxX, blockIdxY, blockIdxZ,
                                             smid, threadIdxX, threadIdxY, threadIdxZ, gridid))
    return grid_size, block_size, sched_records, host_start, host_end

path = sys.argv[1]

"""
So the order is:
1. Large enough block => Effect of SM Sharing
2. SM Sharing dominates => 
3. Then latency dominates => 
4. Finally the tail latency that plays important factor => 

This makes it more similar to micro-benchmarking I think
"""

class TraceHeader(NamedTuple):
    gridDimX: int
    gridDimY: int
    gridDimZ: int
    blockDimX: int
    blockDimY: int
    blockDimZ: int
    sharedMemBytes: int
    numProbes: int

class TraceSection(NamedTuple):
    size:   int
    offset: int

class SchedRecord(NamedTuple):
    gstart:  int
    elapsed: int
    smid:    int

def parse(path: str) -> Tuple[TraceHeader, List[TraceSection], List[List[SchedRecord]]]:
    with open(path, "rb") as f:
        gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes, numProbes = struct.unpack("iiiiiiii", f.read(32))
        header: TraceHeader = TraceHeader(gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes, numProbes)
        assert header.numProbes == 1
        sections: List[TraceSection] = []
        for _ in range(header.numProbes):
            size, offset = struct.unpack("QQ", f.read(16))
            sections.append(TraceSection(size, offset))
        # start reading the records
        # following part corresponds to PTX Assembly you write
        gridSize = header.gridDimX * header.gridDimY * header.gridDimZ
        blockSize = header.blockDimX * header.blockDimY * header.blockDimZ
        warpSize = blockSize // 32
        records: List[List[SchedRecord]] = []
        for i in range(gridSize):
            records.append([])
            for j in range(warpSize):
                gstart, elapsed, smid = struct.unpack("QII", f.read(16))
                records[i].append(SchedRecord(gstart, elapsed, smid))
        
        # print(len(records), len(records[0]), records[0][0], records[0][1])
        return header, sections, records

if __name__ == "__main__":
    path = sys.argv[1]
    header, sections, records = parse(path)

    elapseds: Dict[int, int] = dict()

    for block in records:
        if block[0].elapsed not in elapseds:
            elapseds[block[0].elapsed] = 1
        else:
            elapseds[block[0].elapsed] += 1
    
    avg_elapsed = 0
    numThreads = 0
    for key, value in elapseds.items():
        avg_elapsed += key * value
        numThreads += value
    
    # analyze the SM Timeline

    # raw_timelines: List[List[SchedRecord]] = []
    unique_sms = set()
    gstart, gend = 1732696698612901888000, 0 # just a very large number
    
    for block in records:
        unique_sms.add(block[0].smid)
        gstart = min(gstart, block[0].gstart)
        gend = max(gend, block[0].gstart + block[0].elapsed)

     # sharing same processor cost: 
    sm_timelines: List[List[SchedRecord]] = []
    sched_times: List[List[float]] = []
    concurrent_blocks: List[int] = []

    for i in range(len(unique_sms)):
        sm_timelines.append([])
        sched_times.append(0.0)
        concurrent_blocks.append(0)

    for current in records:
        # first check if there's someone leave
        # print(current[0].smid)
        # raw_timelines[current[0].smid].append(current[0])
        sched_out = False

        for block in sm_timelines[current[0].smid]:
            # try to find some place that can be plugged in 
            if block.gstart + block.elapsed <= current[0].gstart: # NOTE =, because there might be 
                # print(f"{current[0]} -> {block} : {current[0].gstart} > {block.gstart + block.elapsed}")
                sched_times[current[0].smid] += current[0].gstart - (block.gstart + block.elapsed)
                sm_timelines[current[0].smid].remove(block)
                sm_timelines[current[0].smid].append(current[0])
                sched_out = True
                break
                # print(f"{current[0]} added to {current[0].smid}")
        if not sched_out: # add myself to co-existed block!
            sm_timelines[current[0].smid].append(current[0]) 
            concurrent_blocks[current[0].smid] += 1

    sched_times: np.ndarray = np.array(sched_times)
    # print(gend - gstart, sched_times.mean(), sched_times.max())

    # print(avg_elapsed / numThreads, list(set(concurrent_blocks)), elapseds)

    completion_time: List[int] = []

    for block in records:
        for warp in block:
            completion_time.append(warp.elapsed)

    completion_time = np.array(completion_time)

    fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
    ax.ecdf(completion_time, label="CDF")
    
    # Set the ticks and labels

    # Plotting 25, 50, 75 percentile points
    percentiles = np.percentile(completion_time, [25, 50, 75, 95, 99])
    percentile_cdfs = [0.25, 0.50, 0.75, 0.95, 0.99]
    for i, (percentile, cdf) in enumerate(zip(percentiles, percentile_cdfs)):
        ax.plot(percentile, cdf, 'bo', label=f'{i+2}th quartile')
        ax.annotate(f'({int(percentile)}, {cdf*100}%)', (percentile, cdf), textcoords="offset points", xytext=(0,10), ha='center')

    max_time = np.max(completion_time)
    min_time = np.min(completion_time)
    ax.plot(max_time, 1, 'ro', label='Max')
    ax.annotate(f'({int(max_time)}, {1*100}%)', (max_time, 1), textcoords="offset points", xytext=(0,10), ha='center')
    ax.plot(min_time, 0, 'go', label='Min')
    ax.annotate(f'({int(min_time)}, {0*100}%)', (min_time, 0), textcoords="offset points", xytext=(0,10), ha='center')

    # Set y-axis to percentage
    ax.set_ylabel('Percentage (%)')
    ax.set_yticks(np.linspace(0, 1, 5))
    ax.set_yticklabels(['{:,.0f}%'.format(x*100) for x in ax.get_yticks()])
    
    plt.xticks((340000, 360000, 380000, 400000, 420000))
    # plt.xticks((150000, 170000, 190000, 210000, 230000))

    # ax.xaxis.set_major_locator(plt.MultipleLocator(20000))
    # Set x, y sticks
    ax.set_xlabel('Warp Completion Time (nanosecond)')
    ax.set_ylabel('Percentage (%)')
    ax.set_title(f"Kernel: {path[:-8]}", y=-1)

    # print(os.path.join("warp_sched", "fig13b.png"))
    plt.savefig(os.path.join("warp_sched", "fig13b.png"), format="png")