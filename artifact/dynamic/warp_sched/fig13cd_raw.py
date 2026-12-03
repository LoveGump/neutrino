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
from tqdm import tqdm

plt.rcParams["figure.autolayout"] = True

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

limit = 128

def parse(path: str) -> Tuple[TraceHeader, List[TraceSection], List[List[int]]]:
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
        records: List[List[int]] = []
        for i in tqdm(range(1024)):
            records.append([])
            for j in range(blockSize):
                for k in range(limit):
                    clock = struct.unpack("Q", f.read(8))[0]
                    if j == 0 and clock != 0:
                        records[i].append(clock)
        
        print(len(records), len(records[0]), records[0])
        return header, sections, records

if __name__ == "__main__":
    path = sys.argv[1]
    header, sections, records = parse(path)

    # import pickle

    # records = pickle.load(open("tmp.pkl", "rb"))

    print(len(records))

    for record in records:
        for idx in range(len(record) - 1, 0, -1):
            record[idx] -= record[idx - 1]

    for i in range(0, len(records), 128):
        print(i, len(records[i]))

    fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")

    for i in range(0, len(records), 64):
        data = np.cumsum(records[i][1:-3])
        # they do the same job in between, there's no if
        y = np.arange(len(data)) / len(data)
        plt.plot(data, y)

        # Set y-axis to percentage
    ax.set_ylabel('Percentage (%)')
    ax.set_yticks(np.linspace(0, 1, 5))
    ax.set_yticklabels(['{:,.0f}%'.format(x*100) for x in ax.get_yticks()])
    
    ax.set_xticks(np.arange(0, 450000, 100000))

    plt.savefig("warp_sched/fig13d.png", format="png")


    fig, ax = plt.subplots(figsize=(4, 4), layout="constrained")

    for i in range(0, len(records), 128):
        data = np.cumsum(records[i][1:-3])
        # they do the same job in between, there's no if
        y = np.arange(len(data)) / len(data)
        plt.plot(data, y)

        # Set y-axis to percentage
    ax.set_ylim(0.5, 1)
    ax.set_ylabel('Percentage (%)')
    ax.set_yticks(np.linspace(0.5, 1, 5))
    ax.set_yticklabels(['{:,.0f}%'.format(x*100) for x in ax.get_yticks()])
    
    ax.set_xlim(300000, 450000)
    ax.set_xticks(np.arange(300000, 450000, 100000))

    plt.savefig("warp_sched/fig13d-sub.png", format="png")
    
    fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")

    glops_total = 429496729600 * 2 / 1e9 # 4×32×2×4096×4096×128x2, only matmul part 
    glops_per_block = glops_total / len(records) # assume same gflops

    def movingaverage(interval, window_size):
        window= np.ones(int(window_size))/float(window_size)
        return np.convolve(interval, window, 'valid')

    for i in range(0, len(records), 128):
        data = np.array(records[i][1:-3])
        x = np.cumsum(data)[2:-2]
        glops_per_loop = glops_per_block / len(data)
        y = glops_per_loop / (data / (1065 * 1e6))
        y = movingaverage(y, 5)
        # they do the same job in between, there's no if
        plt.plot(x, y)

        # Set y-axis to percentage
    ax.set_ylabel('Speed (GFLOPs)')

    plt.savefig("warp_sched/fig13c.png", format="png")
    # plt.savefig("tmp3.png", format="png")
        