# Neutrino 使用示例：GEMM

本例用一个自己写的 GEMM 算子，走一遍 Neutrino 的完整流程：编译、插桩、读 trace、分析。

## 1. 被测算子

`gemm.cu` 里有两个 fp32 GEMM kernel，计算 C = A × B，矩阵按行优先存储。

`gemm_naive`：每个线程直接从全局内存读 A 和 B。

```c++
__global__ void gemm_naive(const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    float acc = 0.f;
    for (int k = 0; k < K; ++k)
        acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
}
```

`gemm_tiled`：按 16×16 分块，每个 block 先把 A、B 的分块读进 shared memory，用 `__syncthreads` 同步后再计算。

```c++
__global__ void gemm_tiled(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    float acc = 0.f;
    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int ak = t * TILE + tx, bk = t * TILE + ty;
        As[ty][tx] = (row < M && ak < K) ? A[row * K + ak] : 0.f;
        Bs[ty][tx] = (bk < K && col < N) ? B[bk * N + col] : 0.f;
        __syncthreads();
        for (int k = 0; k < TILE; ++k)
            acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}
```

## 2. 编译：必须嵌入 PTX

```bash
nvcc -O3 -gencode arch=compute_80,code=[sm_80,compute_80] gemm.cu -o gemm
```

- `arch=compute_80`：PTX 按哪个虚拟架构生成，这里是 A100 所属的 Ampere。
- `code=[...]`：可执行文件里放什么。`sm_80` 是 A100 直接运行的机器码（SASS），`compute_80` 是 PTX 文本。

Neutrino 是在 PTX 上插桩的，所以必须带上 `compute_80`。如果只写 `code=sm_80`，Neutrino 拿不到 PTX，会静默运行原始 kernel。

用 `cuobjdump` 确认 PTX 已经嵌入：

```bash
$ cuobjdump -lptx ./gemm
PTX file    1: gemm.1.sm_80.ptx
```

## 3. 不插桩，先测原始耗时

参数依次为：要跑的 kernel（`naive`、`tiled` 或 `both`）、M、N、K、launch 次数。

```bash
$ ./gemm both 8192 8192 8192 10
naive  M=8192 N=8192 K=8192  avg 452.867 ms  2427.9 GFLOP/s
naive  check: max abs err 3.50e-05 OK
tiled  M=8192 N=8192 K=8192  avg 233.062 ms  4717.7 GFLOP/s
tiled  check: max abs err 3.50e-05 OK
```

tiled 比 naive 快约 1.9 倍。

## 4. 使用内置探针 block_sched

block_sched 为每个 warp 记录开始时钟、执行周期和所在的 SM，用来分析 block 调度。

```bash
$ neutrino -p block_sched --tracedir ./trace ./gemm both 8192 8192 8192 10
[info] trace in ./trace/Dec09_140713_71147
No.block:262144 Running:4653811969 Scheduling:45231120(cycle)
No.block:262144 Running:4641297637 Scheduling:61931098(cycle)
...（共 10 行）
naive  M=8192 N=8192 K=8192  avg 5357.367 ms  205.2 GFLOP/s
naive  check: max abs err 3.50e-05 OK
No.block:262144 Running:2608825564 Scheduling:959293(cycle)
No.block:262144 Running:2608044881 Scheduling:959504(cycle)
...（共 10 行）
tiled  M=8192 N=8192 K=8192  avg 5185.808 ms  212.0 GFLOP/s
tiled  check: max abs err 3.50e-05 OK
```

每行 `No.block ...` 是一次 launch 结束后 callback（`block_sched_callback.py`）打印的统计结果。

程序打印的耗时从约 450 ms 涨到了 5 秒多，但这不是 kernel 变慢了。每次 launch 结束后，Neutrino 都会同步运行一次 callback，等它解析完 trace 才返回程序，这几秒就耗在这里。加上 `--no-callback` 关掉 callback，耗时就恢复正常：

```bash
$ neutrino -p block_sched --no-callback --tracedir ./trace ./gemm both 8192 8192 8192 10
[info] trace in ./trace/Dec09_141344_78453
naive  M=8192 N=8192 K=8192  avg 451.864 ms  2433.3 GFLOP/s
naive  check: max abs err 3.50e-05 OK
tiled  M=8192 N=8192 K=8192  avg 258.330 ms  4256.2 GFLOP/s
tiled  check: max abs err 3.50e-05 OK
```

关掉 callback 后 trace 照常保存，可以事后再分析。

## 5. 读 trace

每次运行生成一个 trace 目录，每次 launch 在 `result/` 下产生一个 `.bin` 文件。同一目录下的 `read.py` 是 Neutrino 根据探针的 Map 定义自动生成的解析器，调用 `read.parse(<.bin 路径>)` 返回三个值：

| 返回值 | 内容 |
|---|---|
| `header` | 这次 launch 的配置：gridDim、blockDim、Map 的个数 |
| `sections` | 每个 Map 的数据格式和位置：每条记录的字节数、几个线程共用一条记录、数据在文件中的偏移 |
| `records` | 解码好的探针数据，`records["Map名"][block][warp][k]` |

`records` 里每条记录的字段，就是探针里 `@Map` 声明的字段。block_sched 的定义如下：

```python
from neutrino import probe, Map
import neutrino.language as nl

CALLBACK = "block_sched_callback.py"  # 每次 launch 后自动运行的分析脚本

# Map：每个 warp 写一条 16 字节的记录
@Map(level="warp", type="array", size=16, cap=1)
class block_sched:
    start: nl.u64     # warp 开始时的时钟
    elapsed: nl.u32   # warp 执行了多少周期
    cuid: nl.u32      # 所在 SM 的编号

# 探针之间共享的寄存器
start: nl.u64 = 0
elapsed: nl.u64 = 0

# kernel 开始时：记录时钟
@probe(pos="kernel", level="warp", before=True)
def thread_start():
    start = nl.clock()

# kernel 结束时：算出执行周期，连同 SM 编号写入 Map
@probe(pos="kernel", level="warp")
def thread_end():
    elapsed = nl.clock() - start
    block_sched.save(start, elapsed, nl.cuid())
```

有了每个 warp 的 `start`、`elapsed`、`cuid`，就能按 SM 分组，统计每个 SM 上同时驻留的 block 数、block 之间的调度间隔、负载是否均衡等。用 `analyze_block_sched.py` 分析关掉 callback 的那次 trace：

```bash
python analyze_block_sched.py trace/Dec09_141344_78453
```

结果如下：

![image-20261209143318892](/Users/gump/Library/Application Support/typora-user-images/image-20261209143318892.png)

分析方法：每个 block 的开始时间取其中最早的 warp，结束时间取最晚的 warp。`clock64` 是每个 SM 各自的计数器，所以只在同一个 SM 内比较时间。每个 kernel 跳过第 1 次 launch，因为它包含 JIT 时间。

输出各列的含义：

| 列 | 含义 |
|---|---|
| kernel ms | event.log 里插桩后 kernel 的耗时 |
| block p50 / p99 | 单个 block 的执行周期，取中位数和第 99 百分位 |
| gap p50 / p90 | 同一个 SM 上，一个 block 结束到新 block 补上它的位置之间的间隔，即调度开销 |
| Sched/(Run+Sched) | 调度开销占比 |
| SM imbalance | 最忙的 SM 比最闲的 SM 多忙多久 |
| MHz | 用周期数和 kernel 时间反推的 SM 频率 |

结果汇总（9 次 launch）：

| | naive | tiled |
|---|---|---|
| kernel 时间 | 423–424 ms | 232.5 ms |
| 每个 SM 分到的 block 数 | 2362–2475 | 2425–2430 |
| 每个 SM 同时驻留的 block 数 | 8 | 8 |
| block 耗时 p50（周期） | 1.96M | 1.08M |
| 调度间隔 p50 / p90（周期） | 396 / 483 | 384 / 432 |
| 调度开销占比 | 0.021% | 0.036% |
| SM 负载差 | 0.11–0.15% | 0.06–0.09% |
| SM 频率 | 1410 MHz | 1407–1410 MHz |

从结果可以看出：

- **结果稳定**：每个 kernel 的 9 次 launch 各项几乎一样，频率一直是 A100 的最高频率 1410 MHz，没有降频。
- **两个 kernel 都是每个 SM 驻留 8 个 block**：每个 block 256 个线程，8 × 256 = 2048，正好是一个 SM 的线程上限。block_sched 探针没有增加寄存器，不影响 occupancy。
- **调度开销和 kernel 无关**：两个 kernel 每次换 block 都约 390 周期，这是硬件调度器的固定成本。
- **调度开销占比取决于 block 有多长**：这里每个 block 要跑 100 万到 200 万周期，约 390 周期的调度开销只占 0.02–0.04%，可以忽略。PyTorch 小 kernel 的 block 只有几千周期，同样的开销能占到 10% 以上，这正是论文中 block 调度分析的结论。
- **block 是动态分配的**：naive 的 block 耗时差别较大，各个 SM 分到的 block 数相差 4.7%，但各 SM 的忙碌时长只差约 0.1%。跑得快的 SM 先空出位置，就会多领 block。
- **tiled 快的原因在 block 内部**：两者的调度和负载均衡没有差别。tiled 的 block 耗时只有 naive 的 55%，和 kernel 时间之比 232/423 一致，加速完全来自 block 本身执行得更快。

注意：内置 callback 打印的 Scheduling，naive 是 3.8e7–2.2e8，比这里的 9.9e5 大得多。原因是 callback 按 block 编号而不是按时间顺序配对，而且只看第 0 个 warp。naive 的 block 耗时参差不齐，配错的情况很多，结果就被放大了。tiled 的 block 耗时很整齐，callback 的结果（9.6e5）和这里基本一致。所以调度开销以 `analyze_block_sched.py` 的结果为准。

## 6. 使用自定义探针

论文只给了几种内置探针，其实可以用 Python DSL 自己写。`pos` 可以是任意 PTX 指令名，探针会插在每条匹配的指令之后。下面的 `smem_stat.py` 统计每个 warp 执行了多少条全局访存、shared 访存和 barrier 指令：

```python
from neutrino import probe, Map
import neutrino.language as nl

# 注意：字段要先写 u64 再写 u32，记录大小要是 16 字节的倍数
@Map(level="warp", type="array", size=32, cap=1)
class SmemStat:
    start: nl.u64
    elapsed: nl.u64
    gmem_ops: nl.u32
    smem_ops: nl.u32
    barriers: nl.u32
    cuid: nl.u32

gmem_ops: nl.u64 = 0
smem_ops: nl.u64 = 0
barriers: nl.u64 = 0
start: nl.u64 = 0
elapsed: nl.u64 = 0

@probe(level="warp", pos="kernel", before=True)
def init():
    gmem_ops = 0
    smem_ops = 0
    barriers = 0
    start = nl.clock()

@probe(level="warp", pos="ld.global:st.global")   # 每条全局 load/store 之后
def on_gmem():
    gmem_ops += 1

@probe(level="warp", pos="ld.shared:st.shared")   # 每条 shared load/store 之后
def on_smem():
    smem_ops += 1

@probe(level="warp", pos="bar.sync")              # 每次 __syncthreads 之后
def on_bar():
    barriers += 1

@probe(level="warp", pos="kernel")
def fini():
    elapsed = nl.clock() - start
    SmemStat.save(start, elapsed, gmem_ops, smem_ops, barriers, nl.cuid())
```

运行：

```bash
$ neutrino -p ./smem_stat.py --tracedir ./trace ./gemm both 8192 8192 8192 10
[info] trace in ./trace/Dec09_143613_98737
naive  M=8192 N=8192 K=8192  avg 466.137 ms  2358.8 GFLOP/s
naive  check: max abs err 3.50e-05 OK
tiled  M=8192 N=8192 K=8192  avg 394.544 ms  2786.8 GFLOP/s
tiled  check: max abs err 3.50e-05 OK
```

## 7. 分析自定义探针的结果
分析分两步：先用通用解析器 `parse_trace.py` 看每个字段的整体情况，再用专门的 `analyze_smem_stat.py` 做针对这个探针的分析。

### 7.1 通用解析：parse_trace.py

`parse_trace.py` 从 trace 目录里的 `probe.toml` 读出 Map 的字段定义，用 numpy 一次读完整个 `.bin`，所以任何探针的 trace 都能解析，不用改代码。20 个文件约 2 秒读完，比 `read.py` 逐条解析快得多。

```bash
python parse_trace.py trace/Dec09_143613_98737
```

![image-20261209144615827](/Users/gump/Library/Application Support/typora-user-images/image-20261209144615827.png)

输出分两部分：
- **逐次 launch 表**：每行一次 launch，各列是这次 launch 全部 warp 记录的平均值。
- **最后一次 launch 的明细**：每个字段的 min、p50、mean、max、sum。`values` 列在取值不超过 4 种时直接列出，否则显示有多少种。

结果解读：

- **每次 launch 都很稳定**：naive 9 次的 kernel 时间都在 428.9–429.1 ms，tiled 都是 354.3 ms。计数每次完全相同，elapsed 的波动小于 0.03%。所以分析一次 launch 就能代表整个 kernel。
- **计数和理论值完全一致**（K = 8192，TILE = 16）：

  | 每个 warp | naive | tiled | 理论值 |
  |---|---|---|---|
  | gmem_ops | 16385 | 1025 | naive 2K+1；tiled (K/16)×2+1 |
  | smem_ops | 0 | 17408 | tiled (K/16)×34 |
  | barriers | 0 | 1024 | tiled (K/16)×2 |

  min 和 max 相等，说明 2097152 个 warp 的计数全都一样。tiled 把全局访存指令减少到 naive 的 1/16，换来了数量相当的 shared 访存。
- **有些字段的统计量没有意义**：`start` 是时间戳，它的 mean 没有意义，sum 会溢出，所以显示为 `-`。`cuid` 是 SM 编号，只有 `min 0`、`max 107`、`108+ distinct` 有用，说明 108 个 SM 都用上了，mean 和 sum 没有意义。通用解析器不知道字段的含义，这类字段要靠专门的分析来解读。

### 7.2 专门分析：analyze_smem_stat.py

`analyze_smem_stat.py` 知道每个字段的含义，可以把它们组合起来回答具体问题。`--mnk` 给出运行时的规模，用来按公式核对计数：

```bash
python analyze_smem_stat.py trace/Dec09_143613_98737 --mnk 8192 8192 8192
```

它分 5 个部分，每部分回答一个问题：

![image-20261209145701981](/Users/gump/Library/Application Support/typora-user-images/image-20261209145701981.png)

运行结果：

![image-20261209145349394](/Users/gump/Library/Application Support/typora-user-images/image-20261209145349394.png)

结果汇总：

| | naive | tiled |
|---|---|---|
| 寄存器（插桩后 / 原始） | 32 / 32 | **36 / 32** |
| 每个 SM 的理论 block 数（原始 → 插桩后） | 8 → 8，受线程数限制 | 8 → **6**，受寄存器限制 |
| 实测每个 SM 同时驻留的 block 数 | 8 | **6** |
| 全局访存指令总数 | 3.44e10 | 2.15e9（naive 的 1/16） |
| 请求的全局数据速率 | 10249 GB/s（DRAM 峰值的 5.0 倍） | 777 GB/s（DRAM 峰值的 0.4 倍） |
| 平均每条访存指令的周期 | 121 | 67 |
| SM 忙碌时长差 | 0.11% | 0.09% |
| block 耗时 p50：第一波 / 中间 / 最后一波（周期） | 1.71M / 1.99M / 1.90M | 0.98M / 1.23M / 1.22M |
| block 内 warp 开始时间差 / elapsed 差（p50） | 1093 / 1261 周期 | 31 / 44 周期 |

结果解读：

1. **探针改变了 tiled 的 occupancy**。插桩后 tiled 每个 warp 多用了 4 个寄存器（探针的计数器和时钟状态）。按 A100 每个 SM 65536 个寄存器计算，一个 SM 只能放下 6 个 block，trace 实测也是 6 个。naive 的寄存器数没变，仍是 8 个。所以插桩后 tiled 慢了约 52%（354 ms 对 232.5 ms），naive 只慢了约 1%。
2. **计数可以直接用，tiled 的时间数据偏大**。occupancy 只影响时间，不影响计数。比较两个 kernel 的耗时要用第 5 节 block_sched 的结果。block_sched 没有增加寄存器，在那里 tiled 的 block 耗时是 1.08M 周期，这里是 1.23M。
3. **naive 对缓存的压力很大**。naive 每秒请求的全局数据是 DRAM 峰值的 5 倍，说明大部分请求在 L1/L2 里命中了：同一行的线程读的是同一个 A 元素，相邻 block 也会重复读 B。tiled 先把数据搬进 shared memory 再反复使用，全局请求只有峰值的 0.4 倍。这里算的是请求量，不是实际的 DRAM 流量，实际流量要用 NCU 测。
4. **负载很均匀**。两个 kernel 各 SM 的忙碌时长都只差约 0.1%。
5. **tiled 的 block 内部非常整齐**。每轮的 `__syncthreads` 都会把 8 个 warp 对齐一次，所以 warp 之间只差几十个周期。naive 没有同步，各个 warp 等全局内存的时间不同，差了上千个周期。
6. **第一波的 block 更快**。两个 kernel 第一波 block 的耗时都明显低于中间的 block。一个可能的解释是：刚开始时各个 block 的进度一致，访问的数据重叠多，缓存命中率高。这个解释还没有验证。

### 7.3 小结

- 用 Neutrino 测自己的算子，流程是：编译时带上 PTX → 用内置或自定义探针运行 → 用 `read.py` 或 `parse_trace.py` 读 trace → 写专门的脚本分析。
- 这个例子用探针计数定量说明了 tiled 为什么快：全局访存指令减少到 1/16，block 本身执行得更快。调度和负载均衡方面两者没有差别。
- 看探针的时间数据之前，先检查寄存器数和 occupancy 有没有变化。计数类数据不受影响，时间类数据可能会偏大。
