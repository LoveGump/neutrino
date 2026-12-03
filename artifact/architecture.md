# Neutrino（main 版）架构与用法

本文对应 `repro-main` 分支。`guide.md` 和 `commands.md` 写的是 artifact 版：探针格式是旧 TOML，日志标签是 `[jit]`，和现在的代码对不上。

## 1. 一句话

Neutrino 用 `LD_PRELOAD` 冒充 `libcuda`，在每个 kernel 第一次 launch 时取出它的 PTX，按探针定义插入代码片段，再用 ptxas 汇编成新 kernel 替换执行。kernel 跑完后，把探针 buffer 拷回 host 写成 trace，然后调用分析脚本（callback）。整个过程不改用户代码，也不需要 root 或性能计数器。

## 2. 整体流程

```
neutrino -p block_sched python raw.py
│
├─ ① cli.py（Python，父进程）
│    ├─ 编译探针：tools/block_sched.py ──language/compiler.py──▶ 探针字典
│    ├─ 生成读 trace 的代码：utils/trace_reading.py ──▶ read.py 源码
│    ├─ 把上面两样，加上过滤条件和 tracedir，放进环境变量（NEUTRINO_PROBES、NEUTRINO_READING ...）
│    └─ 设置 LD_PRELOAD=build/preload.so，LD_LIBRARY_PATH=build/，然后启动被测程序
│
├─ ② preload.c（C）：拦截 dlopen("libcuda.so")，换成 build/libcuda.so.1，也就是 hook driver
│    （cuBLAS 发起的 dlopen 不拦截，直接放给真实驱动，所以 cuBLAS 的 kernel 看不到）
│
├─ ③ cuda.c + common.h（C，hook driver）
│    ├─ init：创建 trace/<日期_pid>/，写入 probe.toml、read.py、event.log
│    ├─ cuModuleLoadData* / cuLibraryLoadData：把 kernel 二进制存进 binmap
│    ├─ cuModuleGetFunction：记下函数句柄对应的 kernel 名
│    ├─ cuLaunchKernel：核心，见第 3 节
│    └─ 其余几百个 API（自动生成在 signature.c / unmodified.c）：直接转发给真实驱动
│
└─ ④ 每个新 kernel 第一次 launch 时，fork 出子进程执行 probe/cuda.py <kernel目录> <kernel名>
     dump（cuobjdump 取 PTX）→ prune（只保留目标 entry）→ 检查 -k / --filter
     → probing（插入片段、加 buffer 参数）→ ptxas 汇编出 probed.bin、pruned.bin
     （dmat 这类 dynamic 探针还会汇编 countd.bin）→ 写 kernel.info
```

## 3. 一次 cuLaunchKernel 发生了什么（`src/cuda.c:314` 起）

1. 在 funcmap 里查这个函数。查不到就走第 2 节的 ④ 去 JIT 插桩，成功后把 probed、pruned、countd 三个函数句柄缓存起来。
   失败时，在 `event.log` 记一行 `[probe] python failed`，然后 **静默回退到原 kernel**。
2. 如果是 dynamic 探针（dmat），先跑一遍 countd kernel，统计每个线程会访存多少次，以此决定 buffer 大小。
3. 按 grid × block（或 warp）× 每单元字节数，算出探针显存（`[exec] probe-mem`），然后 `cuMemAlloc` 并清零。
   加了 `--memusage` 时到这里就停，只跑原 kernel。
4. 把 buffer 指针追加到原 kernel 参数后面，launch probed kernel，用 CUDA event 计时。
5. 加了 `--benchmark` 时：再跑一遍 pruned kernel，它和 probed 用同样的编译配置但没有探针，
   然后记一行 `[benchmark] ... impact = probed / pruned`，不保存 trace。
6. 正常模式：`cuMemcpyDtoH` 拷回数据，写成 `result/<时间>.bin`，记一行 `[exec] prologue/kernel/epilogue`，再 fork 出子进程跑 callback。

时间各段的含义：
- prologue：分配显存等准备工作，首次 launch 还包含 JIT，约 0.5 到 0.9 秒；
- kernel：插桩后 kernel 本身的耗时；
- epilogue：拷回数据加写盘。

## 4. 探针怎么写（DSL，以 `tools/block_sched.py` 为例）

```python
@Map(level="warp", type="array", size=16, cap=1)   # 每个 warp 存 1 条 16 字节的记录
class block_sched:
    start: nl.u64; elapsed: nl.u32; cuid: nl.u32   # 字段类型只能是 u64 / u32，u32 的个数必须是偶数

start: nl.u64 = 0                                  # 多个探针共享的寄存器

@probe(pos="kernel", level="warp", before=True)    # 插在 kernel 开头
def thread_start(): start = nl.clock()

@probe(pos="kernel", level="warp")                 # 默认 after，kernel 结尾会转成插在每条 ret 之前
def thread_end():
    elapsed = nl.clock() - start
    block_sched.save(start, elapsed, nl.cuid())
```
- `pos` 可以是 `kernel`，也可以是 PTX 指令名的子串，多个用 `:` 分隔，例如 `ld.global:st.global`、`mma.sync.aligned`、`bra`。
- 可以引用被插桩那条指令的信息：`nl.addr`（访存地址）、`nl.bytes`（访存字节数）、`nl.out/in1/in2/in3`（操作数）。
- 内置函数：`nl.clock()`（SM 本地时钟）、`nl.time()`（全局纳秒计时）、`nl.cuid()`（SM 编号）、`Map.save(...)`。
- 编译结果就是 trace 目录里的 `probe.toml`。想看 DSL 被翻译成了什么 PTX，打开它即可。

## 5. 源码地图

| 模块 | 文件 | 行数 | 职责 |
|---|---|---|---|
| CLI | `neutrino/cli.py` | 176 | 解析参数、编译探针、设置环境变量、启动程序 |
| DSL | `neutrino/language/{frontend,compiler,ptx,gcn}.py` | ~390 | Python 源码 → IR → PTX / GCN 片段 |
| 探针格式 | `neutrino/common.py` | 67 | Probe / Map 数据结构，TOML 的读和写 |
| 插桩引擎 | `neutrino/probe/cuda.py`（AMD 用 `hip.py`） | 789 | PTX 解析和改写、ptxas 汇编 |
| 拦截层 | `neutrino/src/preload.c` | 121 | 拦截 dlopen |
| hook driver | `neutrino/src/cuda.c`、`common.h` | ~1400 | 拦截驱动 API，JIT 调度，分配 buffer，计时，写 trace，调 callback |
| 转发代码生成 | `neutrino/src/parse.py` | 310 | 从 `cuda.h` 加 `libcuda.so` 生成转发函数，构建时运行 |
| 构建 | `neutrino/build.py`、`setup.py` | — | 编译 `build/libcuda.so.1`、`preload.so`，写 `config.toml` |
| 内置工具 | `neutrino/tools/*.py` | — | 探针，以及配套的 `*_callback.py` / `*_analysis.py` |
| 辅助 | `neutrino/utils/tensortrace.py` | 79 | `with TensorTrace()` 记录 Python 层的张量信息，DMAT 图例要用 |

## 6. CLI 速查

| 选项 | 作用 |
|---|---|
| `-p <名字或路径>` | 内置工具名（`block_sched`、`gmem_bytes`、`tensorop`、`dmat`、`program_progress`），或者 `.py`（DSL）/ `.toml`（新格式）的路径 |
| `-k a:b` / `--filter a:b` | 只插桩名字含 a 或 b 的 kernel / 不插桩名字含 a 或 b 的 kernel |
| `--tracedir` | trace 的上级目录，默认 `./trace` |
| `--benchmark` | 测 probed 和 pruned 的 slowdown，不保存 trace |
| `--memusage` | 只统计探针显存，不跑插桩 kernel |
| `--callback x.py` / `--no-callback` | 指定或关闭分析脚本 |

## 7. 一个 trace 目录里有什么，怎么检查

```
<tracedir>/<Mon DD_HHMMSS_pid>/
├── probe.toml   编译后的探针          ├── read.py    自动生成的 trace 读取代码
├── event.log    驱动层事件流水         ├── result/*.bin  原始 trace（callback 的产物也在这里）
└── kernel/<序号>_<sha1>/  original/pruned/probed(.ptx/.bin)、process.log（ptxas 寄存器数）、kernel.info
```
每次运行后必须检查这几项：
```bash
E=<trace>/event.log
grep -c "python succeed" $E; grep -c "python failed" $E       # 插桩覆盖率
grep -h -m1 -E "is not in|filtered out|Error" <trace>/kernel/*/process.log   # failed 的原因：被过滤，还是出错
grep "probe-mem\|prologue\|benchmark\] prologue\|callback\]" $E | head   # 显存、耗时、callback 是否成功
```

## 8. 已知的坑（复现时务必注意）

- **插桩失败会静默回退**：统计前一定先看 succeed / failed，再到 `process.log` 里分清是被过滤还是出错。
- **首次 launch 含 JIT**：算 slowdown 或延迟时要跳过 prologue 大于 100ms 的那次。
- **只能插桩带 PTX 的 kernel**：所以要用特制的 PTX 版 torch，CUTLASS 要加 `EMBED_PTX` 编译；cuBLAS / cuDNN 看不到。
- **trace 和 epilogue 受磁盘影响**：共享盘 cpfs 比本地 `/tmp` 慢约 5 倍。dmat 的 trace 单次能到 4–13GB。
- **框架的辅助 kernel 也会被插桩**：比如 inductor 清 L2 的 FillFunctor、随机初始化用的 Distribution，会影响"最大值"这类统计，必要时用 `--filter` 排除。
- **新旧版差异**：main 版的探针都用 u64 寄存器，dmat 每次访存多一次减法，所以寄存器数和开销会和论文有小差别。
