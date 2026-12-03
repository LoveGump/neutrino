# Neutrino（OSDI'25）复现总结与使用分析

环境：单卡 A100-SXM4-80GB，驱动 550.54.14，CUDA 12.6 工具链，conda env `fjq_neutrino`（Python 3.11）
范围：artifact 的全部静态评估（作者 trace）和全部动态评估（本机 GPU 重新采集），并和 `paper/paper.pdf` 逐项对比
详细过程和原始数字见 `todo.md`，本文只放结论和分析。

---

## 1. 一句话结论

- **核心结论能复现**：轻量探针的 kernel 开销约 1.04–1.07 倍，暴露延迟明显低于 Nsight Compute，DMAT、warp 调度和块调度这些"别的工具看不到"的现象都能重新观察到。
- **最大的优势**：不改源码、不需要 root，就能对任意 GPU 二进制做指令级插桩。本次 NCU 因为没有性能计数器权限完全跑不起来，Neutrino 则正常工作。
- **最大的边界**：只能插桩带 PTX 的 kernel。cuBLAS 这类闭源库看不到，PyTorch 要用作者特制的 PTX 版 wheel，部署成本高。
- **最需要警惕的问题**：插桩失败时会静默回退成原始 kernel，统计结果随环境变化而且不报错；重型探针（dmat）的开销和数据量都很大。

## 2. 复现结果总览（论文编号）

| 论文图表 | 内容 | 静态（作者 trace） | 动态（本机 A100） |
|---|---|---|---|
| §4.6 | 块调度开销 + 优化 | 调度占 23%（论文 20%） | 调度占 13%；memset 加速 36%、persistent 加速 27%（论文约 28%） |
| Fig.1 / Fig.11 | DMAT 访存时间线 | 形态一致 | 4 张图形态一致 |
| Table 3 | kernel 开销 + 额外寄存器 | PyTorch 逐项一致（±0.0001） | 轻量探针平均 1.065（论文 1.04）；dmat 平均 15.0（论文 7.12） |
| Fig.12 | 探针显存 | 一致 | dmat（只算模型 kernel）8 个模型和论文逐字节一致 |
| Fig.13 | 暴露延迟 vs NCU | CUTLASS 两项完全一致 | kernel 开销 1.006–1.14；总量受共享盘 I/O 影响；NCU 列无权限没跑 |
| Fig.14 | warp 调度 / 拖尾效应 | 一致 | exclusive/shared 的 CDF 和两阶段吞吐形态一致 |

静态和论文对不上的几项（CUTLASS/Triton 的 Table 3、部分 Fig.13）都是 README 声明过"原始 trace 丢失、后来重采"的部分，不算复现失败。

---

## 3. 优势

### 3.1 不需要权限，也不需要改代码
- 这台机器的驱动设置了 `RmProfilingAdminOnly=1`，账号没有 sudo，`ncu` 直接报 `ERR_NVGPUCTRPERM`。Neutrino 走的是 `LD_PRELOAD` 劫持 `libcuda` 加 PTX 重写，完全不依赖硬件性能计数器，在同样的环境下全部实验都能跑。在共享集群上这是很实际的优势。
- 用法和 `bpftrace` 一样简单，`neutrino -p block_sched python xxx.py` 就行，用户代码一行都不用改。同一套机制覆盖了 PyTorch ATen、Triton JIT、`torch.compile` 生成的 kernel 和 CUTLASS 原生二进制。

### 3.2 能看到其他工具看不到的东西
- **DMAT**：以 cycle 为粒度展示每个张量的 page 在什么时间被访问。Fig.1 里能清楚看到 FlashAttn 对 K/V 的规整重复读取，Fig.11 里三种 attention 实现的访存形态差别很明显。NCU 只能给汇总计数，没有时间维度。
- **块调度**：`torch.zeros` 有约 13–20% 的时间花在 block 调度上。这个结论只有在 block 级时间戳下才看得出来，按它给的思路优化后确实快了 27–36%。
- **warp 级拖尾**：Fig.14 的 shared block 在约 4.2e5 cycle 处有长尾，吞吐先慢后快，本机重新采集后这些现象都能再现。这类洞察依赖 block 内的时间戳采样，NCU 和 nsys 都给不出来。

### 3.3 轻量探针的开销确实小
- 动态实测，block_sched、gmem_bytes、tensorop_count 三类轻量探针 33 项的 kernel slowdown 平均 1.065（论文 1.04），额外寄存器平均 4.4 个（论文 3.8 个）。CUTLASS 最稳定，在 0.98–1.07 之间。
- 有时插桩后反而更快：gemm 0.98，静态 trace 里约 0.91。论文 §8 和附录 K 解释为探针改变了 ptxas 的指令排布，我们的数据里也出现了。
- 显存开销：轻量探针只占几 MB 到 122MB，相对 0.5–16GB 的模型显存小 1 到 2 个数量级。

### 3.4 可编程、结果自带
- 探针是 TOML 文件，写明 snippet、数据模型、插入位置和回调，内置工具都在 `neutrino/tools/` 下，读起来不难。
- 每次运行都会生成一个完整的 trace 目录：`probe.toml`、`event.log`、每个 kernel 的 `original/pruned/probed.ptx`、`process.log` 里的 ptxas 寄存器信息，以及 `result/*.bin`。可追溯性很好。这次复现中查清的好几个问题（插桩失败、寄存器统计反了符号）都是靠翻这些中间文件定位的。
- 有 `--benchmark` 模式，会同时跑插桩版和剥掉探针的 pruned 版，用 event 计时直接给出 slowdown，评估开销很方便。

## 4. 边界与局限性

### 4.1 只能插桩"带 PTX 的 kernel"（最核心的边界）
- Neutrino 在 PTX 层面改写代码再用 ptxas 重新汇编。没有嵌 PTX 的 kernel（只有 SASS 的 cubin），就无法插桩。
- **闭源库看不到**：cuBLAS、cuDNN 都走 dark API，且不带 PTX。所以 max_mem 实验必须先用 `torch.compile(max_autotune)` 把 `nn.Linear` 换成 Triton GEMM，才能"完整"跟踪模型。也就是说，**分析的不是生产中真正跑的 kernel**。
- **PyTorch 要特制版本**：官方 wheel 只带 SASS，需要作者从源码编译、嵌入 PTX 的 `torch-2.5.0a0+git32f585d`（514MB）；CUTLASS 也要用 `-DCUTLASS_NVCC_EMBED_PTX=1` 重新编译。这对已有的生产环境几乎没法直接用。
- 硬件只支持 NVIDIA（PTX）和 AMD（GCNAsm），本次只验证了 NVIDIA。

### 4.2 没插桩的 kernel 会静默回退，统计口径不透明（准确性风险）
- 一个 kernel 没被插桩时，`event.log` 里只记一行 `[jit] python failed`，接着用原始 kernel 继续运行，不报错，也不在汇总里提示。
- 这一行有两种含义，日志里分不出来：
  - 被 `-k` / `--filter` 主动过滤掉了；
  - 探针编译确实失败了。
  要区分只能翻 `kernel/<id>/process.log`：主动过滤会写 `is not in` 或 `filtered out from`，编译失败会有 Traceback。
- 这次复现里遇到了真实的后果：
  - 作者的静态 trace 里，`FillFunctor`（inductor 清 L2 用）和 `DistributionNormal`（`rand_strided` 用）都记为 `python failed`；在我们的环境里，这两个 kernel 都插桩成功了。
  - 作者的 trace 没有保留 `kernel/` 目录，所以无法确认是作者加了过滤，还是当时编译失败。
  - 影响：Fig.12 的轻量探针最大显存从论文的 224KB–98MB 变成统一的 7.63MB / 122MB，llama 的 dmat 从 0.76GB 变成 3.9GB。
  - **同一份脚本，统计结果取决于"哪些 kernel 被插桩了"，而日志不会把这件事说清楚。**
- 建议：
  - 用的时候主动执行 `grep "python failed" event.log`，检查有多少 kernel 没被插桩；
  - 统计时用 `-k` / `--filter` 明确限定目标 kernel；
  - 保留 `kernel/` 目录，方便事后追查。

### 4.3 重型探针（dmat）开销大、数据量大
- 动态实测 dmat 的 slowdown 平均 15.0 倍（论文 7.12 倍）。PyTorch 小算子更夸张：softmax 57.6 倍、pool 24.1 倍、norm 13.1 倍。CUTLASS 和 Triton 相对接近论文（2.5–11.7 倍）。
- Fig.1 那次运行的 event.log 记录 `prologue 535ms, kernel 15.7ms, epilogue 3317ms, ratio 246`。kernel 本身慢了约 3 倍，但加上写回和落盘，总时间是原来的 246 倍。
- 磁盘：一次 attention 的 DMAT trace 有 4.3–13GB，Fig.1/10 四张图一共 30G；dmat 探针单次显存最高 7.08GB（resnet），框架辅助 kernel 能到 6.3GB。
- 结论：dmat 适合对单个 kernel 做离线诊断，不适合在线或全模型长时间开着。

### 4.4 暴露延迟受存储 I/O 影响很大
- 动态 Fig.13 中，kernel 本身只慢 1.006–1.14 倍，但总暴露延迟里大头是 epilogue（拷回 trace 并写盘）。本机共享盘 cpfs 写 8KB 中位 0.26ms，是本地 `/tmp`（0.05ms）的 5 倍。
- 结果是 gemm 的暴露延迟变成 5.8–9.7 倍（论文 1.5–2.8 倍），gmm 有一次因 I/O 抖动达到 16.7 倍（重跑后是 1.4–2.0 倍）。
- kernel 越短，固定开销占比越高：gemm 从 2048³（0.1ms）换到 4096³（0.6ms）后，暴露延迟从 5.8–9.7 倍降到 1.9–5.7 倍。
- 建议：`--tracedir` 指向本地 SSD 或 tmpfs；短 kernel 的计时类分析要特别小心。

### 4.5 首次插桩有 JIT 开销
- 每个新 kernel 第一次出现时都要走一遍 objdump、prune、probe、ptxas，单次 prologue 在 500–900ms。SD 有几百个 Triton kernel，光插桩就要几分钟。
- 作者自己的动态 `overhead.py` 漏掉了"跳过首次 launch"的过滤，sum 的 slowdown 从 1.11 被抬到 2.01。说明使用者稍不注意就会把 JIT 时间算进开销。

### 4.6 数据只能"事后"看
- 探针结果写进 GPU buffer，kernel 结束后才拷回分析，没有流式输出。
- 分析脚本（如 `block_sched.py`）是 kernel 结束后在 CPU 上跑的 Python，trace 一大就很慢。Fig.1 的 DMAT 自动分析没有触发，手动跑了 44 秒。

### 4.7 只看得到时间和地址，看不到原因
- Neutrino 能告诉你"什么时候、访问了什么"，但给不出 stall 原因、cache 命中率、带宽利用率这类硬件计数器指标。论文 Table 4（stall 原因）本身也是用 NCU 测的。两者是互补关系，Neutrino 替代不了 NCU。

## 5. 兼容性（本次实际踩到的问题）

| 问题 | 现象 | 处理 |
|---|---|---|
| 构建脚本写死了路径 | `build.py` 只在 `/usr/local/cuda/targets/*/include` 下找 `cuda.h`，conda 安装的 CUDA 找不到 | 改成也搜索 `$CUDA_HOME` 和 `$CONDA_PREFIX` |
| 驱动版本不一致 | 用户态 `libcuda.so.560.28.03`，内核模块 550.54.14 | hook 实测正常，没有影响 |
| PTX 版 torch 的依赖 | RUNPATH 写的是作者机器的路径；依赖 OpenMPI 4（`libmpi_cxx.so.40`，conda-forge 的 4.1.x 都没有）、cuDNN 9、libnuma；用 NumPy 1.x 编译 | 装 openmpi/cudnn/libnuma，从 openmpi 4.0.2 里取出 `libmpi_cxx`，激活脚本设置 `LD_LIBRARY_PATH`，numpy 降到 1.26 |
| CLI 和 notebook 对不上 | notebook 用 `neutrino -t dmat`，CLI 只有 `-p` | 改成 `-p dmat` |
| artifact 代码 bug | `common.py` 少了一个逗号；Fig.13b 单元格调用了 fig13a.py；`raw.py` 没有生成；Triton 的 `overhead.py` 是 0 字节；动态 `overhead.py` 不跳过 JIT，dmat 寄存器差算反了符号 | 逐个修复或另写脚本（`repro_scripts/`） |
| 版本锁定 | 依赖 torch 2.5.0、triton 3.1.0、CUTLASS 3.5.0 的作者 fork、Python 3.11（README 写的 3.12 不对） | 按 artifact 指定的版本安装 |
| 网络 | 作者的 R2 对象存储从集群访问不了 | 在外部 Mac 下载后上传 |

**总体评价**：Neutrino 本身（hook 驱动加 probe engine）的兼容性不错，改完头文件搜索路径后一次构建成功，和 CUDA 12.6 的驱动配合正常。主要成本在于**被测程序必须带 PTX**，以及 artifact 的配套代码比较粗糙。从零开始，环境大约花了半天。

## 6. 准确性

### 6.1 什么可以信任
- **确定性的量能做到逐字节复现**：探针显存（如 llama8b-bs128 的 dmat 是 2,950,692,864B）、寄存器数、block 数、page 数，动态结果和作者的 trace 完全一致。
- **kernel 级开销稳定**：轻量探针的 kernel slowdown 在不同轮次间波动很小，比如 exposed_latency 里 kernel/original 一直是 1.006–1.14。
- **定性现象可靠**：DMAT 形态、调度拖尾、两阶段吞吐、块调度占比这些用于诊断的结论，跨机器（RTX3080 → A100）、跨轮次都稳定。

### 6.2 什么要谨慎
- **时间类的绝对数值**：块调度占比在静态 trace 里是 23%，动态是 13%；5 次重跑中有 1 次调度开销跳到 107k cycle，其余约 71k。用时钟采样的结论要多跑几次、看分布。
- **统计口径**：上面提到的插桩失败、首次 JIT、清 L2 的辅助 kernel，都会悄悄改变"最大值"或"平均值"。论文的数是"在作者环境下哪些 kernel 恰好被插桩"的结果。
- **重型探针下的时间失真**：dmat 让 kernel 慢 3–58 倍，探针本身改变了被测的时序，所以 DMAT 的时间轴只能看相对形态，不能当成真实耗时。

## 7. 开销汇总

| 维度 | 轻量探针（block_sched/gmem_bytes/tensorop_count） | 重型探针（dmat） |
|---|---|---|
| kernel slowdown | 平均 1.065（0.98–1.22） | 平均 15.0（2.5–58） |
| 额外寄存器 | 平均 4.4 | +0 到 +8（论文中 Conv/GMM 出现过 spill） |
| 探针显存 | 几 KB 到 122MB | 0.76–7.1GB |
| 暴露延迟 | 1.5–4 倍（CUTLASS 中等规模），短 kernel 可到 10 倍 | 可达 246 倍（含落盘） |
| 磁盘 | 几 MB | 单次 4–13GB |
| 首次 JIT | 每个新 kernel 0.5–0.9s | 同左 |

对比参考：论文中 NCU 的暴露延迟是 2.3–29 倍。本次 12 组 Neutrino 测量里有 11 组低于论文对应的 NCU 值。

## 8. 使用感受和建议

**适合的场景**
- 需要看 kernel **内部的时间结构**：访存时间线、block/warp 调度、拖尾、程序进度。这是 Neutrino 独有的能力。
- 没有 profiling 权限的共享集群。
- 自己写的或开源的 kernel（Triton、CUTLASS、带 PTX 编译的 CUDA C++），想做定制化的计数或采样。

**不适合的场景**
- 线上或长时间的全模型 profiling，尤其是开 dmat 的时候。
- 需要 cuBLAS/cuDNN 真实 kernel 的分析。
- 需要硬件计数器指标（stall 原因、cache、带宽）的瓶颈分析，这种场景仍然要用 NCU，两者是互补的。

**用的时候注意**
1. 检查 `event.log` 里的 `python failed`，确认覆盖率。
2. 用 `-k` / `--filter` 明确限定目标 kernel，排除初始化和基准测试的辅助 kernel。
3. 统计时跳过首次 launch（prologue 大于 100ms 的那次）。
4. `--tracedir` 放到本地盘；dmat 只针对单个 kernel 开，并提前留好几十 GB 空间。
5. 时间类结论多跑几次、看分布。

**总评**：Neutrino 的想法很好，"在 PTX 层做 eBPF 式插桩"填补了 NCU（汇总计数）和 nsys（kernel 级时间线）之间的空白，核心论断在本次复现中都成立。工程上还偏研究原型：对 PTX 的依赖限制了它在生产栈上的使用，插桩失败静默回退和缺少覆盖率报告会影响统计结果的可信度，重型探针的 I/O 开销也比较大。

---

## 附：复现产出位置
- 过程记录和所有数字：`artifact/todo.md`
- 新写或修正的脚本：`artifact/repro_scripts/`（`op_overhead.py`、`overhead_dynamic_filtered.py`、`max_mem_collect.py`、`compare_max_mem.py`、`exposed_latency_neutrino.py`、`exposed_latency_summary.py`、`block_sched_opt.py`、`run_dynamic.sh`）
- 动态结果：`artifact/dynamic/`（DMAT 图在 `dmat/trace/*/result/*.png`，warp 调度图在 `warp_sched/fig13*.png`，显存在 `max_mem/results/`，暴露延迟在 `exposed_latency/*_dynamic.csv`）
- 未完成：Fig.13 的 NCU 列（需要管理员开放 GPU 性能计数器权限）

