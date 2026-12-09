# 实验结果对比（新版 neutrino 重新复现）

- 环境：A100-SXM4-80GB，CUDA 12.6，neutrino `repro-main` 分支（上游 main `4a82cd2` 加我们的修复）。
- 对比对象有三个：
  - **论文**：OSDI'25 正式版，编号按论文；
  - **上一轮**：artifact 版 neutrino 的复现，过程见 `todo.md`；
  - **本轮**：新版 neutrino 的复现。
- 做过的操作和修改见 `worklog.md`，实验进度见 `rerun.md`。

## 总览

| # | 论文图表 | 本轮结论 | 状态 |
|---|---|---|---|
| E1 | §4.6 块调度和优化 | 调度占 11.5%（论文 20%）；memset 快 35.8%，persistent 快 27.0%（论文约 28%） | 完成 |
| E2 | Fig.1 / Fig.11 DMAT | 4 张图都自动生成；形态和论文的结论一致（v2 流水线更好、shared block 有拖尾、MemEff 的 K/V 读取更分散、v1 的 I/O 更集中） | 完成 |
| E3 | Table 3 kernel 开销 | 轻量探针 33 项平均 1.037（论文 1.040），额外寄存器 3.5（论文 3.8）；dmat 平均 13.9（论文 7.12），CUTLASS/Triton 接近论文，PyTorch 小算子偏大 | 完成 |
| E4 | Fig.12 探针显存 | 加 `--filter distribution:FillFunctor` 后，8 个模型 × 4 个探针共 32 项探针显存**全部和论文一致**；原始显存 7/8 一致（mamba 是论文标注问题） | 完成 |
| E5 | Fig.13 暴露延迟 | kernel 本身只慢 1.00–1.13 倍；总暴露延迟 1.5–10.5 倍（论文同规模），大头是每次 launch 固定的 cuMemAlloc/Free 和写盘（约 1–12ms）；12 组里 11 组低于论文 NCU 值 | 完成（NCU 列无权限） |
| E6 | Fig.14 warp 调度 | exclusive 的 CDF 很陡（p99/p50 = 1.03），shared 有长尾（1.08，max/p50 = 1.10），吞吐先慢后快两阶段，和论文一致 | 完成 |

---

## E1 §4.6 块调度开销和优化

### 1. 调度开销诊断
`torch.zeros((4096,4096), fp16)` 会启动 FillFunctor kernel，共 32768 个 block，每个 block 4 个 warp。用 `-p block_sched` 记录每个 warp 的开始时钟、运行时长和 SM 编号，再算出各 SM 上 block 之间的空档。

| | Running（cycle） | Scheduling（cycle） | 调度占比 |
|---|---|---|---|
| 论文 | 680,869 | 142,674 | 17.3% |
| 上一轮 | ~542,000 | ~71,000（5 次中有 1 次 107k） | ~11.6% |
| **本轮，5 次** | 561,816 – 563,285 | 72,696 – 75,173 | **11.5% – 11.8%** |
| 本轮，换节点后 2 次 | 564,623 – 564,901 | 74,368 – 75,438 | 11.6% – 11.8% |

调度占比 = Scheduling ÷ (Running + Scheduling)。按这个公式，论文的数字是 17.3%；论文正文说"约 20%"，用的是 Sched ÷ Exec = 21%。

### 2. 优化对比（GPU kernel 时长，用 torch.profiler 测，口径和 nsys 相同；每种 500 次取中位数）

| 写法 | 论文 | 上一轮 | **本轮** | 本轮加速 |
|---|---|---|---|---|
| torch.zeros（原版） | 34,493 ns | 31,840 ns | **31,840 ns** | — |
| cuMemsetD16 | 24,630 ns（−28.6%） | 20,300 ns（−36.2%） | **20,448 ns** | **−35.8%** |
| zero_init_persistent | 24,891 ns（−27.8%） | 23,232 ns（−27.0%） | **23,232 ns** | **−27.0%** |

### 3. 补充对照：给 persistent kernel 插桩（论文没有这一项）

| kernel | block 数 | Running（cycle） | Scheduling（cycle） |
|---|---|---|---|
| FillFunctor（原版） | 32,768 | ~562,000 | ~73,000 |
| zero_init_persistent（grid 等于 SM 数） | 108 | 24,374 – 24,563 | **0** |

### 结论
- **复现成功。** "block 调度开销可观"这一现象能观察到，两种优化都有效，persistent 的加速（27.0%）和论文（27.8%）几乎一样。
- 本轮的调度占比比论文低（11.5% 对 17–21%），但 5 次结果很稳定，和上一轮也一致。这个差异可能来自硬件或驱动，论文的环境我们没有核实。
- 补充对照表明，persistent kernel 的调度开销降到了 0，可以把"变快"直接归因到"调度开销被消除"。
- 新旧版 neutrino 测出的结果一致，DSL 版 block_sched 和旧 TOML 版等价。

---

## E2 Fig.1 / Fig.11 DMAT 访存时间线

用 `-p dmat` 记录每次全局访存的地址和距离线程开始的 cycle 数。callback 先按 page 聚合，再画图：横轴是 cycle，纵轴是 page，颜色深浅表示同一时刻访问同一 page 的线程密度。
论文的图是在 RTX3080 上采集的，本机是 A100，所以**只比较形态**。

### 1. 运行概况（2026-12-05，用户执行）

| 图 | 实现 | trace | grid × block | 探针显存 / .bin | kernel 插桩后 | epilogue（写盘） | max clock |
|---|---|---|---|---|---|---|---|
| Fig.1 | FlashAttn-v2（Triton），128×64，8 warps | `Dec05_135713_23717` | 32×128 × 256 | 4.51GB | 15.7ms | 4.2s | ~1.15M |
| Fig.11a | FlashAttn-v2（Triton），64×64，4 warps | `Dec05_141031_26850` | 64×128 × 128 | 8.88GB | 24.7ms | 7.5s | ~1.33M |
| Fig.11b | FlashAttn-v1（PyTorch SDPA flash） | `Dec05_141311_27959` | 32×4×32 × 128 | 4.46GB | 13.1ms | 4.1s | ~0.95M |
| Fig.11c | Memory-Efficient Attention（SDPA efficient） | `Dec05_141412_28503` | 64×32×4 × 128 | 13.0GB | 38.1ms | 12.4s | ~2.7M |

- 4 次都是目标 attention kernel `python succeed`、`[callback] succeed`，**新版能自动出图**（上一轮 Fig.1 是手动补的）。每次唯一的 failed 是被 `-k` 排除的随机初始化 kernel（DistributionNormal）。
- 另有一次 fig10b 的运行（`Dec05_141229_27650`）误用了 `-k attn`，FlashAttn-v1 的 kernel 名是 `pytorch_flash::flash_fwd_kernel`，不含 attn，所以被过滤掉了，没有采到数据。应该用 `-k flash`。
- 和上一轮对比：4 个 trace 的大小（4.3G / 8.5G / 4.3G / 13G）以及 Fig.1、Fig.11a 的 max clock，都和上一轮一致。

### 2. 逐张对比

| 图 | 本轮观察 | 论文的解读 | 一致性 |
|---|---|---|---|
| Fig.1（v2，exclusive） | 图例里有 Q/K/V/Out/M。开头一小段只读 Q（整列深色）；随后 K、V 在整个 kernel 里被**规整地重复读取**，呈竖条纹，颜色深而均匀；Out 和 M 的写入集中在中后段，成块出现；右侧拖尾较短 | v2 的流水线好，K/V 流式复用 | 一致 |
| Fig.11a（v2，shared） | 同一算法换成小 block，K/V 的读取前段规整，后段逐渐变淡、变碎；Out 的写入分成两大段，**右侧拖尾明显变长**（约 0.95M 后还有零散访问，一直延续到 1.33M） | (a) 和 Fig.1 的差别来自 shared block，后面 E6 会定量分析拖尾 | 一致 |
| Fig.11b（v1，SDPA flash） | 只显示 "Ptr 0"（原因见下文）。顶部一段 page 只在最开始被读一次，应该是 Q；中间两大段 page 持续被访问，开头的竖条纹规整，后段渐碎；底部的输出 page 集中在后半段写入 | v1 相对 MemEff 的提升来自 I/O 效率：结构化空洞明显 | 形态一致 |
| Fig.11c（MemEff，SDPA efficient） | 同样只有 "Ptr 0"。上部的 page 区几乎连成一片，**中间夹着水平深色细线**；总时长约 2.7M cycle，是 v1 的 2.8 倍；底部的写入分成两段，右侧拖尾长 | MemEff 的访存更密集、更分散，I/O 效率低于 v1 | 一致 |

### 3. 新发现：PyTorch SDPA 的两张图没有张量图例
- 原因：`TensorTrace` 用 `sys.settrace` 只能捕获 **Python 函数调用的参数**。Triton 的 `forward(q, k, v, ...)` 是 Python 函数，所以 `tensor.trace` 记到了 q/k/v/Q/K/V 等张量，Fig.1 和 Fig.11a 的图例完整。
  `scaled_dot_product_attention` 是 C++ 算子，`tensor.trace` 是空的（0 行），callback 只能用 kernel 参数里的指针。而 v1/MemEff 的 kernel 参数是一个打包的 params 结构体，`event.log` 里只看到 1 个指针，所以所有访存都归到了 "Unknown"。
- 影响：形态分析不受影响，只是缺少 Q/K/V 的颜色区分。上一轮的图同样如此。

### 4. 开销观察
- dmat 下的总耗时是 kernel 本身的 293–479 倍（`ratio`）。大头是 epilogue：把 4–13GB 的 trace 拷回 host 再写到共享盘，用了 4–12 秒。
- 这就是论文说 dmat 只适合对单个 kernel 做离线诊断的原因（E3 会测 kernel 本身的 slowdown）。

### 结论
- **复现成功。** 4 张 DMAT 图都能自动生成，形态和论文的三条结论一致：v2 的流水线更规整，shared block 拖尾更长，MemEff 的访存比 v1 更分散、更耗时。
- 新版 neutrino 改进了：callback 自动出图。
- 局限：C++ 算子（PyTorch SDPA）拿不到张量名，图例只有 Unknown。

---

## E3 Table 3 kernel 开销和额外寄存器

`--benchmark` 模式下，每次 launch 先跑插桩版（probed），再跑去掉探针、编译配置相同的版本（pruned）。slowdown = probed ÷ pruned。
额外寄存器 = ptxas 报告的 probed − pruned。统计时跳过每个 kernel 的首次 launch（prologue > 100ms，包含 JIT 时间）。

### 1. 运行检查（2026-12-05，用户执行 `python main.py`）
- 44 个组合全部完成。目标 kernel 都 `python succeed`；所有 `failed` 都是被 `--filter distribution:copy` 排除的 kernel，**没有真正的插桩失败**。
- `tensorop_count` 这次用的是新版 `tensorop` 探针，插在 `mma.sync.aligned` 上，真正在统计 Tensor Core 指令。上一轮误用了 gmem_bytes。

### 2. 结果（slowdown / 额外寄存器）

| 负载 | block_sched | tensorop_count | gmem_bytes | dmat |
|---|---|---|---|---|
| **CUTLASS** GEMM | 0.995 / +4（论文 1.000 / +4） | 0.993 / +2（0.987 / +4） | 0.981 / +4（0.987 / +4） | 9.89 / +4（8.89 / +1） |
| Stream-K GEMM | 1.000 / +12（1.005 / +12） | 1.002 / +0（1.002 / +12） | 0.991 / +12（1.003 / +12） | 10.89 / +8（10.37 / +6） |
| Conv2D | 1.021 / +0（1.033 / +0） | 1.065 / +0（1.093 / +0） | 1.070 / +0（1.106 / +0） | 2.60 / +1（2.75 / +28 spill） |
| **Triton** Group-GEMM* | 0.990 / +0（0.980 / +8 spill） | 0.994 / +0（0.980 / +8 spill） | 0.989 / +0（0.980 / +8 spill） | 7.57 / +1（8.36 / +516 spill） |
| Flash-Attn-v2* | 1.002 / +2（1.000 / +2） | 1.015 / +1（1.026 / +2） | 1.014 / +2（1.026 / +2） | 3.49 / +1（2.94 / +1.5） |
| **PyTorch** Batch/LayerNorm | 1.061 / +4.6（1.025 / +4.6） | 1.091 / +3.1（1.095 / +3.5） | 1.090 / +4.0（1.098 / +3.3） | 10.54 / +5.4（5.44 / +4.7） |
| SoftMax | 1.002 / +5（1.000 / +4.5） | 0.997 / +2（1.001 / +3.5） | 1.001 / +4（1.001 / +3.5） | 54.85 / +7（13.16 / +8） |
| Sum | 1.105 / +6（1.065 / +4） | 1.117 / +5（1.039 / +2） | 1.109 / +4（1.039 / +2.7） | 7.19 / +6.5（4.46 / +8.7） |
| Max/AvgPool | 1.230 / +7（1.041 / +3） | 1.087 / +6（1.388 / +2） | 1.088 / +6（1.388 / +2） | 16.64 / +2（7.26 / +4） |
| Embedding | 1.003 / +6（1.007 / +6） | 1.003 / +4（1.001 / +4） | 1.005 / +4（1.000 / +2） | 17.13 / +3（9.12 / +6） |
| Gather | 1.010 / +4（0.960 / +5） | 1.055 / +2（0.996 / +2） | 1.056 / +1（0.978 / +2） | 12.37 / +2（5.57 / +6） |

括号里是论文值。*Triton 两行只统计目标 kernel（`gmm` / `_attn_fwd`），原因见下文。

### 3. 汇总

| | 论文 | 上一轮 | **本轮** |
|---|---|---|---|
| 轻量探针 33 项平均 slowdown | 1.040 | 1.065 | **1.037** |
| 轻量探针平均额外寄存器 | 3.78 | 4.38 | **3.54** |
| dmat 11 项平均 slowdown | 7.12 | 15.0 | **13.9** |

### 4. 发现

**(1) Triton 负载混入了 do_bench 清 L2 用的 kernel**
- 用 `overhead_dynamic_filtered.py` 直接统计时，attn 和 gmm 的 tensorop/gmem_bytes 是 1.22。按 kernel 名拆开（新脚本 `repro_scripts/overhead_by_kernel.py`）后发现，这里混进了一半来自 `vectorized_elementwise_kernel<FillFunctor>`。它是 Triton `do_bench` 每次计时前清 L2 cache 用的 kernel，自身 slowdown 是 1.44。
- 只看目标 kernel：attn 1.002 到 1.015，gmm 0.989 到 0.994，**和论文一致**。
- 上一轮的 1.21 / 1.22 也是同一个原因。当时以为是"tensorop_count 误用 gmem_bytes 导致两列相同"，其实两列相同的主要原因是都被 FillFunctor 主导了。
- 作者 static trace 里，这个 kernel 也被插桩了（triton_op 的 event.log 里有 FillFunctor），所以论文的 Triton 数字很可能也是按目标 kernel 统计的。

**(2) Group-GEMM 的寄存器溢出**
- 论文写 +8（spill）。本轮 gmm 在 pruned 版本里就已经用满 254 个寄存器，并且有 16 字节 spill；轻量探针的 probed 是 254 个寄存器、24 字节 spill，所以"额外寄存器"显示为 0，实际代价体现为多出的 8 字节 spill。
- dmat 的 probed 有 2232 字节 spill，论文是 +516 spill，量级不同，但都说明 dmat 在寄存器已满的 kernel 上会引起严重溢出。

**(3) PyTorch 小算子的 dmat 偏大**
- softmax 54.9 倍（论文 13.2），pool 16.6 倍（7.3），embedding 17.1 倍（9.1）。CUTLASS 和 Triton 都接近论文。
- 这些 kernel 只有几十微秒，访存指令占比高。dmat 每次访存都写 16 字节到全局内存，会和原 kernel 争带宽。A100 和 RTX3080 的访存子系统不同，这类差异会被放大。原因还没有进一步验证。

**(4) 部分 PyTorch 轻量探针偏大**
- pool/block_sched 1.23（论文 1.04）、sum 1.10–1.12（论文 1.04–1.07）。
- 按 kernel 拆开后：sum 的主 reduce kernel 是 1.02，另一个小 reduce kernel 是 1.35；pool 的两个 kernel 都在 1.2 左右。block_sched 只在 kernel 开头和结尾各插一次，开销应该很小，偏大的原因可能是 kernel 很短，两次读 clock 和一次写全局内存的固定开销占比高。

### 结论
- **复现成功。** 轻量探针平均 1.037（论文 1.040），额外寄存器 3.5（论文 3.8），几乎一致。CUTLASS 和 Triton（按目标 kernel 统计）逐项和论文接近。
- dmat 的开销比论文大（13.9 对 7.12），主要来自 PyTorch 小算子，CUTLASS 和 Triton 接近论文。
- 统计时必须按目标 kernel 区分，否则 do_bench 之类的辅助 kernel 会抬高结果。

---

## E4 Fig.12 探针显存

`--memusage` 模式：对每个 kernel 只算出探针 buffer 需要多大（grid × block 或 warp × 每单元字节数，记为 `[exec] probe-mem`），不真正运行插桩后的 kernel。每个模型取所有 kernel 中最大的那一项。
原始显存取自模型脚本打印的 `max memory:`。

### 1. 运行情况（2026-12-05，用户执行）
- 命令：在 `dynamic/` 下执行 `nohup python ../repro_scripts/max_mem_collect.py > logs/max_mem.out 2>&1 &`。
  脚本默认加 `--filter distribution:FillFunctor`，排除随机初始化（`rand_strided`）和 inductor 清 L2 用的两个辅助 kernel，口径和论文一致。
- 96 次运行全部 `exit=0`，约 50 分钟（预计 3–4 小时）。结果 4.7G，在 `max_mem/results/`。
- 插桩覆盖：8620 个 kernel 插桩成功，356 个被 `--filter` 排除，**没有插桩失败**。

### 2. 结果（`python ../repro_scripts/compare_max_mem.py max_mem/results`）

| 模型 | 原始显存（论文） | block_sched（论文） | gmem_bytes = tensorop（论文） | dmat（论文） |
|---|---|---|---|---|
| resnet-bs32 | 536MB（562MB） | 6.12MB（6.1MB） | 98MB（98MB） | 7.08GB（7.08GB） |
| sd-bs1 | 2.12GB（2.11GB） | 3.12MB（3.1MB） | 50MB（50MB） | 1.78GB（1.78GB） |
| mamba-bs32 | 5.57GB（**2.99GB**） | 5.5MB（5.5MB） | 88MB（88MB） | 2.45GB（2.45GB） |
| llama1b-bs32 | 2.57GB（2.57GB） | 224KB（224KB） | 3.5MB（3.5MB） | 759MB（759MB） |
| llama3b-bs32 | 6.29GB（6.29GB） | 384KB（384KB） | 6MB（6MB） | 1.05GB（1.05GB） |
| llama8b-bs32 | 15.3GB（15.27GB） | 512KB（512KB） | 8MB（8MB） | 1.35GB（1.35GB） |
| llama8b-bs128 | 15.5GB（15.52GB） | 2MB（2MB） | 32MB（32MB） | 2.75GB（2.75GB） |
| llama8b-bs256 | 16.1GB（16.05GB） | 4MB（4MB） | 64MB（64MB） | 5.50GB（5.50GB） |

### 3. 和上一轮对比
| | 上一轮（不过滤） | 本轮（过滤） |
|---|---|---|
| 轻量探针 | 8 个模型都是 7.63MB / 122MB（被 FillFunctor 抬高） | 32 项全部和论文一致 |
| dmat | 直接统计时 llama 系列被 DistributionNormal 抬到 3.9–5.9GB，手动排除后才一致 | 直接统计就和论文一致 |

### 结论
- **复现成功，而且是逐项一致。** 探针显存只由 grid 大小和探针的数据模型决定，是确定性的量，所以能够精确复现。
- 上一轮的差异完全来自统计口径：基准框架的辅助 kernel 被插桩并计入。加上 `--filter` 后差异消失，这也证实了作者当时没有把这两类 kernel 计入（或者它们在作者环境里插桩失败）。
- mamba 的原始显存实测 5.57GB，论文标注 2.99GB；作者 static trace 用同样方法算出的也是 5.57GB，所以这是论文作图时的标注问题，不是复现偏差。
- 论文的结论"轻量探针的显存开销比模型显存小 2 到 4 个数量级，dmat 和模型显存相当"成立。

---

## E5 Fig.13 暴露延迟

测的是"用户能感受到的总耗时"：每次 launch 的 prologue（分配并清零探针 buffer）+ kernel（插桩后）+ epilogue（拷回 trace 并写盘），除以不插桩时的原始耗时。每个组合取所有 launch 的中位数，跳过首次 launch（含 JIT）。
论文还和 NCU 对比；本机没有性能计数器权限，NCU 列跑不了，只能和论文里的 NCU 值比。

### 1. 运行情况（2026-12-09，我执行）
- 命令：在 `dynamic/exposed_latency/` 下执行 `python ../../repro_scripts/exposed_latency_neutrino.py --tracedir /tmp/nt_el --out run_tmp attn gmm gemm conv gemm4096`，3 分 10 秒。
  采集脚本新增了 `--tracedir`、`--out` 和负载参数，以及 `gemm4096` 补充负载。
- 15 个组合全部 exit=0，目标 kernel 都插桩成功；attn/gmm 的 2 个 failed 是被 `-k` 排除的初始化 kernel。
- 汇总：`python ../../repro_scripts/exposed_latency_summary.py run_tmp attn gmm conv gemm gemm4096`。
- 对照组：`run_shared`（trace 写到共享盘，跑了 gemm、conv）、`run_tmp2`（gemm 在 /tmp 上再跑一次，看波动）。

### 2. 结果（总暴露延迟 ÷ original，三列依次是 thr_sched / tensor_count / gmem_bytes）

论文值从 paper.pdf 第 13 页 Fig.13 原图的柱上标注读取（500 dpi 截图）。**论文的 GEMM 是 M/N/K=4096**，所以和本轮的 gemm4096 对比；本轮默认的 gemm 2048³ 论文里没有。

| 负载 | 本轮（/tmp） | 论文 Neutrino | 论文 NCU | 本轮 kernel ÷ original |
|---|---|---|---|---|
| attn | 1.46 / 2.99 / 2.19 | 1.39 / 2.38 / 2.56 | 2.31 / 5.69 / 4.76 | 1.00 / 1.12 / 1.11 |
| gmm | 1.75 / 1.88 / 1.81 | 1.36 / 1.38 / 1.42 | 3.47 / 13.10 / 7.97 | 1.13 / 1.12 / 1.11 |
| conv | 2.90 / 10.46 / 5.37 | 1.36 / 5.45 / 5.32 | 4.17 / 15.38 / 9.03 | 1.01 / 1.01 / 1.00 |
| gemm 4096³ | 9.11 / 6.66 / 8.41 | 1.56 / 2.97 / 2.98 | 7.34 / 15.47 / 18.22 | 1.01 / 1.01 / 1.01 |
| gemm 2048³（论文没有） | 42.5 / 16.5 / 35.7 | — | — | 1.09 / 1.07 / 1.06 |

对照组：gemm 2048³ 共享盘 17.2 / 14.6 / 16.5，/tmp 第二次 9.9 / 26.4 / 16.6；conv 共享盘 1.83 / 3.27 / 7.25。

**更正**：此前（含上一轮 todo.md）用的论文值取自 `static/exposed_latency/*.csv`，那是作者 artifact 里的数据，和论文 Fig.13 不同（例如 conv 的 NCU，csv 算出来是 7.86 / 13.02 / 19.14，论文图上是 4.17 / 15.38 / 9.03；gemm 的 csv 是 2048³ 规模）。这里已改用论文原图的数值。

### 3. 分析

**(1) kernel 本身的开销很小，和 E3 一致**
- 插桩后 kernel 只慢 1.00–1.13 倍。论文 Fig.13 的 kernel 段也很小，这部分复现成功。

**(2) 总暴露延迟被每次 launch 的固定开销主导**
- 每次 launch，hook driver 都要 `cuMemAlloc` 加 `cuMemsetD32` 分配探针 buffer，结束时 `cuMemcpyDtoH`、`fwrite` 写盘，再 `cuMemFree`（`src/cuda.c:558-660`）。
- 在本机单独测：`cuMemAlloc` 一次约 2.0ms，`cuMemFree` 约 1.4ms，和 buffer 大小几乎无关（16KB 和 64MB 一样）。论文环境的 prologue 只有 0.02–0.27ms，本轮是 0.03–2.35ms；epilogue 论文 0.08–5.5ms，本轮 0.5–11.9ms。
- 这些固定开销约 1–5ms，对 0.1ms 的 gemm 来说就是几十倍，对 3.7ms 的 attn 只是 1.5–3 倍。gemm 换成 4096³（0.6ms）后，从 16–42 倍降到 7–9 倍，印证了这一点。
- 论文 Fig.13 的 GEMM 就是 4096³；在同规模下，本轮 7–9 倍，论文 1.6–3.0 倍，差距来自 prologue/epilogue。

**(3) 结果波动大，写到 /tmp 也没有帮助**
- 同样的 gemm 配置，三次分别得到 42.5 / 17.2 / 9.9 倍（thr_sched），波动来自 prologue 和 epilogue，kernel 段很稳定。
- 本机 `/tmp` 写 8KB 的中位延迟是 0.73ms，共享盘是 0.30ms，`/tmp` 反而更慢（11-30 测的是共享盘 0.26ms、/tmp 0.05ms，节点换过）。所以把 trace 放到本地盘这个建议在这台机器上不成立。

**(4) 和 NCU 比**
- 和论文同规模的 12 组里，11 组低于论文的 NCU 值，例外是 gemm 4096³ 的 thr_sched（9.11 对 7.34）：block_sched 的 NCU 开销本身就小，而本轮的固定开销被放大。
- 论文的核心结论"Neutrino 的暴露延迟低于 NCU"基本成立。

### 结论
- **部分复现。** kernel 段的开销复现成功（1.00–1.13 倍）；总暴露延迟的绝对值比论文大，主要原因是本机 CUDA 驱动的 `cuMemAlloc`/`cuMemFree` 每次约 2ms 和写盘的延迟。这是环境因素，不是 neutrino 探针本身的开销。
- 改进方向（未实施）：hook driver 可以缓存探针 buffer 跨 launch 复用，避免每次分配和释放。

---

## E6 Fig.14 warp 调度和拖尾

对同一个 Triton FlashAttn-v2（batch 4、32 head、序列 4096、head_dim 128），比较两种配置：
- **exclusive**：BLOCK 128×128、3 stages、8 warps，每个 SM 同时只能放一个 block；
- **shared**：BLOCK 128×64、2 stages、4 warps，一个 SM 可以同时放多个 block，它们共享 SM 资源。
用 `block_sched` 采每个 warp 的完成时间，画 CDF（Fig.14A/B）；用 `program_progress`（在每条 `bra` 前记录 clock）还原 block 内循环的推进速度（Fig.14C/D）。

### 1. 运行情况（2026-12-09，我执行）
- 命令：在 `dynamic/warp_sched/` 下执行 `python main.py`（18 秒），再画图：
  `python warp_sched/fig13a.py <exclusive .bin>`、`fig13b.py <shared .bin>`、`fig13cd_raw.py <shared_acc .bin>`（在 `dynamic/` 下运行）。
- 3 个 trace 的目标 kernel 都插桩成功；每个唯一的 failed 是被 `-k attn` 排除的初始化 kernel。
- 图：`dynamic/warp_sched/fig13{a,b,c,d,d-sub}.png`（文件名沿用 artifact 的旧编号）。

### 2. 结果

| | block 数 | warp/block | p50 完成时间 | p99 | max | p99/p50 | max/p50 |
|---|---|---|---|---|---|---|---|
| exclusive | 4096 | 8 | 195,611 | 200,646 | 201,973 | 1.03 | 1.03 |
| shared | 4096 | 4 | 414,726 | 449,300 | 454,693 | 1.08 | 1.10 |

（单位是 cycle，按 block 第 0 个 warp 统计；108 个 SM，每个 SM 平均 37.9 个 block。）

- Fig.14A（exclusive）：CDF 几乎是一条竖线，0% 到 95% 都集中在 194k–198k。
- Fig.14B（shared）：CDF 明显更斜，0% 在 372k，50% 在 415k，100% 拖到 455k。完成时间更分散，有长尾。
- Fig.14C（shared 的吞吐）：每条曲线前段约 1800–1900 GFLOP/s，某个时刻跳到 2150–2300 GFLOP/s，跳变时刻在不同 block 之间从 5 万到 37 万 cycle 不等，**先慢后快两阶段**。
- Fig.14D（block 内循环的推进）：同样能看到每个 block 的循环先慢后快。原因是同一 SM 上的其他 block 结束后，剩下的 block 独占资源，速度提高。

### 3. 和论文、上一轮对比
- 论文的三个现象（exclusive 的 CDF 陡、shared 有长尾、吞吐两阶段）全部能看到。上一轮的结果是 exclusive 约 2.1–2.3e5、shared 在 4.2e5 附近有长尾，和本轮一致。
- 本轮的 `program_progress` 探针插在 `bra` 之前（修复后），采样不会因为分支跳转而丢失。13c/13d 的两阶段形态和上一轮一致。

### 结论
- **复现成功。** shared block 的拖尾效应和两阶段吞吐都能观察到。这是 block 级时间戳才能看到的现象，NCU 和 nsys 给不出。

---

## 总结

| 论文图表 | 结论 | 复现程度 |
|---|---|---|
| §4.6 块调度 | 调度开销可观；两种优化分别快 35.8% / 27.0%（论文约 28%）；persistent 插桩后调度开销降为 0 | 成功 |
| Fig.1 / Fig.11 DMAT | 4 种 attention 的访存形态和论文结论一致 | 成功（只比较形态） |
| Table 3 kernel 开销 | 轻量探针 1.037（论文 1.040）；dmat 13.9（论文 7.12） | 轻量探针成功；dmat 在 PyTorch 小算子上偏大 |
| Fig.12 探针显存 | 32 项全部一致 | 成功（逐项一致） |
| Fig.13 暴露延迟 | kernel 段 1.00–1.13 倍；总量受每次 launch 固定开销影响大 | 部分成功；NCU 列无权限 |
| Fig.14 warp 调度 | exclusive 陡、shared 拖尾、两阶段吞吐 | 成功 |

### 本轮对 neutrino（main）做的修复
详见 `worklog.md`：cp.async 的 `BYTES` 替换（gmem_bytes 在 CUTLASS/Triton 上原来插桩失败）、GPU 架构检测（470 驱动下全部插桩失败）、callback 路径与崩溃、program_progress 插入位置、构建脚本。

### 统计口径的经验
1. 每次运行都要检查 `event.log` 的 succeed/failed，并区分"被过滤"和"真失败"。插桩失败会静默回退。
2. 计时类统计要跳过首次 launch（含 JIT），还要按目标 kernel 区分，排除 do_bench、inductor 等框架的辅助 kernel（E3、E4 的差异都来自这里）。
3. 暴露延迟受驱动和磁盘的固定开销影响大，短 kernel 上会被放大，需要多跑几次看分布。
