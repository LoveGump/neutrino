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
| E5 | Fig.13 暴露延迟 | — | 未开始（NCU 列无权限） |
| E6 | Fig.14 warp 调度 | — | 未开始 |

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
