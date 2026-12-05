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
| E3 | Table 3 kernel 开销 | — | 未开始 |
| E4 | Fig.12 探针显存 | — | 未开始 |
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
