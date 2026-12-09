# 新版 neutrino（main）重新复现：实验清单与进度

- 代码：`repro-main` 分支（上游 main `4a82cd2` + 我们的修复），推送情况见 `worklog.md`
- 环境：A100-SXM4-80GB，conda env `fjq_neutrino`（已安装 repro-main 版 neutrino）
- 规则：按顺序一项一项做。每项开跑前确认命令，跑完汇报并暂停，等用户决定下一步。GPU 任务串行执行。
- 相关文档：实验结果对比见 `results.md`，操作和代码修改记录见 `worklog.md`，架构和用法见 `architecture.md`。
- 状态：`[ ]` 未开始，`[~]` 进行中，`[x]` 完成，`[!]` 受阻，`[-]` 跳过

## 总表

| # | 实验（论文编号） | 测什么 | 探针 | 运行次数 | 预计耗时 | 预计磁盘 | 状态 |
|---|---|---|---|---|---|---|---|
| E1 | §4.6 块调度 + 优化 | `torch.zeros` 的调度开销；memset / persistent 两种优化 | block_sched | 5 次 + 1 次优化对比 | ~2 分钟 | ~10MB | [x] |
| E2 | Fig.1 / Fig.11 DMAT | 4 种 attention 的访存时间线 | dmat | 4 次 | ~5 分钟 | ~30GB 峰值（出图后删 .bin） | [x] |
| E3 | Table 3 kernel 开销 | 11 个负载 × 4 个探针的 slowdown 和额外寄存器 | 4 种 | 44 次 | ~15–30 分钟 | ~2GB | [x] |
| E4 | Fig.12 探针显存 | 8 个模型配置 × 4 个探针的探针显存 | 4 种（`--memusage`） | 96 次 | ~3–4 小时（实测 50 分钟） | ~5GB | [x] |
| E5 | Fig.13 暴露延迟 | 4 个负载 × 3 个探针的端到端延迟 | 3 种轻量 | 12 次 + 补充 | ~5 分钟 | ~1GB | [x] |
| E6 | Fig.14 warp 调度 | exclusive / shared block 的 warp 时间线和程序进度 | block_sched、program_progress | 3 次 | ~1 分钟 | ~0.6GB | [x] |
| — | Fig.13 NCU 对照列 | Nsight Compute 的暴露延迟 | — | — | — | — | [!] 无性能计数器权限 |

磁盘：开始前剩余 98G。E2 和 E4 最占空间，E2 跑完出图后删掉 `.bin`（删之前先确认）。

## 每项的对比基准

| # | 论文值 | 上一轮（artifact 版 neutrino）| 本轮要特别关注 |
|---|---|---|---|
| E1 | Exec 680869 / Sched 142674 cycle，调度占比 17.3%（正文写约 20%，按 Sched/Exec 算）；两种优化约快 28% | 542k / 71k（约 11.6%）；memset 快 36%，persistent 快 27% | 新版测出的数是否和旧版一致 |
| E2 | 形态（RTX3080 上采集） | 4 张图形态一致 | 新版 callback 能否自动出图、图例是否带张量名 |
| E3 | 轻量探针平均 1.04，dmat 平均 7.12 | 轻量 1.065，dmat 15.0；当时的 tensorop_count 实际测的是 gmem_bytes | 这次 tensorop 真的统计 mma；新版 DSL 的寄存器数 |
| E4 | 各模型的柱上标注 | dmat 只算模型 kernel 时一致；轻量探针被清 L2 的 FillFunctor 抬到 7.63MB / 122MB | 是否加 `--filter` 按论文口径统计（开跑前决定） |
| E5 | Neutrino 1.05–4.6 倍，NCU 2.3–29 倍 | kernel 本身 1.006–1.14；epilogue 受共享盘 I/O 影响 | tracedir 放共享盘还是本地 /tmp（开跑前决定） |
| E6 | exclusive CDF 陡、shared 有长尾、吞吐两阶段 | 形态一致 | program_progress 改成插在 bra 之前后的新结果 |

## 开跑前需要决定的事

- ~~E4：是否加 `--filter`~~ → 已决定加（2026-12-05）。
- ~~E5：是否补跑 gemm 4096³~~ → 补跑了（2026-12-09）。
- ~~E5：trace 写到哪里~~ → 主结果写 `/tmp`，另跑了共享盘对照（2026-12-09）。

## 运行记录

（每项跑完在这里追加：日期、命令、耗时、结果、和论文 / 上一轮的对比、结论。）

### E1 第 1 步：块调度诊断（2026-12-03，用户执行）
- 命令：在 `dynamic/` 下执行 `neutrino -p block_sched --tracedir block_sched python block_sched/raw.py`，共 5 次。
- 检查：5 次都只插桩了 1 个 kernel（FillFunctor），`python succeed` 且 `[callback] succeed`；probe-mem 2097152B = 32768 block × 4 warp × 16B。
- 结果（block 数都是 32768）：

| 运行 | Running | Scheduling | 调度占比 |
|---|---|---|---|
| Dec03_154903 | 561991 | 73002 | 11.5% |
| Dec03_154928 | 563285 | 75173 | 11.8% |
| Dec03_154937 | 562667 | 73086 | 11.5% |
| Dec03_154943 | 561816 | 72696 | 11.5% |
| Dec03_154955 | 562268 | 73870 | 11.6% |

- 对比：论文 680869 / 142674（占比 17.3%，正文写约 20%）；上一轮 artifact 版约 542k / 71k（约 11.6%）。新版结果稳定，和上一轮同一量级，占比比论文低。

### E1 第 2 步：两种优化的对比（2026-12-05）
- 环境变化：机器被调度到了另一个节点（`dsw-...-vtf27`），内核驱动变成 470.199.02，之前是 550。用户态 libcuda 仍然是 560.28.03，CUDA 12.6 能正常用。
  在新节点上重跑 raw.py 两次，得到 564901 / 74368 和 564623 / 75438，和第 1 步一致。
- 命令：`python ../repro_scripts/block_sched_opt.py`，约 7 秒。
- 结果（`[profiler]` 是 GPU 端 kernel 时长，和 nsys 口径相同；每种 500 次取中位数，都检查过结果全为 0）：

| 写法 | 本轮 | 加速 | 论文 | 上一轮 |
|---|---|---|---|---|
| torch.zeros（FillFunctor） | 31,840 ns | — | 34,493 ns | 31,840 ns |
| cuMemsetD16 | 20,448 ns | 35.8% | 24,630 ns（28.6%） | 20,300 ns（36.2%） |
| zero_init_persistent | 23,232 ns | 27.0% | 24,891 ns（27.8%） | 23,232 ns（27.0%） |

  - `[event]` 口径：36,416 / 24,832 / 45,792 ns。persistent 反而变慢，因为 event 计时把 Triton Python launcher 的约 20µs host 开销也算进去了，不能作为 kernel 时长。
- 补充对照（论文没有）：用 `block_sched/persist.py` 对 persistent kernel 插桩，命令是 `neutrino -p block_sched -k zero_init --tracedir block_sched/persist python block_sched/persist.py`，跑 3 次：
  - No.block 108（等于 SM 数），Running 24,374 到 24,563 cycle，**Scheduling 0**；probe-mem 13,824B = 108 × 8 warp × 16B。
  - 每个 SM 只跑一个 block，block 之间没有调度空档。这直接证明了 persistent 变快是因为消除了调度开销。
  - 另外 3 个 failed 是被 `-k zero_init` 过滤掉的 PyTorch 辅助 kernel，属于预期。
- 新发现的问题，已修复：新节点的 nvidia-smi 是 470 版本，不支持 `--query-gpu=compute_cap`。`probe/cuda.py` 的 `get_arch()` 拿到的是 `sm_Field "compute_cap" is not...`，ptxas 失败，**所有 kernel 都会插桩失败并静默回退**。
  改法：优先读环境变量 `NEUTRINO_ARCH`，其次通过驱动 API `cuDeviceGetAttribute` 查 compute capability，最后才用 nvidia-smi。
- 结论：E1 复现成功。调度占比 11.5%，论文 17.3%（正文约 20%）；两种优化分别快 35.8% 和 27.0%，论文约 28%。persistent 几乎和论文完全吻合。

### E2 DMAT（2026-12-05，用户执行）
- 命令：在 `dynamic/dmat/` 下，依次执行 `neutrino -p dmat -k {attn,attn,flash,fmha} --tracedir trace python {fig1,fig10a,fig10b,fig10c}.py`。
- trace 目录：`Dec05_135713_23717`（Fig.1）、`Dec05_141031_26850`（11a）、`Dec05_141311_27959`（11b）、`Dec05_141412_28503`（11c）。
  另有 `Dec05_141229_27650` 误用 `-k attn`，没有采到数据。
- 结果和对比见 `results.md` 的 E2 一节。4 张图都自动生成，形态一致。
- 磁盘：4 个 .bin 共 30G，剩余 34G（共享盘被别人占用，降得很快）。

### E3 kernel 开销（2026-12-05，用户执行）
- 命令：在 `dynamic/kernel_overhead/` 下执行 `python main.py`（44 次），统计用 `python ../../repro_scripts/overhead_dynamic_filtered.py`，按 kernel 拆分用 `python ../../repro_scripts/overhead_by_kernel.py <负载>/<探针>/trace`。
- 44 个组合都没有真正的插桩失败。结果和对比见 `results.md` 的 E3 一节。

### E4 探针显存（2026-12-05，用户执行）
- 命令：`nohup python ../repro_scripts/max_mem_collect.py > logs/max_mem.out 2>&1 &`（默认带 `--filter distribution:FillFunctor`），96 次全部 exit=0，约 50 分钟。
- 32 项探针显存全部和论文一致。结果见 `results.md` 的 E4 一节。

### E5 暴露延迟（2026-12-09，我执行）
- 命令：在 `dynamic/exposed_latency/` 下执行 `python ../../repro_scripts/exposed_latency_neutrino.py --tracedir /tmp/nt_el --out run_tmp attn gmm gemm conv gemm4096`，3 分 10 秒，15 个组合全部 exit=0。
- 对照：`--tracedir ./trace_shared --out run_shared gemm conv`（共享盘）；`--out run_tmp2 gemm`（重复一次）。
- 汇总：`python ../../repro_scripts/exposed_latency_summary.py run_tmp attn gmm conv gemm gemm4096`。结果见 `results.md` 的 E5 一节。

### E6 warp 调度（2026-12-09，我执行）
- 命令：在 `dynamic/warp_sched/` 下执行 `python main.py`（18 秒）；在 `dynamic/` 下执行 `python warp_sched/fig13a.py ...`、`fig13b.py ...`、`fig13cd_raw.py ...` 画图。
- 3 个 trace 的目标 kernel 都插桩成功。结果见 `results.md` 的 E6 一节。

**全部实验完成。**
