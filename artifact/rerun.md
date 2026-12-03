# 新版 neutrino（main）重新复现：实验清单与进度

- 代码：`repro-main` 分支（上游 main `4a82cd2` + 我们的修复），已推送到 `fork`
- 环境：A100-SXM4-80GB，conda env `fjq_neutrino`（已安装 repro-main 版 neutrino）
- 规则：按顺序一项一项做。每项开跑前确认命令，跑完汇报并暂停，等用户决定下一步。GPU 任务串行执行。
- 状态：`[ ]` 未开始，`[~]` 进行中，`[x]` 完成，`[!]` 受阻，`[-]` 跳过

## 总表

| # | 实验（论文编号） | 测什么 | 探针 | 运行次数 | 预计耗时 | 预计磁盘 | 状态 |
|---|---|---|---|---|---|---|---|
| E1 | §4.6 块调度 + 优化 | `torch.zeros` 的调度开销；memset / persistent 两种优化 | block_sched | 5 次 + 1 次优化对比 | ~2 分钟 | ~10MB | [ ] |
| E2 | Fig.1 / Fig.11 DMAT | 4 种 attention 的访存时间线 | dmat | 4 次 | ~5 分钟 | ~30GB 峰值（出图后删 .bin） | [ ] |
| E3 | Table 3 kernel 开销 | 11 个负载 × 4 个探针的 slowdown 和额外寄存器 | 4 种 | 44 次 | ~15–30 分钟 | ~2GB | [ ] |
| E4 | Fig.12 探针显存 | 8 个模型配置 × 4 个探针的探针显存 | 4 种（`--memusage`） | 96 次 | ~3–4 小时 | ~5GB | [ ] |
| E5 | Fig.13 暴露延迟 | 4 个负载 × 3 个探针的端到端延迟 | 3 种轻量 | 12 次 + 补充 | ~5 分钟 | ~1GB | [ ] |
| E6 | Fig.14 warp 调度 | exclusive / shared block 的 warp 时间线和程序进度 | block_sched、program_progress | 3 次 | ~1 分钟 | ~0.6GB | [ ] |
| — | Fig.13 NCU 对照列 | Nsight Compute 的暴露延迟 | — | — | — | — | [!] 无性能计数器权限 |

磁盘：开始前剩余 98G。E2 和 E4 最占空间，E2 跑完出图后删掉 `.bin`（删之前先确认）。

## 每项的对比基准

| # | 论文值 | 上一轮（artifact 版 neutrino）| 本轮要特别关注 |
|---|---|---|---|
| E1 | Exec 680869 / Sched 142674 cycle，调度约 20%；两种优化约快 28% | 542k / 71k（约 13%）；memset 快 36%，persistent 快 27% | 新版测出的数是否和旧版一致 |
| E2 | 形态（RTX3080 上采集） | 4 张图形态一致 | 新版 callback 能否自动出图、图例是否带张量名 |
| E3 | 轻量探针平均 1.04，dmat 平均 7.12 | 轻量 1.065，dmat 15.0；当时的 tensorop_count 实际测的是 gmem_bytes | 这次 tensorop 真的统计 mma；新版 DSL 的寄存器数 |
| E4 | 各模型的柱上标注 | dmat 只算模型 kernel 时一致；轻量探针被清 L2 的 FillFunctor 抬到 7.63MB / 122MB | 是否加 `--filter` 按论文口径统计（开跑前决定） |
| E5 | Neutrino 1.05–4.6 倍，NCU 2.3–29 倍 | kernel 本身 1.006–1.14；epilogue 受共享盘 I/O 影响 | tracedir 放共享盘还是本地 /tmp（开跑前决定） |
| E6 | exclusive CDF 陡、shared 有长尾、吞吐两阶段 | 形态一致 | program_progress 改成插在 bra 之前后的新结果 |

## 开跑前需要决定的事

- E4：用 `--filter distribution:FillFunctor` 排除基准框架的辅助 kernel（和论文口径一致），还是照原脚本全量统计？
- E5：原始 gemm 尺寸 2048³ 很短，epilogue 占比会偏高。是否同时补跑 4096³？
- E5：trace 写到共享盘（和上一轮一致）还是本地 `/tmp`（更接近论文环境）？

## 运行记录

（每项跑完在这里追加：日期、命令、耗时、结果、和论文 / 上一轮的对比、结论。）
