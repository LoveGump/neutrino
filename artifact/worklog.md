# 本轮工作记录（新版 neutrino 重新复现）

按时间顺序记录本轮做过的操作：改了什么代码、删了什么、提交和推送了什么。
实验数字不放在这里，见 `results.md`。实验清单和进度见 `rerun.md`。上一轮（artifact 版）的完整过程见 `todo.md`。

## 2026-12-03

### 1. 清理旧产物
- 删除 4 个动态 DMAT 原始 trace（`dynamic/dmat/trace/*/result/*.bin`，共 30.9G）。
- 删除上一轮 `dynamic/` 下的全部中间文件和日志，约 9 万个文件、8.5G，包括 kernel 目录、trace、Triton 缓存、`event.log`、`process.log`、stdout/stderr、汇总 txt。只保留 md 和 `dynamic.zip` 里的原始脚本。
- 删除上一轮的图和 csv，以及 `static/` 里我生成的 5 张图。被我重画覆盖的 8 张作者原图已从 `trace.zip` 恢复，现在 `static/` 和 `trace.zip` 逐字节一致。
- 删除仓库里的旧构建产物：`build/`、`.eggs/`、`neutrino/build/`、`egg-info`、`src/{signature,unmodified}.c`。

### 2. 切换到新版 neutrino
- 从上游 `origin/main` 的最新提交 `4a82cd2` 建立本地 `main`，再在它上面建工作分支 `repro-main`。原来的 `artifact` 分支保留不动。
- 用 main 的代码重装进 `fjq_neutrino`。重装前先删掉 site-packages 里的旧 neutrino，避免残留旧版的 `engine.py` 和 `*.toml`。
- 添加远端 `fork` = `git@github.com:LoveGump/neutrino.git`（用户的 fork）。

### 3. 冒烟测试发现的问题
- main 不兼容 artifact 的旧 TOML 探针，实验脚本直接运行会报 `AssertionError`。
- 内置工具改了名，`tensorop_count` 现在叫 `tensorop`。
- 新版 `gmem_bytes` 遇到 `cp.async` 时，`BYTES` 占位符没被替换，ptxas 报错。结果是 CUTLASS 和 Triton 的 kernel 插桩失败并静默回退。
- 内置工具的 callback 找不到；`tools/dmat` 安装后没有执行权限；三个 callback 会崩溃。
- `program_progress` 探针插在 `bra` 之后，分支一跳转就执行不到。
- 上一轮的口径问题：artifact 的 `kernel_overhead/tensorop_count.toml` 和 `exposed_latency/tensorop_count.toml` 跟 `gmem_bytes.toml` 逐字节相同。所以上一轮 Table 3 和 Fig.13 的 "tensorop_count" 列测的其实是 gmem_bytes。

### 4. 修改 neutrino 本身（提交 `87c682f`）
| 文件 | 修改 |
|---|---|
| `neutrino/build.py` | 也在 `$CUDA_HOME` 和 `$CONDA_PREFIX` 下找 `cuda.h`；自动创建 `build/` |
| `neutrino/probe/cuda.py` | `cp.async` 的 `BYTES` 用它的 cp-size 操作数替换 |
| `neutrino/cli.py` | 内置工具的 callback 到 tools 目录里找，并改成绝对路径；新增 `--no-callback`；自动创建 `--tracedir` 的上级目录 |
| `neutrino/tools/block_sched_callback.py` | 按 smid 建 SM 列表，只对实际用到的 SM 取平均，修复下标越界 |
| `neutrino/tools/gmem_bytes_analysis.py` | 按新的 trace section 格式 `{u32 size, u32 warpDiv, u64 offset}` 读取 |
| `neutrino/tools/dmat_callback.py` | 没有 `tensor.trace` 也能出图；`dmat` 不可执行时重新编译；修复小 kernel 上的除零 |
| `neutrino/tools/program_progress.py` | 改成在 `bra` 之前采样 |
| `neutrino/tools/dmat` | 加上执行权限 |
| `.gitignore` | 忽略构建产物 |

### 5. 适配实验脚本（提交 `3da5d9d`）
- `dynamic/{kernel_overhead,exposed_latency,max_mem,warp_sched}/main.py`：旧 TOML 探针换成内置 DSL 工具。`tensorop_count` 映射到 `tensorop`，`program_progress.toml` 换成 `program_progress`。exposed_latency 加上 `--no-callback`，和原来没有分析脚本的口径保持一致。
- `repro_scripts/`：`exposed_latency_neutrino.py`、`max_mem_collect.py` 同样适配新接口。`overhead_dynamic_filtered.py` 里 dmat 额外寄存器的计算改为 probed − pruned，修正原来的符号错误。
- 同时把实验脚本和 md 记录纳入 git。大文件不纳入：zip、torch wheel、作者 trace、CUTLASS、论文。

### 6. 其他提交
- `71fac51`：在 todo.md 里记录这次适配。
- `7d15bc2`：`.gitignore` 加入大文件和实验输出；新增 `rerun.md`（实验清单）。
- `694dee8`：新增 `architecture.md`（main 版的架构和用法）；在 `guide.md` 和 `commands.md` 开头注明它们写的是旧版用法。
- 推送：`87c682f`、`3da5d9d`、`71fac51`、`7d15bc2` 已推送到 `fork/repro-main`。

## 2026-12-05

### 7. E1 块调度（结果见 `results.md`）
- 第 1 步由用户执行：5 次 `neutrino -p block_sched`。我检查了 trace，并用 callback 复算。
- 第 2 步由我执行：`block_sched_opt.py` 优化对比。另外新增 `dynamic/block_sched/persist.py`，用 block_sched 对 persistent kernel 插桩作补充对照。

### 8. 节点变化和修复（提交 `eea51b1`）
- 机器被调度到另一个节点，内核驱动从 550 变成 470.199.02。470 版的 nvidia-smi 不支持 `--query-gpu=compute_cap`，`get_arch()` 拿到的是一段错误文本，ptxas 失败，**所有 kernel 都插桩失败并静默回退**。
- 修复 `neutrino/probe/cuda.py` 的 `get_arch()`：先读环境变量 `NEUTRINO_ARCH`，再用驱动 API `cuDeviceGetAttribute` 查询，最后才用 nvidia-smi。
- 在新节点上重跑 raw.py 两次，结果和旧节点一致，说明节点变化不影响结论。
- 未推送：`694dee8`、`eea51b1`。

### 9. E2 DMAT（用户执行，我负责分析）
- 检查了 5 个 trace 目录：4 个有效，1 个因 `-k` 用错没有采到数据。
- 查明 Fig.11b/c 图例只有 Unknown 的原因：`TensorTrace` 只能捕获 Python 函数参数，SDPA 是 C++ 算子。
- 结果写入 `results.md`。
- 经用户同意，删除了 4 个 `.bin`（30G）、误用 `-k` 的空目录 `Dec05_141229_27650` 和 `__pycache__`。保留 `.png`、`.dmat`（重画图只需要它）和日志。磁盘剩余从 34G 回到 62G。

### 10. E3 kernel 开销（用户执行，我负责分析）
- 检查了 44 个 trace 的插桩覆盖率，确认 tensorop 探针插在 `mma.sync.aligned` 上。
- 发现 Triton 负载的平均值被 do_bench 的 FillFunctor 抬高。新增 `repro_scripts/overhead_by_kernel.py`，按 kernel 名拆分统计。
- 结果写入 `results.md`。

### 11. E4 探针显存（用户执行，我负责分析）
- 给 `max_mem_collect.py` 加了 `--filter` 参数，默认 `distribution:FillFunctor`。先在 resnet 的一个子图上确认只会过滤掉这两个辅助 kernel（提交 `3e1b4d9`）。
- 检查覆盖率：8620 个 kernel 插桩成功，356 个被过滤，0 个失败。
- 结果写入 `results.md`。

## 2026-12-09

### 12. E5 暴露延迟（我执行）
- `repro_scripts/exposed_latency_neutrino.py` 新增 `--tracedir`、`--out`、负载参数和 `gemm4096` 负载；`exposed_latency_summary.py` 支持指定负载列表。
- 主结果写到 `/tmp`，另跑了共享盘对照和一次重复，看波动。
- 单独测了 `cuMemAlloc`/`cuMemFree`（每次约 2.0 / 1.4ms）和两种盘的 8KB 写延迟（/tmp 0.73ms，共享盘 0.30ms），用来解释暴露延迟偏大。

### 13. E6 warp 调度（我执行）
- `python main.py` 采集 3 个 trace，再用 3 个 fig13 脚本画图，统计了两种配置的完成时间分布。

### 14. 收尾
- `results.md` 写完 E5、E6 和总结。
- `.gitignore` 加入 Triton 缓存 `artifact/dynamic/cache/` 和 `trace_shared/`。

### 15. 复现报告 PPT
- `ppt/neutrino_repro.pptx`，18 页。生成脚本 `ppt/make_charts.py`（对比图）和 `ppt/make_ppt.py`（组装）。
- 图片来源：论文图从 `paper.pdf` 300 dpi 直接截取；本轮的 DMAT 图和 warp 调度图用原始 PNG；对比图从 `dynamic/logs/*.txt` 和 csv 生成。论文数值在脚本里逐项注明页码。
- 为此把各实验的分析输出存成了 `dynamic/logs/e1_*.txt`、`e3_*.txt`、`e4_*.txt`、`e5_*.txt`。
- 核对论文 Fig.13 原图时发现：此前 E5 用的"论文值"取自 artifact 的 static csv，和论文图不一样，论文的 GEMM 是 4096³。`results.md` 已更正：同规模下 12 组里有 11 组低于论文的 NCU 值。

## 当前状态
- 分支 `repro-main`，本地比 `fork` 多 2 个提交（`694dee8`、`eea51b1`）。
- **E1–E6 全部完成。** NCU 对照列因为没有性能计数器权限没法做。
