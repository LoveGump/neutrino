# 如何查看实验结果和实验过程

> 注意：本文写的是上一轮 artifact 版 neutrino 的用法（旧 TOML 探针、`[jit]` 日志标签）。main 版的用法见 `architecture.md`。

所有命令都在 `artifact/` 目录下执行，执行前先 `conda activate fjq_neutrino`。

## 第 1 层：看结论

| 文件 | 内容 |
|---|---|
| `report.md` | 汇报用的总结：优势、局限、准确性、开销 |
| `todo.md` | 按时间顺序记录的完整过程：每一步做了什么、遇到什么问题、得到什么数字。最后的「3.7 总汇总」是对比总表 |

## 第 2 层：看每个实验的结果

以下按论文编号排列。原始数据都在 `dynamic/`（本机 A100 采集），作者的 trace 在 `static/`。

### §4.6 块调度（block_sched）
- 重新采一次：`cd dynamic && neutrino -p block_sched --tracedir block_sched python block_sched/raw.py`
  会打印 `No.block:32768 Running:... Scheduling:...(cycle)`。调度占比 = Scheduling ÷ (Running + Scheduling)。
- 优化对比：`python repro_scripts/block_sched_opt.py`，看 `[profiler]` 那三行的 kernel 时长。

### Fig.1 / Fig.11：DMAT 访存时间线
- 直接看图：`dynamic/dmat/trace/<目录>/result/*.png`。四个目录分别是：
  - `Nov26_200354_54076`：Fig.1，FlashAttn-v2，exclusive block
  - `Nov26_200412_54332`：Fig.11a，shared block
  - `Nov26_195955_49312`：Fig.11b，FlashAttn-v1
  - `Nov26_200043_50554`：Fig.11c，Memory-Efficient Attention
- 读图方法：横轴是 GPU cycle，纵轴是内存 page，颜色深浅表示访问次数，每种颜色对应一个张量（见图例）。
  看三件事：张量是被反复读还是只读一次，访问是规整条纹还是散乱的，右侧有没有拖尾。

### Table 3：kernel 开销和额外寄存器
- 结果在 `dynamic/logs/kernel_overhead_result_filtered.txt`，每行依次是：workload、探针、slowdown、额外寄存器数。
  - 不要看 `kernel_overhead_result.txt`。那是作者脚本的原始输出，没跳过首次 JIT，结果偏大。
  - dmat 那一行的寄存器数，看 `dynamic/logs/dmat_regs_labeled.txt`。原始输出把符号算反了。
- 重新计算：`python repro_scripts/overhead_dynamic_filtered.py`

### Fig.12：探针显存
- 和论文对比：`python3 repro_scripts/compare_max_mem.py dynamic/max_mem/results`
  会打印每个模型、每种探针的原始显存和探针显存，后面括号里是论文值。
- 原始数据在 `dynamic/max_mem/results/<模型>/<探针>/<子图>/`。其中 `stdout.log` 里的 `max memory:` 是原始显存，trace 目录下 `event.log` 的 `[exec] probe-mem` 是探针显存。

### Fig.13：暴露延迟
- 汇总：`python3 repro_scripts/exposed_latency_summary.py dynamic/exposed_latency`
  每个探针会输出：总倍数、prologue 占比、kernel 时间、epilogue 时间、original 时间。结果也存成了 `dynamic/exposed_latency/*_dynamic.csv`。
- 分析方法：kernel ÷ original 是插桩后 kernel 本身的变慢程度；epilogue 是拷回数据和写盘的时间，受磁盘影响。

### Fig.14：warp 调度和拖尾
- 图在 `dynamic/warp_sched/fig13a.png`（exclusive）、`fig13b.png`（shared）、`fig13c.png` / `fig13d.png`（吞吐和进度）。
  文件名沿用 artifact 的旧编号。
- 读图方法：13a 和 13b 是 block 延迟的 CDF，exclusive 的曲线陡，shared 的曲线右边有长尾。13c 和 13d 里能看到先慢后快两个阶段。

## 第 3 层：看一次运行的完整过程（trace 目录）

Neutrino 每次运行都会生成一个目录（默认在 `./trace/<日期_时间_pid>/`，可以用 `--tracedir` 改），记录了完整过程。
下面以 `dynamic/warp_sched/trace/exclusive_sched/` 为例：

```
exclusive_sched/
├── probe.toml        # 这次用的探针（代码片段、插入位置、数据格式）
├── event.log         # 驱动层事件流水（最重要）
├── kernel/           # 每个 kernel 一个子目录
│   ├── 0_4b21.../    # 只有 original.*：没有插桩
│   └── 1_ca3a.../    # 完整一套：插桩成功
│       ├── original.ptx / pruned.ptx / probed.ptx
│       ├── process.log   # ptxas 输出，含寄存器数
│       └── kernel.info
└── result/*.bin      # 探针采到的原始数据，交给分析脚本处理
```

### 1. 看 event.log：这次运行发生了什么
```bash
E=dynamic/warp_sched/trace/exclusive_sched/event.log
grep -a "^\[jit\] python" $E       # 每个 kernel 的插桩结果：succeed / failed
grep -a "^\[jit\] read" $E | cut -c1-150    # 插桩成功的 kernel 名称
grep -a "^\[exec\] prologue" $E    # 每次 launch 的耗时：prologue / kernel / epilogue（ms）
grep -a "^\[exec\] probe-mem" $E   # 每次 launch 的探针显存
```
常见的行有这几种：
- `[mem]`：显存分配
- `[mod]`：加载 kernel
- `[jit]`：插桩过程
- `[exec]`：执行和计时

**`python failed` 有两种情况：**
- 被 `-k` / `--filter` 过滤掉了，这是正常的。例子里的 0 号 kernel 是 `DistributionNormal`，名字不含 `attn`，所以被 `-k attn` 过滤掉了。
- 探针编译确实失败了，这会影响统计。

区分方法是看 `kernel/<id>/process.log` 的最后几行有没有 Traceback。

### 2. 看 kernel 目录：探针插到了哪里
```bash
K=dynamic/warp_sched/trace/exclusive_sched/kernel/1_ca3ac279df91f36c02069feda616181f9961f41b
diff $K/pruned.ptx $K/probed.ptx | head -60            # 插进去的探针指令
grep -E "ptxas info    : Used" $K/process.log          # 寄存器数，依次是 probed、pruned（dmat 还有 countd）
```

### 3. 看 result：重新分析原始数据
内置探针的分析脚本在 `$CONDA_PREFIX/lib/python3.11/site-packages/neutrino/tools/` 下：
```bash
python $CONDA_PREFIX/lib/python3.11/site-packages/neutrino/tools/block_sched.py <trace>/result/xxx.bin
python $CONDA_PREFIX/lib/python3.11/site-packages/neutrino/tools/dmat.py       <trace>/result/xxx.bin   # 生成 .png
```

## 第 4 层：看后台运行日志
- `dynamic/logs/run_dynamic.log`：每一节的开始、结束时间和退出码。
- `dynamic/logs/<实验>.out` / `.err`：每一节的标准输出和错误输出。
  - `max_mem.out` 里每次运行都有一行 `exit=... traces=...`。
  - `exposed_latency.out` 里有 `neutrino exit=... trace=...`。

## 自己做一次小实验（推荐的入门方式）
```bash
cd dynamic
neutrino -p block_sched --tracedir /tmp/try python block_sched/raw.py   # 1. 跑一次
ls /tmp/try/*/                                                          # 2. 看生成了什么
grep -a "^\[jit\] python\|^\[exec\] prologue" /tmp/try/*/event.log       # 3. 看插桩是否成功，看耗时
```
trace 放在 `/tmp` 下比放在共享盘快，用完删掉也方便。
