# 复现中运行的指令、探针和算子清单

> 注意：本文写的是上一轮 artifact 版 neutrino 的用法（旧 TOML 探针、`[jit]` 日志标签）。main 版的用法见 `architecture.md`。

下面的路径都相对 `artifact/`。每条命令执行前都要先 `conda activate fjq_neutrino`。
命令照抄自实际执行过的脚本（`dynamic/*/main.py`、`repro_scripts/*`）和 notebook 单元格。

## 1. neutrino 命令行用法

```
neutrino [选项] <被测程序及其参数>
```

| 选项 | 作用 | 本次用法 |
|---|---|---|
| `-p, --probe` | 指定探针。写名字时用内置探针（`neutrino/tools/<名字>.toml`），写路径时用自定义 toml | `-p block_sched`、`-p ./dmat.toml` |
| `-k, --kernel` | 只插桩名字里含有该子串的 kernel，多个子串用 `:` 分隔 | `-k attn`、`-k flash`、`-k fmha` |
| `--filter` | 不插桩名字里含有该子串的 kernel，多个子串用 `:` 分隔 | `--filter distribution:copy` |
| `--tracedir` | trace 输出目录，默认是 `./trace` | `--tracedir trace` |
| `--benchmark` | 每次 launch 同时跑插桩版和去掉探针的版本，用 event 计时得到 slowdown | 只在 kernel_overhead 中使用 |
| `--memusage` | 只记录探针显存，不真正保存数据 | 只在 max_mem 中使用 |
| `--driver` | 指定真实的 libcuda 路径 | 没用到，自动识别为 `libcuda.so.560.28.03` |

被测程序可以是 `python xxx.py`、`python -m 模块`，也可以是任意 CUDA 可执行文件，比如 CUTLASS 的 `gemm`。

## 2. 用到的探针（5 个）

| 探针 | 文件 | 插入位置 | 每单元保存的数据 | 采集内容 | 自动分析脚本 |
|---|---|---|---|---|---|
| block_sched | `neutrino/tools/block_sched.toml` | kernel 开始和结束 | 每个 warp 16B | 每个 block 的 SM id、起始时钟、耗时 | `block_sched.py`，模拟 FIFO 调度，输出调度开销 |
| gmem_bytes | `neutrino/tools/gmem_bytes.toml` | `ld.global`、`st.global`、`cp.async.ca/cg` | 每个线程 8B | 每个线程访问全局内存的字节数 | `gmem_bytes.py` |
| tensorop_count | `neutrino/tools/tensorop_count.toml` | `mma.sync.aligned`，含 wmma | 每个线程 8B | 每个线程执行 Tensor Core 指令的次数 | 无 |
| dmat | `neutrino/tools/dmat.toml` | `ld.global`、`st.global`、`cp.async.cg/ca` | 每个线程每次访问 16B（`thread:16:count`，按访问次数动态分配） | 每次访存的地址和时钟 | `dmat.py` 加 C++ 的 `dmat.cc`，生成 DMAT 图 |
| program_progress | `dynamic/warp_sched/program_progress.toml` | `bra` 分支指令 | 每个线程 8B，最多 128 条 | 每次循环分支时的时间戳，用来还原 block 内的执行进度 | 无，用 `fig13cd_raw.py` 分析 |

`dynamic/kernel_overhead/*.toml` 和 `dynamic/exposed_latency/*.toml` 是内置探针的副本，内容相同，只是去掉了 `analyze_hook` 那一行。这样测开销时不会自动跑分析脚本。

## 3. 用到的算子和负载

### 3.1 单个 kernel
| 名称 | 实现 | 调用方式 | 配置 |
|---|---|---|---|
| Standard GEMM | CUTLASS 3.5 | `cutlass/build/examples/benchmark/gemm` | 默认 M=N=K=2048（另外用 4096³ 重跑过一次） |
| Stream-K GEMM | CUTLASS | `.../gemm-streamk` | 默认 |
| Conv2D | CUTLASS | `.../conv` | N=256, H=W=56, C=K=128, R=S=3 |
| Group-GEMM | Triton | `gmm.py` | batch 512 或 128，M=N=K 依次取 128、256、512、1024、2048 |
| FlashAttn-v2 | Triton | `attn.py` | batch 4，32 heads，head_dim 64 或 128，seq 1024 到 8192 |
| FlashAttn-v1 | PyTorch SDPA | `dmat/fig10b.py` | `SDPBackend.FLASH_ATTENTION`，shape (4,32,4096,64) |
| Memory-Efficient Attn | PyTorch SDPA（CUTLASS fmha） | `dmat/fig10c.py` | `SDPBackend.EFFICIENT_ATTENTION`，shape 同上 |
| torch.zeros | PyTorch `vectorized_elementwise<FillFunctor>` | `block_sched/raw.py` | (4096,4096) fp16，共 32768 个 block |

### 3.2 PyTorch 算子（`dynamic/kernel_overhead/pt/*_test.py`，基于 PyTorch operator_benchmark）
| 测试 | 包含的算子 |
|---|---|
| norm_test | `F.batch_norm`（关闭 cuDNN）、`F.layer_norm` |
| softmax_test | `nn.Softmax`、`nn.Softmax2d`、`nn.LogSoftmax` |
| sum_test | `torch.sum` |
| pool_test | `nn.MaxPool1d/2d/3d`、`nn.AvgPool1d/2d/3d` |
| embedding_test | `nn.Embedding` |
| gather_test | `torch.gather`，M、N 取 1024、2048、4096，dim 取 0 或 1 |

### 3.3 整个模型（`dynamic/max_mem/compiled/`，由 `torch.compile` 生成的 inductor 模块，不需要下载权重）
| 模型 | 来源 | batch | 子图数 |
|---|---|---|---|
| resnet | torchvision resnet50 | 32 | 2 |
| sd | runwayml/stable-diffusion-v1-5 | 1 | 1 |
| mamba | state-spaces/mamba-1.4b-hf | 32 | 2 |
| llama1b | unsloth/Llama-3.2-1B-Instruct | 32 | 3 |
| llama3b | unsloth/Llama-3.2-3B-Instruct | 32 | 4 |
| llama8b | unsloth/Meta-Llama-3.1-8B-Instruct | 32 / 128 / 256 | 各 4 |

用编译后的模块而不是直接跑原模型，原因是 `nn.Linear` 默认走 cuBLAS，而 cuBLAS 没有 PTX，Neutrino 插不了桩。

## 4. 各实验实际执行的命令

### 4.0 环境准备
```bash
python neutrino/build.py && python setup.py install      # 先修改了 build.py 的头文件搜索路径
neutrino --help
pip install triton==3.1.0 ./torch-2.5.0-cp311-cp311-linux_x86_64.whl mkl==2024.0
conda install -c conda-forge "openmpi=4.1" "cudnn=9" libnuma "cuda-version=12.6"
pip install "numpy<2" "pandas<2.3" "matplotlib<3.10" tqdm
git clone https://github.com/neutrino-gpu/cutlass/ && mkdir -p cutlass/build && cd cutlass/build
cmake .. -DCUTLASS_NVCC_ARCHS=80 -DCUTLASS_NVCC_EMBED_PTX=1 && cd examples/benchmark && make -j16
```
另外：手动补了 `torch/lib/libmpi_cxx.so.40`，在 conda 环境的激活脚本里设置了 `LD_LIBRARY_PATH`。细节见 `todo.md` 2.2。

冒烟测试：
```bash
neutrino -p block_sched --tracedir /tmp/nt_smoke cutlass/build/examples/benchmark/gemm
```

### 4.1 §4.6 块调度（在 `dynamic/` 下执行）
```bash
neutrino -p block_sched --tracedir block_sched python block_sched/raw.py   # 跑了 5 次
python ../repro_scripts/block_sched_opt.py   # 对比 torch.zeros、cuMemsetD16、persistent kernel，不需要 neutrino
```

### 4.2 Fig.1 / Fig.11 DMAT（在 `dynamic/dmat/` 下执行）
```bash
neutrino -p dmat -k attn  --tracedir trace python fig1.py     # FlashAttn-v2，BLOCK 128x64，8 warps
neutrino -p dmat -k attn  --tracedir trace python fig10a.py   # FlashAttn-v2，BLOCK 64x64，4 warps
neutrino -p dmat -k flash --tracedir trace python fig10b.py   # PyTorch FlashAttn-v1
neutrino -p dmat -k fmha  --tracedir trace python fig10c.py   # PyTorch Memory-Efficient Attention
# fig1 没有自动出图，手动执行了分析：
python $CONDA_PREFIX/lib/python3.11/site-packages/neutrino/tools/dmat.py trace/Nov26_200354_54076/result/8.613146.bin
```
notebook 原来写的是 `-t dmat`，当前 CLI 没有 `-t` 选项，改成了 `-p dmat`。

### 4.3 Table 3 kernel 开销（在 `dynamic/kernel_overhead/` 下执行 `python main.py`，共 44 条命令）
```bash
# PyTorch：6 个测试 × 4 个探针
neutrino --benchmark -p ./<探针>.toml --filter distribution:copy python -m pt.<测试>_test
#   <测试>  = norm softmax sum pool embedding gather
#   <探针>  = block_sched tensorop_count gmem_bytes dmat
# Triton 和 CUTLASS：5 个负载 × 4 个探针
neutrino --benchmark -p ./<探针>.toml --filter distribution:copy python attn.py
neutrino --benchmark -p ./<探针>.toml --filter distribution:copy python gmm.py
neutrino --benchmark -p ./<探针>.toml --filter distribution:copy ../cutlass/build/examples/benchmark/gemm         --iterations=100 --benchmark
neutrino --benchmark -p ./<探针>.toml --filter distribution:copy ../cutlass/build/examples/benchmark/gemm-streamk  --iterations=100 --benchmark
neutrino --benchmark -p ./<探针>.toml --filter distribution:copy ../cutlass/build/examples/benchmark/conv         --iterations=100 --benchmark
```
统计：`python ../../repro_scripts/overhead_dynamic_filtered.py`（跳过首次 JIT）。dmat 的寄存器差单独统计，结果在 `logs/dmat_regs_labeled.txt`。

### 4.4 Fig.12 探针显存（在 `dynamic/` 下执行 `python ../repro_scripts/max_mem_collect.py`，共 96 条命令）
```bash
neutrino -p <探针> --memusage python max_mem/compiled/<模型>/<子图>.py
#   <探针> = block_sched gmem_bytes tensorop_count dmat
#   <模型> = 3.3 节的 8 个配置，<子图> = 0.py、1.py ……
```
统计：`python3 ../repro_scripts/compare_max_mem.py max_mem/results`

### 4.5 Fig.13 暴露延迟（在 `dynamic/exposed_latency/` 下执行 `python ../../repro_scripts/exposed_latency_neutrino.py`，共 12 组）
每组先不插桩跑一次，记下原始时间，再插桩跑一次：
```bash
<命令>                                   # 原始时间，写入 raw.log
neutrino -p ./<探针>.toml -k <名称> <命令>  # 插桩，写入 neu.log 和 trace
#   <探针> = block_sched tensorop_count gmem_bytes
#   attn : python attn.py 4 32 4096 64 128 64 2 4
#   gmm  : python gmm.py 512 512 512 512
#   gemm : ../cutlass/build/examples/benchmark/gemm --iterations=100
#   conv : ../cutlass/build/examples/benchmark/conv --n=256 --h=56 --w=56 --c=128 --k=128 --r=3 --s=3
```
补充运行：
```bash
neutrino -p ./block_sched.toml -k gmm --tracedir rerun_gmm python gmm.py 512 512 512 512        # 跑 2 次，检查 I/O 抖动
neutrino -p ./<探针>.toml -k gemm --tracedir rerun_gemm4096 ../cutlass/build/examples/benchmark/gemm --m=4096 --n=4096 --k=4096 --iterations=100
```
统计：`python3 ../../repro_scripts/exposed_latency_summary.py .`

artifact 原来的 `main.py` 还会跑 `ncu --metrics ...` 作对照。本机没有性能计数器权限，这一步跳过了。

### 4.6 Fig.14 warp 调度（在 `dynamic/warp_sched/` 下执行 `python main.py`）
attn.py 的参数依次是 batch、heads、seq、head_dim、BLOCK_M、BLOCK_N、stages、warps。
```bash
neutrino -p block_sched           -k attn python attn.py 4 32 4096 128 128 128 3 8   # exclusive block
neutrino -p block_sched           -k attn python attn.py 4 32 4096 128 128 64  2 4   # shared block
neutrino -p ./program_progress.toml -k attn python attn.py 4 32 4096 128 128 64  2 4  # 执行进度
python fig13a.py trace/exclusive_sched/result/*.bin
python fig13b.py trace/shared_sched/result/*.bin
python fig13cd_raw.py trace/shared_acc/result/*.bin
```

### 4.7 静态评估（只分析作者的 trace，在 `static/` 下执行，用 CPU）
```bash
python block_sched/block_sched.py block_sched/Jan_23_06_27_37_268336/result/0.486795.bin
python dmat/dmat.py dmat/fig1                                   # 参数不带扩展名
python dmat/dmat_no_info.py dmat/{2.454591,3.840442,6.099165}    # 没有 json 元数据
python kernel_overhead/cutlass_op/overhead.py
(cd kernel_overhead/pytorch_op && python overhead.py)           # 必须在它自己的目录下运行
python ../repro_scripts/op_overhead.py kernel_overhead/triton_op # 原脚本是空文件
python ../repro_scripts/fig11_max_mem.py
python ../repro_scripts/fig12_exposed_latency.py
python warp_sched/fig13a.py warp_sched/exclusive_sched/result/2.756086.bin
python warp_sched/fig13b.py warp_sched/shared_sched/result/3.201079.bin
python warp_sched/fig13cd.py warp_sched/tmp.pkl
```

## 5. 自己写探针的最小例子

参照 `neutrino/tools/tensorop_count.toml` 的结构：

```toml
# my_probe.toml
[saving]
position  = "kernel"        # 在 kernel 开始和结束处插入
datamodel = "thread:8"      # 每个线程保存 8 字节

[counter]
position  = "mma.sync.aligned"   # 在每条 Tensor Core 指令处插入
# before / after 字段里写 PTX 代码片段，可用的寄存器和语法参考内置 toml
```

运行：
```bash
neutrino -p ./my_probe.toml -k <kernel 名称子串> python your_script.py
```
