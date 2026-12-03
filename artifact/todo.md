# Neutrino (OSDI'25) 复现计划

环境：A100-SXM4-80GB，CUDA 12.6，conda env `fjq_neutrino` (Python 3.11.18)
工作目录：`neutrino/artifact/`

状态标记：`[ ]` 未开始，`[~]` 进行中，`[x]` 完成，`[!]` 受阻

## 阶段 0：环境准备
- [x] 0.1 安装 neutrino（`python setup.py install`），验证 `neutrino --help`
- [x] 0.2 在 `fjq_neutrino` 中安装 ipykernel / numpy / pandas / matplotlib，注册 Jupyter kernel
- [x] 0.3 检查外网连通性：GitHub 可达；R2 连不上，已改为在外部 Mac 上下载后上传

## 阶段 1：静态评估（static.ipynb，CPU，约 30 分钟）
- [x] 1.1 下载并解压 `trace.zip`（约 1.5GB）
- [x] 1.2 Sec 4.5 Block Scheduling Cost
- [x] 1.3 Fig.1 / Fig.10A/B/C DMAT
- [x] 1.4 Table 2 Kernel Slowdown & 额外寄存器（CUTLASS / Triton / PyTorch）
- [x] 1.5 Fig.11 Maximum Memory Usage
- [x] 1.6 Fig.12 Exposed Latency
- [x] 1.7 Fig.13 Warp Scheduling
- [x] 1.8 与论文结果对比，记录差异

## 阶段 2：动态评估依赖（prepare_env.py）
- [x] 2.1 下载 `dynamic.zip` 并解压
- [x] 2.2 安装带 PTX 的 PyTorch 2.5.0（sm_80 wheel）+ mkl==2024.0
- [x] 2.3 安装 triton==3.1.0
- [x] 2.4 编译 CUTLASS（neutrino-gpu/cutlass，`-DCUTLASS_NVCC_ARCHS=80 -DCUTLASS_NVCC_EMBED_PTX=1`）
- [!] 2.5 检查 nsys 是否可用（block_sched 优化部分需要）

## 阶段 3：动态评估（dynamic.ipynb，GPU，约 10 小时）
- [x] 3.1 block_sched（Kick-the-tires，验证环境，<1 分钟）
- [x] 3.2 dmat（Fig.1 / Fig.10）
- [x] 3.3 kernel_overhead（Table 2）
- [x] 3.4 max_mem（Fig.11）
- [x] 3.5 exposed_latency（Fig.12）
- [x] 3.6 warp_sched（Fig.13）
- [x] 3.7 汇总动态结果与论文对比

## 日志 / 问题记录

### 2026-11-26
- 0.1：`build.py` 只在 `/usr/local/cuda/targets/*/include` 下找 `cuda.h`，本机 `/usr/local/cuda` 里没有头文件，CUDA 12.6 装在 conda env 里。
  已修改 `neutrino/build.py`，让它额外搜索 `$CUDA_HOME` 和 `$CONDA_PREFIX` 下的 `targets/x86_64-linux/include/`。重新构建后安装成功，`neutrino --help` 正常。
  - 真实驱动库被识别为 `libcuda.so.560.28.03`，但内核模块是 550.54.14。cuInit 返回成功，先继续推进，如果 hook 出问题再改成 `--driver .../libcuda.so.550.54.14`。
- 0.2：ipykernel / numpy 2.4.6 / pandas 3.1.1 / matplotlib 3.11.2 已安装，kernel `fjq_neutrino` 已注册。
- 0.3：受阻。R2 上的 trace.zip、dynamic.zip、torch wheel（sm_80/torch/torch-2.5.0-cp311-cp311-linux_x86_64.whl）都下载不了。
  解决办法：配置代理，或者在能访问 R2 的机器上下载后传到 `artifact/` 目录。
- 2.3：triton 3.1.0 已安装。
- 2.4：编译完成，生成了 `cutlass/build/examples/benchmark/{gemm,conv,gemm-streamk}`，三个二进制里都同时有 PTX 和 SASS。
  试跑 `./gemm`（2048³）：Passed，耗时 0.104 ms，约 164 TFLOPS。
- 2.5：本机没有 nsys。它只用于 block_sched 的优化对比（计时），不影响 trace 采集。可以用 conda 装 `nsight-systems`，也可以改用 torch.cuda.Event 计时。
- 冒烟测试：`neutrino -p block_sched` 插桩 CUTLASS gemm 成功。每个 kernel 256 个 block，单个 block 运行约 162k cycle，调度开销约 161–178 cycle，trace 写在 `/tmp/nt_smoke/`。
  说明 `libcuda.so.560.28.03` 配 550 内核模块能正常 hook，0.1 里记的驱动版本风险可以排除。
  插桩后单次耗时 202 ms（原来 0.104 ms），包含探针开销和 trace 落盘，在这一步不算问题。

### 2026-11-26 静态评估（阶段 1）
- 1.1：`trace.zip` 和 `dynamic.zip` 是用户在 Mac 上下载后上传的，哈希值一致，`unzip -t` 检查无误。
  两个包解压出来的顶层目录同名，并且 `warp_sched/fig13cd_raw.py` 两边内容不同，所以分开解压到 `artifact/static/`（845M）和 `artifact/dynamic/`。
  `static.ipynb` 用的是相对路径，需要在 `artifact/static/` 目录下运行。
- 1.2 Sec 4.5：`No.block:32768 Running:606207 Scheduling:139855(cycle)`。README 说明这一项的原始 trace 已经丢失，数值和论文不完全一致属于预期。
- 1.3 DMAT：notebook 和 trace 包对不上，有两处：
  1. `dmat.py` 的参数要求不带扩展名，它会自己拼上 `.dmat` 和 `.json`。正确的命令是 `python dmat/dmat.py dmat/fig1`。
  2. trace 包里没有 `fig10a/b/c.dmat`，只有 `2.454591`、`3.840442`、`6.099165` 三个 `.dmat`，而且都没有对应的 `.json`。所以这三个只能用 `dmat_no_info.py` 画，图上没有张量名称图例。
     包里的 `2.454591.png` 和 `6.099165.png` 是作者原图，重画后像素平均差约 0.03，基本一致；`3.840442` 没有原图。
     这三个 trace 分别对应 Fig.10 的哪一张，还需要拿论文图来对照确认。
  - Fig.1 用 `dmat.py dmat/fig1` 画，有 Q/K/V 图例，和原图的像素平均差为 0.028。
- 1.4 Table 2（第一个数是 slowdown，第二个是额外寄存器数）：
  - `cutlass_op/overhead.py` 可以在任意目录直接运行：
    gemm：block_sched 0.91/4，gmem_bytes 0.91/4，tensorop_count 0.92/2，dmat 4.20/4
    gemm-streamk：0.92/12，0.90/14，0.91/0，5.60/10
    conv：0.99/0，0.99/1，0.99/0，5.30/1
  - `pytorch_op/overhead.py` 用的是 `os.listdir(".")`，必须 `cd` 进它自己的目录才能运行。在 `static/` 下运行会去读 `max_mem/`，然后报错。
    sum、softmax、layernorm、batchnorm、pool、embedding、gather 这 7 个 op 的结果都已输出。dmat 的 slowdown 在 4.5 到 13.2 之间，其余探针在 0.96 到 1.39 之间。
  - `triton_op/overhead.py` 在原始 zip 里就是 0 字节的空文件。我新写了 `repro_scripts/op_overhead.py`，逻辑和 pytorch 版相同，只多了一处：flashattnv2 的日志里没有 `impact` 字段，就用 `kernel/original` 代替。在 gmm 的日志上验证过，这两个值相等。
    用它跑 pytorch_op，输出和原脚本完全一致。triton 的结果：gmm/dmat 6.76/0，flashattnv2/dmat 1.37/8。
- 1.5 Fig.11：notebook 里的单元格已导出为 `repro_scripts/fig11_max_mem.py`，在 `static/` 下运行。
  dmat 探针的显存开销最大：resnet-bs32 原始 562MB，探针 7.6GB；llama8b-bs32 原始 16.4GB，探针 1.45GB。block_sched、gmem_bytes、tensorop_count 只用了几 MB 到 100MB。
- 1.6 Fig.12：导出为 `repro_scripts/fig12_exposed_latency.py`，图存为 `static/exposed_latency/*_repro.png`。
  探针顺序是 thr_sched、tensor_count、gmem_bytes，下面每组三个数依次对应这三个探针，前面是 NCU 的 slowdown，后面是 Neutrino 的：
  attn：NCU 3.6/5.68/6.59，Neutrino 1.14/2.16/1.94
  gmm：5.47/9.12/14.75，1.05/1.11/1.10
  conv：7.86/13.02/19.14，1.33/4.60/4.59
  gemm：16.37/29.1/22.85，1.48/2.71/2.79
- 1.7 Fig.13：需要先装 `tqdm`（已装）。原来的 13c/13d/13d-sub 图备份在 `/tmp/ws_orig/`，13a/13b 已重新生成。
- 1.8：上面这些数要和论文 Table 2、Fig.11 和 Fig.12 的柱上标注逐项对比，这一步需要论文 PDF。

### 2026-11-26 torch
- 2.2：wheel 装上了，版本是 `torch-2.5.0a0+git32f585d`，mkl 2024.0 也装好了。但是 `import torch` 失败，缺 `libmpi_cxx.so.40`。
  用 `ldd` 查出 conda env 里缺这几个库：`libmpi.so.40` 和 `libmpi_cxx.so.40`（OpenMPI 4.x）、`libcudnn.so.9`、`libnuma.so.1`。cublas 之类的 CUDA 库在 env 里都有。
- 2.2 修复过程：
  1. 用 conda-forge 安装 `openmpi=4.1`（4.1.6）、`cudnn=9`（9.10.2）、`libnuma`、`cuda-version=12.6`。安装前做过 dry-run，确认只新增包，CUDA 12.6 没有被改动。
  2. openmpi 4.1.x 的 conda 包里都没有 `libmpi_cxx`（4.1.2、4.1.4、4.1.5、4.1.6 都查过），只有 pkgs/main 的 openmpi 4.0.2 带这个库。
     把 4.0.2 包里的 `libmpi_cxx.so.40.20.1` 单独解出来，复制到 `torch/lib/libmpi_cxx.so.40`，没有替换 env 里的 openmpi。
     用 nm 核对过：torch 需要的 C++ MPI 符号只有 `MPI::Win::Free`、`MPI::Comm::Comm`、`MPI::Datatype::Free`，这个库都提供。
  3. wheel 的 RUNPATH 写的是作者机器上的路径（如 `/home/huangs0/anaconda3/lib`、`cuda-12.4`），所以加了 `$CONDA_PREFIX/etc/conda/activate.d/neutrino_torch_libs.sh`，激活环境时把 `$CONDA_PREFIX/lib` 加进 `LD_LIBRARY_PATH`，deactivate.d 里有对应的恢复脚本。
  4. 这个 wheel 是用 NumPy 1.x 编译的，所以把 numpy 降到 1.26.4，pandas 和 matplotlib 也相应降到 2.2.3 和 3.9.4，`pip check` 没有报冲突。降级后重跑 Fig.12，输出没有变化。
  验证结果：torch `2.5.0a0+git32f585d`，CUDA 12.4，cuDNN 9.10.2，GPU 是 A100。matmul、sdpa、conv、torch 与 numpy 互转都正常，triton 3.1.0 也正常。
  Jupyter kernel `fjq_neutrino` 的 kernel.json 已加上 env：LD_LIBRARY_PATH、PATH 和 CONDA_PREFIX，在 notebook 里也能直接 import torch，也能调用 neutrino 命令。

### 2026-11-26 动态评估
- 3.1 block_sched：notebook 里有个错误，单元格写的是 `block_sched/memset.py`，执行的却是 `block_sched/raw.py`。我把 `torch.zeros((4096,4096), fp16)` 写进了 `raw.py`。
  `neutrino -p block_sched` 跑了 5 次，结果都是 32768 个 block，单个 block 运行约 542k cycle。调度开销 4 次在 71.0k 到 73.4k cycle 之间，1 次是 107k。
  静态 trace 的结果是运行 606k、调度 140k。动态测出来的调度开销只有它的一半左右。README 说这一节的原始 trace 已经丢了，作者自己后来重跑也只能得到相近的数，所以比例差异可以接受。环境验证通过。
  后面的优化对比（memset、persistent kernel）需要 nsys 和 `cuda-python`（`cuda.bindings`），这一步还没做。
- 3.2 dmat（进行中）：把 notebook 里的单元格导出成了 `dynamic/dmat/{common,fig1,fig10a,fig10b,fig10c}.py`。
  - notebook 写的是 `neutrino -t dmat`，但当前 CLI 没有 `-t` 参数，改用 `-p dmat`。
  - `common.py` 第 177 行 `BLOCK_N=BLOCK_N` 后面少了逗号，导致 Fig.1 和 10A 第一次运行时 SyntaxError，已经补上，正在重跑。
  - Fig.10B（FlashAttn，`-k flash`）：48 秒跑完，trace 4.3G，4129 个 page，max_clock 806k。图在 `dmat/trace/Nov26_195955_49312/result/6.176759.png`。
  - Fig.10C（mem-efficient，`-k fmha`）：trace 13G，4096 个 page，max_clock 2.94M。图在 `dmat/trace/Nov26_200043_50554/result/7.697984.png`。
- 其余几节：`dynamic/cutlass` 建了软链接，指向 `../cutlass`，因为各节脚本按 `../cutlass/...` 找 CUTLASS 程序。
  按顺序执行的脚本是 `repro_scripts/run_dynamic.sh`，日志在 `dynamic/logs/`。
  max_mem 用 `repro_scripts/max_mem_collect.py` 采集，结果写到 `max_mem/results/`。原 notebook 单元格会把 stderr 的每一行都当成 trace 路径去解析，这里改成只认 `[info] trace in` 开头的行，trace 用移动而不是复制，省磁盘。
- 3.5 exposed_latency：受阻。`ncu` 报 ERR_NVGPUCTRPERM，驱动设置了 RmProfilingAdminOnly=1，当前用户没有 sudo 权限。NCU 对照列要等管理员开放权限，Neutrino 部分可以单独跑。
- 磁盘：共享盘只剩约 188G。DMAT 的 trace 每个 4 到 13G，要留意空间。
- 3.2 dmat 重跑结果（补逗号之后）：
  - Fig.1（`-k attn`，BLOCK_M=128、BLOCK_N=64、8 warps）：trace 4.3G。采集正常结束，但 neutrino 没有自动调用 dmat 分析，result 下只有 `.bin`，没有生成图，stdout 也是空的，原因还没查到。
    手动运行 `python $CONDA_PREFIX/lib/python3.11/site-packages/neutrino/tools/dmat.py trace/Nov26_200354_54076/result/8.613146.bin`，44 秒生成了 png。4129 个 page，max_clock 1.15M。
    图上 Q、K、V、Out、M 五个张量都有图例。K 和 V 在整个 kernel 期间都被反复读取，Out 的写入集中成几段，和论文 Fig.1 描述的访存形态一致。
  - Fig.10A（`-k attn`，BLOCK_M=64、4 warps）：trace 8.5G，自动出图，`dmat/trace/Nov26_200412_54332/result/4.987902.png`，max_clock 约 1.34M。
  - 四张 DMAT 图都已拿到，3.2 完成。dmat 的 trace 一共占 30G（4.3G + 8.5G + 4.3G + 13G）。出图后这些 `.bin` 可以删掉，删之前先问用户。

### 2026-11-26 静态结果与论文对比（论文：`../paper/paper.pdf`）
- 编号对照：artifact 里的编号和论文正式版对不上，下面统一用论文编号。
  - artifact Fig.10 → 论文 Fig.11
  - artifact Fig.11 → 论文 Fig.12
  - artifact Fig.12 → 论文 Fig.13
  - artifact Fig.13 → 论文 Fig.14
  - artifact Table 2 → 论文 Table 3
  - Sec 4.5 的 block_sched 例子在论文 §4.6。
- 论文 Fig.12（显存）：8 个模型、4 个探针的 probe 显存都和论文柱上标注一致。
  例：resnet dmat 7.08GB，llama8b-bs256 dmat 5.50GB，llama1b block_sched 224KB。
  原始显存方面，只有 mamba 对不上：脚本算出 5.57GB，论文标的是 2.99GB。其余 7 个模型误差在 5% 以内。
- 论文 Table 3（slowdown 和额外寄存器）：
  - PyTorch 的 7 个 op（BN 和 LN 取平均对应 Batch/LayerNorm）在 4 个探针上的 slowdown 都和论文一致，误差在 ±0.0001 以内。寄存器也一致，只有 sum/tensorop_count 有出入：slowdown 1.0277，论文 1.0390。
  - CUTLASS 和 Triton 的数和论文不一样，这在 README 的预期里：README 说这部分的原始 trace 丢了，trace.zip 里放的是作者后来重新采的。
    - 轻量探针：GEMM 和 Stream-K 是 0.90–0.92，论文 0.99–1.005。重采的数据里出现了约 9% 的加速，论文 §8 和附录 K 讨论过这种加速现象。
    - dmat：GEMM 4.20，论文 8.89；Stream-K 5.60，论文 10.37；Conv 5.30，论文 2.75；GMM 6.76，论文 8.36；FlashAttn 1.37，论文 2.94。
    - trace.zip 里 Triton 只有 dmat 数据，没有轻量探针的数据。
- 论文 Fig.13（暴露延迟）：notebook 的作图代码按 kernel/original 计算比值，但 csv 里原本就有 neutrino 和 ncu 的总延迟列，直接用总延迟除以 original 就能和论文比对：
  - Conv2D：ncu 7.86 / 13.02 / 19.14，论文 7.86 / 13.02 / 19.14，完全一致。neutrino 1.33 / 4.60 / 4.59，论文一致。
  - GEMM：ncu 16.37 / 29.10 / 22.85，neutrino 1.48 / 2.71 / 2.79，都和论文一致。
  - FlashAttn：ncu 3.60 / 5.68 / 6.59，论文 2.31 / 5.69 / 4.76；neutrino 1.14 / 2.16 / 1.94，论文 1.39 / 2.38 / 2.56。只有 tensorop_count 的 ncu 一致，其余对不上。
  - GMM：ncu 5.47 / 9.12 / 14.75，论文 3.47 / 13.10 / 7.97；neutrino 1.05 / 1.11 / 1.10，论文 1.36 / 1.38 / 1.42。也对不上。
  - 结论：CUTLASS 的两项完全复现，Triton 的两项是重采的 trace，数值不同。但"Neutrino 的暴露延迟远小于 NCU"这一结论在 4 个 workload 上都成立。
- 论文 Fig.11（DMAT）：论文图注写明是在 RTX3080 上采的，本机是 A100，所以只能比形状。
  - `6.099165`：上方有一片空白区，读取是按列分开的，和 11b（FlashAttn-v1，结构化空洞和离散空洞）的形态一致。
  - `2.454591`：三个张量的读取都很密，右侧有拖尾，和 11c（Memory-Efficient Attention）一致。
  - `3.840442`：读取呈非常规整的竖条纹，和 11a（shared block，无结构、有拖尾）不像，和哪个 panel 对应还不确定。
  - Fig.1 的形态（K/V 规整、exclusive block）和论文 Fig.1A 一致。
- §4.6 block_sched：论文是 Exec 680869、Sched 142674，调度约占 20%。
  静态 trace：606207 / 139855，约 23%。
  动态 A100 重跑：约 542k / 71k，约 13%，5 次里有 1 次是 107k。量级相同，比例偏低。

### 2026-11-26 动态 kernel_overhead（论文 Table 3）与 warp_sched（论文 Fig.14）
- 3.3：`main.py` 运行 909 秒，正常退出。原始输出在 `dynamic/logs/kernel_overhead_result.txt`。
  - `dynamic/kernel_overhead/overhead.py` 有两处问题，我新写了 `repro_scripts/overhead_dynamic_filtered.py` 重新统计，结果在 `logs/kernel_overhead_result_filtered.txt`：
    1. 它没有跳过首次启动，而首次启动包含 JIT，prologue 大于 100ms，单次 impact 能到 144 倍。静态脚本里是有这个过滤的。
       例如 sum/block_sched 不过滤是 2.01，过滤后是 1.11；embedding/block_sched 从 1.88 降到 1.01。
    2. dmat 在 process.log 里有三次 ptxas 输出，顺序是 probed、pruned、countd。脚本的公式 `(u1-u2)-(u0-u2)` 算出来是 pruned 减 probed，符号反了，所以 dmat 的额外寄存器全是负数。
       按文件名重新统计 probed 减 pruned 的结果在 `logs/dmat_regs_labeled.txt`：
       gemm -2，streamk 0，conv +1，gmm +2.5，attn +2.5，norm +6，softmax +8，sum +7，pool +2，embedding +3，gather +2。
       论文的数是 gemm +1，streamk +6，conv +28，gmm +516，flashattn +1.5，norm +4.67，softmax +8，sum +8.67，pool +4，embedding +6，gather +6。
       PyTorch 的 op 量级接近；论文里 Conv 和 GMM 的 dmat 发生了寄存器溢出（spill），这次 A100 上没有出现。
  - 过滤后的 slowdown 和论文对比：
    - 轻量探针（block_sched、gmem_bytes、tensorop_count）：33 项平均 1.065，论文 1.04。额外寄存器平均 4.38，论文 3.78。
      - CUTLASS：gemm 0.98–0.99（论文 0.987–1.0），streamk 0.996–1.001（论文 1.002–1.005），conv 1.02–1.07（论文 1.03–1.11）。复现得很好。
      - Triton：gmm 的 block_sched 1.004，但 gmem_bytes 和 tensorop_count 是 1.21，论文约 0.98。attn 也是 1.01 / 1.22 / 1.22，论文 1.0 / 1.026 / 1.026。
      - PyTorch：softmax 1.003–1.005（论文 1.0），embedding 1.00（论文 1.0）。pool 的 gmem 是 1.09，论文 1.39，反而更低。sum 1.10（论文 1.04–1.07），norm 1.08–1.11（论文 1.03–1.10）。
    - dmat：平均 15.0，论文 7.12。gemm 9.96（论文 8.89），streamk 11.74（论文 10.37），conv 2.48（论文 2.75），gmm 5.93（论文 8.36），attn 3.21（论文 2.94），sum 7.80（论文 4.46），embedding 16.1（论文 9.12），gather 13.0（论文 5.57），norm 13.1（论文 5.44），pool 24.1（论文 7.26），softmax 57.6（论文 13.16）。
      CUTLASS 和 Triton 接近论文，PyTorch 小算子的 dmat 偏大 2 到 4 倍。附录 I 提到 dmat 的开销取决于访存指令占比和 kernel 时长，这些小 kernel 只有几十微秒，对共享盘的写入速度比较敏感（附录说的是 trace 落盘的 I/O），这可能是偏大的原因，还没有验证。
- 3.6 warp_sched：`main.py` 23 秒跑完，生成了 exclusive_sched、shared_sched（各 4.7MB）和 shared_acc（517MB）三个 trace。
  notebook 里的 Fig.13b 单元格调用的是 fig13a.py，这是 notebook 自己的错误，我改用 fig13b.py。图在 `dynamic/warp_sched/fig13{a,b,c,d,d-sub}.png`。
  和论文 Fig.14 对比：
  - exclusive block 的延迟 CDF 很陡，集中在约 2.1–2.3e5 cycle，和论文一致。
  - shared block 的 CDF 在约 4.2e5 处有一段长拖尾，和论文一致。
  - 13c/13d 的 TFLOP/s 也是先慢后快两段，和论文 Fig.14C/D 形态一致。

### 2026-11-26 动态 max_mem（论文 Fig.12），进行中
- 对比脚本：`repro_scripts/compare_max_mem.py <base>`，`<base>` 可以填静态目录或动态目录。
- resnet-bs32 和 sd-bs1 已跑完，16 次运行都 exit=0：
  - 原始显存：resnet 536MB（论文 562MB），sd 2.12GB（论文 2.11GB）。
  - dmat：resnet 7.08GB，sd 1.78GB，都和论文完全一致。
  - 轻量探针偏大：block_sched 7.63MB（论文 resnet 6.1MB，sd 3.1MB）；gmem_bytes 和 tensorop_count 122MB（论文 98MB 和 50MB）。
  - 原因已查清：最大值来自 inductor 基准测试里清 L2 缓存的 kernel，不是模型本身的 kernel。
    `compiled/*.py` 里 `benchmark_gpu(..., fast_flush=True)` 每次会调用一个 `vectorized_elementwise_kernel<FillFunctor<int>>`，grid=125000，block=128。
    - block_sched 按 warp 记录，每个 warp 16B，共 125000×4×16 = 8,000,000B，即 7.63MB。
    - gmem_bytes 按线程记录，每个线程 8B，共 125000×128×8 = 128,000,000B，即 122MB。
    - 静态 trace 的 event.log 里，这个 kernel 是 `[jit] python failed`，即没有插桩、没被计入，所以作者的最大值来自模型 kernel 本身。
      更正（11-30）：`python failed` 既可能是编译失败，也可能是被 `-k`/`--filter` 主动过滤（见 `neutrino/probe/cuda.py` 第 724–735 行，两者都是 exit(1)）。作者 trace 没有保留 kernel 目录，所以无法确认是哪一种。在我们的环境里它插桩成功了，最大值就被它抬高了。
    - 结论：模型 kernel 部分和论文一致，差异只来自基准测试框架。dmat 的最大值本来就来自模型 kernel，所以不受影响。
- mamba-bs32 跑完，8 次都 exit=0。dmat 2.45GB，和论文一致。轻量探针 7.63MB / 122MB，和前面一样是被清 L2 的 kernel 抬高的。
  原始显存 5.57GB，论文标的是 2.99GB。静态 trace 用同一套脚本也算出 5.57GB，说明是论文作图时标注或取值的问题，复现本身没有偏差。
- 21:05 时完成 20/96 次运行，无失败，正在跑 llama1b。剩余磁盘 171G。
- llama1b-bs32 跑完，12 次都 exit=0：
  - 原始显存 2.57GB，和论文一致。
  - dmat 3.92GB，论文 759MB，相差约 5 倍。
    原因和轻量探针偏大是同一类：最大值来自 `DistributionNormal`（`rand_strided` 初始化随机输入用的 kernel，grid=864×256），单次占 4.2GB。
    这个 kernel 在作者的静态 trace 里是 `[jit] python failed`，没有插桩成功，所以作者记录的最大值是 `triton_tem_fused__to_copy_mm_23` 的 796,213,248B，也就是论文的 759MB。
    我们动态 trace 里这个 Triton kernel 也正好是 796,213,248B，逐字节相同。
  - 轻量探针 7.63MB / 122MB（论文 224KB / 3.5MB），同样是被清 L2 的 fill kernel 抬高的。
- 小结：只看模型本身的 kernel，max_mem 能和论文完全复现。差异都来自基准测试框架里的辅助 kernel，包括清 L2 用的 fill 和随机输入用的 normal：它们在作者环境里插桩失败，在我们这里插桩成功了。
  后续可以考虑：按 notebook 里 kernel_overhead 的做法，加 `--filter distribution:FillFunctor` 再跑一遍，这样和论文是同口径对比。
- llama3b-bs32 跑完，16 次都 exit=0：
  - 原始显存 6.29GB，和论文一致。
  - dmat 按全部 kernel 统计是 5.87GB，最大值来自 `DistributionNormal`。去掉 Distribution 和 FillFunctor 之后，最大值是 `triton_tem_fused__to_copy_mm_23` 的 1,124,548,608B，即 1.047GB，论文 1.05GB，一致。
  - 轻量探针 7.63MB / 122MB，论文 384KB / 6MB，原因同上。

### ⏸ 2026-11-26 21:41 按用户要求暂停
- 已完成：max_mem 跑了 resnet、sd、mamba、llama1b、llama3b 共 48/96 次，没有失败。结果在 `dynamic/max_mem/results/`。
- 已停止：`run_dynamic.sh` 驱动脚本、`max_mem_collect.py`，以及刚开始的 llama8b-bs32 block_sched 那一次运行（约 15 秒后被杀）。排队中的 exposed_latency 也已取消。GPU 上没有残留进程。
  - llama8b-bs32 的半截输出（一个空结果目录和一个 43M 的 trace）移到了 `dynamic/_aborted/`，没有删除。
- 恢复方法（在 `artifact/dynamic/` 下执行，先 `conda activate fjq_neutrino`）：
  1. max_mem 剩余部分：`python ../repro_scripts/max_mem_collect.py llama8b-bs32 llama8b-bs128 llama8b-bs256`，共 48 次运行。
  2. exposed_latency，只跑 Neutrino 部分：`bash ../repro_scripts/run_dynamic.sh exposed_latency`
  3. 可选：如果想按论文口径统计 max_mem，可以加 `--filter distribution:FillFunctor` 重跑。也可以不重跑，在分析时直接排除这两类 kernel（上面 llama3b 就是这样做的）。
- 待清理（等用户决定）：动态 DMAT trace 共 30G，在 `dynamic/dmat/trace/`。磁盘剩余 170G。

### 2026-11-30 恢复运行
- 磁盘剩余从 170G 降到 88G。`artifact/` 只占 37G，暂停后没有新增文件，所以这部分空间是共享盘上别人用掉的。
- 按暂停时记录的恢复命令接着跑 llama8b 的三个配置，跑完后再跑 exposed_latency（只跑 Neutrino 一侧）。
- llama8b-bs32 跑完，16 次都 exit=0：
  - 原始显存 15.3GB，论文 15.27GB。
  - dmat 去掉辅助 kernel 后为 1,452,883,968B，即 1.35GB，和论文一致，也和静态 trace 逐字节相同。
  - 轻量探针依然是 7.63MB / 122MB，论文是 512KB / 8MB。
  - 注意：我的"排除辅助 kernel"统计法对轻量探针不可靠。它按最近一次 `[jit] read` 的名字来归属 kernel，但已缓存的 kernel 再次执行时不会产生新的 `[jit] read`，这时名字就沿用了上一个，所以清 L2 的 fill kernel 被错记成了 triton kernel。dmat 的结论不受影响，因为它和静态 trace 完全一致。
    如果要按论文口径统计轻量探针，最可靠的办法是用 `--filter distribution:FillFunctor` 重跑。
- llama8b-bs128 跑完，16 次都 exit=0：
  - 原始显存 15.5GB，论文 15.52GB。
  - dmat 去掉辅助 kernel 后为 2,950,692,864B，即 2.75GB，来自 `triton_tem_fused_mm_mul_silu_14`。和论文一致，和静态 trace 逐字节相同。
  - 轻量探针 7.63MB / 122MB，论文 2MB / 32MB，原因同上，是清 L2 缓存的 kernel 被计入了。
- llama8b-bs256 跑完，16 次都 exit=0：
  - 原始显存 16.1GB，论文 16.05GB。
  - dmat 去掉辅助 kernel 后为 5,901,385,728B，即 5.50GB，和论文一致。
  - 轻量探针 7.63MB / 122MB，论文 4MB / 64MB。
- **3.4 max_mem 完成**：96/96 次运行，没有失败，结果共 5.3G，在 `dynamic/max_mem/results/`。
  - 原始显存：8 个模型里 7 个和论文的差距在 5% 以内。mamba 实测 5.57GB，论文标 2.99GB；用同样方法算作者的静态 trace 也是 5.57GB，所以是论文标注的问题。
  - dmat（只算模型 kernel）：8 个模型都和论文一致。
    resnet 7.08GB、sd 1.78GB、mamba 2.45GB 是直接统计就一致的；llama1b、llama3b、llama8b 三个 batch 去掉辅助 kernel 后和论文逐字节相同。
  - 轻量探针：8 个模型都被清 L2 缓存的 FillFunctor kernel 统一抬到 7.63MB / 122MB。作者 trace 里这个 kernel 没有插桩（记为 python failed，原因无法确认），所以论文的数里没有它。
    论文的结论"轻量探针比原始显存小至少一个数量级"在我们的数据里依然成立：7.63MB 和 122MB 相对 0.5 到 16GB 的原始显存都小 1 到 2 个数量级。

### 2026-11-30 动态 exposed_latency（论文 Fig.13，只跑 Neutrino 一侧）
- 12 次运行都 exit=0，耗时 184 秒。
- 汇总脚本是 `repro_scripts/exposed_latency_summary.py`：取每次 launch 的中位数，跳过首次 JIT；original 用 raw.log 里 workload 自己报的未插桩时间。输出 `dynamic/exposed_latency/*_dynamic.csv`，列格式和静态 csv 相同，ncu 列留空。
- Neutrino 总暴露延迟 ÷ original，依次为动态 / 论文 / 静态 trace：
  - attn：1.60 / 1.39 / 1.14，1.87 / 2.38 / 2.16，1.84 / 2.56 / 1.94
  - gmm：16.68* / 1.36 / 1.05，1.81 / 1.38 / 1.11，1.54 / 1.42 / 1.10
  - conv：1.49 / 1.33 / 1.33，3.42 / 4.60 / 4.60，4.03 / 4.59 / 4.59
  - gemm：5.76 / 1.48 / 1.48，9.70 / 2.71 / 2.71，7.92 / 2.79 / 2.79
  - 每组三个数依次是 block_sched、tensorop_count、gmem_bytes。
- 分析：
  - 只看 kernel 本身的 slowdown（kernel ÷ original），动态结果是 1.006 到 1.14，很稳定。偏差都来自 epilogue，也就是把 trace 拷回并写盘的时间。
  - *gmm/block_sched 的 16.68x 是一次异常：19 次 launch 里多次 prologue 和 epilogue 达到 30 到 75ms。同样的配置重跑两次，得到 2.00x 和 1.41x，所以那次是共享盘的 I/O 抖动。
  - 共享盘写 8KB 的中位延迟是 0.26ms，本地 /tmp 是 0.05ms，慢 5 倍，max 能到 3.4ms。各 kernel 的 epilogue 都比论文大，和这一点吻合。
  - gemm 偏差最大，原因是 `main.py` 用默认的 2048³（original 0.103ms）。静态 csv 的 original 是 0.73ms，说明作者用的是更大的矩阵。kernel 越短，固定的 epilogue 开销占比越高。
    用 4096³ 重跑（original 0.615ms），三种探针分别是 1.92x、5.70x、2.49x。trace 在 `dynamic/exposed_latency/rerun_gemm4096/`。
  - conv 的形态和论文一致：tensorop_count 和 gmem_bytes 每个线程都要存数据，epilogue 很重；block_sched 很轻。
  - 结论：kernel 的开销复现了，但暴露延迟的绝对值受存储 I/O 影响明显。论文里拿来对比的 NCU 是 2.3 到 29 倍；我们 12 组里有 11 组的 Neutrino 暴露延迟低于论文 NCU 的对应值，例外是 gmm/thr_sched 那次 I/O 抖动。

## 3.7 总汇总（静态 + 动态 vs 论文）
| 论文 | 静态 trace | 动态 A100 实测 |
|---|---|---|
| §4.6 block_sched | 调度约占 23%，论文 20% | 调度约占 13%，量级一致；memset 加速 36%、persistent 加速 27%，论文约 28% |
| Fig.1 / Fig.11 DMAT | 形态一致 | 4 张图的形态一致 |
| Table 3 轻量探针 | PyTorch 逐项一致；CUTLASS 和 Triton 是重采数据，有差异 | 平均 1.065，论文 1.04；CUTLASS 很接近 |
| Table 3 dmat | PyTorch 一致 | 平均 15.0，论文 7.12；CUTLASS 和 Triton 接近，PyTorch 小算子偏大 2 到 4 倍 |
| Fig.12 显存 | 一致（mamba 原始显存是论文标注问题） | dmat 只算模型 kernel，8 个模型一致；轻量探针被 FillFunctor 抬到 7.63MB / 122MB |
| Fig.13 暴露延迟 | CUTLASS 完全一致 | kernel 开销 1.006 到 1.14；epilogue 受共享盘 I/O 影响 |
| Fig.14 warp 调度 | 一致 | exclusive 和 shared 的 CDF 及两阶段吞吐形态一致 |
- 未复现：Fig.13 的 NCU 列，因为 ERR_NVGPUCTRPERM，需要管理员开放性能计数器权限。

### 2026-11-30 §4.6 block_sched 优化对比（之前标为需要 nsys，现已补做）
- 本机没有 nsys 和 cuda-python，所以写了 `repro_scripts/block_sched_opt.py`：
  - cuMemsetD16 直接用 ctypes 调 libcuda，不依赖 cuda-python。
  - 计时用 torch.profiler（CUPTI）测 GPU 端 kernel 时长，和 nsys 的口径相同。同时也用 CUDA event 测了一遍作为对照。
  - 每个变体 warmup 50 次、测量 500 次，取中位数。每次测完都检查张量确实被清零了。
- kernel 时长（profiler），连续跑了 2 次，结果相同：
  - torch.zeros 的 fill kernel：31,840 ns，论文 34,493 ns。
  - cuMemsetD16：20,300 ns，加速 36.2%，论文 24,630 ns（28.6%）。
  - zero_init_persistent（Triton，grid 等于 SM 数）：23,232 ns，加速 27.0%，论文 24,891 ns（27.8%）。
  - 结论：两种优化都复现了，加速幅度和论文一致，persistent kernel 几乎完全吻合。
- CUDA event 口径的结果：persistent 是 46 µs，反而更慢。原因是 event 会把 Triton Python launcher 的 host 端开销也算进去，大约 20 µs。论文用的是 nsys 的 kernel 时长，所以应该以 profiler 的结果为准。

### 2026-12-03 清理 trace、切换到 main 分支
- 按用户要求删除了 4 个动态 DMAT 原始 trace（`dynamic/dmat/trace/*/result/*.bin`，共 30.9G）。同目录下的 `.dmat` 和 `.png` 都保留了，所以图和二次分析数据还在。`artifact/` 从 39G 降到 12G，磁盘剩余从 60G 升到 76G。
- 仓库从 `artifact` 分支切换到上游 `main` 分支（`4a82cd2 update README`），这个分支带 Python Tracing DSL（`neutrino/language/`，`tools/*.py`）。
  - 本地 `main` 是用之前 fetch 到的提交建的。再次 `git fetch` 时因为 GnuTLS 网络错误失败了，upstream 已经设为 `origin/main`。
  - `build.py` 的 conda 头文件路径补丁通过 stash 带到了 main 分支，还没提交。
  - 本次复现的文件都是 untracked，不受切换影响。原 `artifact` 分支保留着，需要时可以 `git switch artifact` 切回去。
  - 注意：`fjq_neutrino` 环境里安装的 neutrino 还是 artifact 版本，没有重装。

### 2026-12-03 清理中间文件，准备在 main 分支上重新复现
- 删除了 `artifact/dynamic/` 下的中间文件，共 80152 个，约 8.5G：
  - 每次运行的 `kernel/` 目录（ptx、bin、kernel.info）、`result/` 里的原始 trace，以及 `.dmat`、`tensor.trace`；
  - Triton 缓存 `cache/`、`_aborted/` 里的 trace、`__pycache__`。
- 保留了所有日志（`event.log`、`process.log`、stdout/stderr、`logs/`），以及图、csv、汇总 txt、`probe.toml` 和脚本。`artifact/` 从 12G 降到 2.9G，磁盘剩余 97G。
  - 注意：`event.log` 和 `logs/` 还在，max_mem 和 exposed_latency 的汇总脚本仍然能用；DMAT 图和 warp_sched 图也还在。
- 删除了仓库里的旧构建产物：`build/`、`.eggs/`、`neutrino/build/`、`neutrino.egg-info/`、`neutrino/src/{signature,unmodified}.c`。
- 用 main 分支的代码重新装进 `fjq_neutrino`：先删掉 site-packages 里的旧 neutrino，再安装，避免残留 artifact 版本的 `engine.py` 和 `*.toml`。
  - 构建时必须先有 `neutrino/build/` 目录，否则 ld 会报 `cannot open output file`。已手动 `mkdir`。
- main 分支冒烟测试（A100）：
  - `block_sched`（DSL）：两次分别是 Running 561877 / Scheduling 73251，Running 562303 / Scheduling 74169。和 artifact 版的约 542k / 71k 一致。
    - 内置工具的 CALLBACK 是相对路径，cli 按 `-p` 的路径去找，所以 `-p block_sched` 找不到，要显式写 `--callback $S/tools/block_sched_callback.py`。
  - `tensorop`（DSL，对应 artifact 的 tensorop_count）：CUTLASS gemm 插桩成功，probe-mem 65536B。
  - `dmat`（DSL）：插桩成功。但 `tools/dmat` 安装后没有执行权限（git 里是 100644），callback 报 PermissionError，已 `chmod +x`。
    另外，callback 要求 trace 目录下有 `tensor.trace`，只有 PyTorch 程序才会生成；CUTLASS 二进制运行时没有这个文件，会报错。
  - `gmem_bytes`（DSL）：在 CUTLASS gemm 上 ptxas 报错 `Arguments mismatch for instruction 'add'`。
    原因：DSL 版对 `cp.async` 也写的是 `nl.bytes`，但 `probe/cuda.py` 只能从 ld/st 的指令名推出字节数，所以 `cp.async` 后面的 `BYTES` 没被替换。artifact 版 TOML 对 cp.async 用的是 `IN2`。这是上游 main 的 bug，含 cp.async 的 kernel（CUTLASS、Triton）都会插桩失败。
  - main 不再兼容 artifact 的旧 TOML 格式：`common.load` 要求有 `[probe.*]` 和 `[map.*]`，所以 `dynamic/` 下的 `kernel_overhead/*.toml`、`exposed_latency/*.toml`、`warp_sched/program_progress.toml` 都会报 `AssertionError: At least a probe and a map`。
- 新发现，影响之前的结果：`dynamic/kernel_overhead/tensorop_count.toml` 和 `dynamic/exposed_latency/tensorop_count.toml` 的内容其实是 gmem_bytes 探针（插在 ld/st/cp.async 上），不是 mma 计数。artifact 分支的 `tools/tensorop_count.toml` 插的是 `mma.sync.aligned`，作者静态 trace 里用的也是这个。
  所以之前动态 Table 3 和 Fig.13 里的 "tensorop_count" 列测的其实是 gmem_bytes。这能解释 Triton 上这两列几乎相同（1.21 / 1.22）。max_mem 用的是内置 `-p tensorop_count`，不受影响。
- 按用户要求继续清理，只保留 md 格式的记录：删除了 `dynamic/` 下所有生成的日志（`*.log`、`*.err`、`*.out`）、汇总 txt（`logs/*.txt`）和每次运行拷贝的 `probe.toml`，共 10018 个文件。
  `dynamic.zip` 里的原始 82 个文件全部保留，`dynamic/` 现在是 13M。之前的数字只保存在本 md 和 `report.md` 里。
  还剩下的生成产物：4 张 DMAT 图、5 张 warp_sched 图、4 个 exposed_latency 的 `*_dynamic.csv`，以及我导出的 `dmat/*.py` 和 `block_sched/raw.py`。

### 2026-12-03 适配新版 neutrino（main），已提交
- 分支 `repro-main`，基于上游 main `4a82cd2`，新增两个提交：`87c682f`（修 neutrino 本身）和 `3da5d9d`（实验脚本和记录）。远端 `fork` = https://github.com/LoveGump/neutrino.git，还没推送。
- neutrino 的修复：
  - cp.async 的 `BYTES` 替换问题：gmem_bytes 原来在 CUTLASS 和 Triton 上编译失败；
  - 构建目录和 conda 头文件路径；
  - dmat 执行权限；
  - 内置工具 callback 的路径解析，以及新增 `--no-callback`；
  - 三个 callback 的崩溃：block_sched 的 SM 下标、gmem_bytes 的 trace 格式、dmat 缺少 `tensor.trace` 和除零；
  - program_progress 原来插在 bra 之后，跳转后执行不到，改成插在 bra 之前。
- 实验脚本：各 `main.py` 和 `repro_scripts` 改成用内置 DSL 工具，`tensorop_count` 对应 `tensorop`。dmat 寄存器差的符号已修正。
- 冒烟测试（A100）：
  - CUTLASS gemm：4 个探针和 callback 全部正常；
  - block_sched：Running 562031 / Scheduling 72641 cycle；
  - Triton gmm：gmem_bytes 1.218、tensorop 1.222、dmat 5.92，唯一失败的是被 `--filter` 排除的 distribution kernel；
  - softmax gmem_bytes：1.002；
  - warp_sched：13a 和 13c/d 图形态正常。
- 下一步：按 block_sched → dmat → kernel_overhead → max_mem → exposed_latency → warp_sched 的顺序逐项重跑。

### 2026-12-03 重跑前清理工作区
- 删掉了上一轮复现的产物，只保留 md：
  - `dynamic/dmat/trace/`（4 张 DMAT 图）、`dynamic/exposed_latency/*_dynamic.csv`、`dynamic/warp_sched/fig13*.png`、`__pycache__`；
  - `static/` 里我生成的 5 张图；
  - 被我重画覆盖的 8 张作者原图，已从 `trace.zip` 恢复。现在 `static/` 和 `trace.zip` 的 1581 个文件逐字节一致。
- 删掉了仓库里的 `build/`、`neutrino.egg-info/`，以及 `/tmp` 下的临时文件和解压目录。
- `.gitignore` 新增两类规则：
  - 大文件和第三方内容：zip、torch wheel、`static/`、`cutlass/`、`paper/`；
  - 实验输出：各实验的 trace 和结果目录、`logs/`、生成的图和 csv。
  实验脚本目录（`kernel_overhead/pt/`、`max_mem/compiled/`）仍然被跟踪。
- 新增 `artifact/rerun.md`，记录本轮的实验清单和进度。
