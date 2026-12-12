# 练习：用 Neutrino 测一个自己写的 GEMM

文件：
- `gemm.cu`：两个 fp32 GEMM kernel，`gemm_naive`（直接读全局内存）和 `gemm_tiled`（16×16 分块，用 shared memory + `__syncthreads`）
- `smem_stat.py`：自定义探针，每个 warp 记录一条：起始时钟、执行周期、全局访存次数、shared 访存次数、barrier 次数、SM 号

## 第 1 步：编译，必须带 PTX
```bash
cd artifact/playground/gemm
nvcc -O3 -gencode arch=compute_80,code=[sm_80,compute_80] gemm.cu -o gemm
cuobjdump -lptx ./gemm        # 能看到 gemm.1.sm_80.ptx 才说明 PTX 嵌进去了
./gemm both 8192 8192 8192 10 # 不插桩先跑一次，记下原始耗时
```
`code=compute_80` 就是嵌入 PTX。只写 `-arch=sm_80` 也会带 PTX；只写 `code=sm_80` 则没有 PTX，Neutrino 无法插桩。

## 第 2 步：用内置工具试一下
```bash
neutrino -p block_sched --tracedir ./trace ./gemm  both 8192 8192 8192 10
```

## 第 3 步：用自定义探针
```bash
neutrino -p ./smem_stat.py --tracedir ./trace ./gemm  both 8192 8192 8192 10
neutrino -p ./smem_stat.py -k tiled --tracedir ./trace ./gemm  both 8192 8192 8192 10  # 只插桩 tiled
neutrino -p ./smem_stat.py --benchmark --tracedir ./trace ./gemm both 8192 8192 8192 10 # 测插桩开销
```

## 第 4 步：检查插桩是否成功
```bash
T=$(ls -d trace/*/ | tail -1)
grep -E "\[probe\] (python|finish)" $T/event.log
```
- 每个 kernel 都应该是 `python succeed`。如果是 `failed` 并带 Traceback，说明插桩失败、跑的是原始 kernel。
- `$T/probe.toml`：DSL 编译出的 PTX 片段
- `$T/kernel/*/probed.ptx`：插桩后的完整 PTX，搜 `%NR` 能看到探针插在哪里

## 第 5 步：读 trace
`$T/result/` 下每次 launch 产生一个 `.bin`。`$T/read.py` 是自动生成的解析器，用法：
```python
import sys; sys.path.insert(0, T)
import read
header, sections, records = read.parse(T + "/result/xxx.bin")
warps = [r[0] for block in records["SmemStat"] for r in block]   # cap=1，每个 warp 一条
```
`header` 里有 grid/block 维度。同一个 kernel 的第一次 launch 包含 JIT 时间，统计时跳过。

## 自己算一下预期值（M=N=K=1024）
- naive：每个线程读 K 次 A、K 次 B，写 1 次 C，所以 gmem_ops = 2K+1 = 2049，没有 shared 访存和 barrier。
- tiled：K/16 = 64 轮，每轮读 2 次全局，2 次 st.shared，16×2 次 ld.shared，2 次 barrier。所以 gmem = 64×2+1 = 129，smem = 64×34 = 2176，barriers = 128。

可以继续思考：两个 kernel 的 elapsed（周期）差多少？各个 SM 上的 warp 数是否均匀？

## DSL 的坑（这次踩到的）
1. **Map 字段要先写 u64，再写 u32**。编译器会把字段按 u64 在前重排（会打印 `[warn] map contents reordered`），但 `save()` 仍然按参数顺序写入，字段会对错位置。
2. **Map 每条记录的大小最好是 16 的倍数**。4 个 u32 会用一条 `st.global.v4.u32` 写出，它要求 16 字节对齐。24 字节的记录会报 `CUDA_ERROR_MISALIGNED_ADDRESS`。
3. **在探针里给寄存器赋常量（如 `x = 0`）**，原版 DSL 会直接丢掉这条语句。已在 `neutrino/language/frontend.py` 修复（编译成 `mov.u64 %NRx, 0`）。
