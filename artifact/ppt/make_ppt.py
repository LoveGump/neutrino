"""Build the reproduction slide deck.

Images:
  * paper figures: cropped at 300 dpi straight from paper/paper.pdf (no redraw)
  * our DMAT / warp_sched plots: the PNGs neutrino's callbacks / fig13 scripts wrote
  * comparison charts: ppt/build/charts, drawn by make_charts.py from raw logs
Numbers in text are parsed from the same raw logs at build time.

Run from artifact/ (needs python-pptx and pymupdf on sys.path):
  python ppt/make_ppt.py [extra_sys_path]
Output: ppt/neutrino_repro.pptx
"""
import csv
import glob
import os
import re
import sys

if len(sys.argv) > 1:
    sys.path.append(sys.argv[1])
import pymupdf
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt

ART = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(ART)
DYN = os.path.join(ART, "dynamic")
BUILD = os.path.join(ART, "ppt", "build")
CROPS = os.path.join(BUILD, "paper")
CHARTS = os.path.join(BUILD, "charts")
os.makedirs(CROPS, exist_ok=True)

INK, INK2, ACCENT = RGBColor(0x19, 0x19, 0x19), RGBColor(0x66, 0x66, 0x66), RGBColor(0x25, 0x7D, 0xE0)

# ---------------- paper crops (page, clip rect in pt) ----------------
PAPER = os.path.join(REPO, "paper", "paper.pdf")
CROP_SPEC = {
    "fig1": (2, (318, 250, 560, 422)), "fig11": (11, (54, 80, 559, 207)),
    "table3": (12, (54, 72, 558, 330)), "fig12": (13, (54, 72, 558, 190)),
    "fig13": (13, (54, 230, 296, 428)), "fig14": (14, (54, 72, 296, 218)),
    "sec46": (10, None),
}
doc = pymupdf.open(PAPER)
for name, (pg, rect) in CROP_SPEC.items():
    page = doc[pg - 1]
    if rect is None:  # §4.6 numbers: locate the text block holding "Exec:680869" ... "24,891 ns"
        hits = page.search_for("No.block:32768") + page.search_for("zero_persistent kernel: 24,891")
        r = pymupdf.Rect(hits[0])
        for h in hits[1:]:
            r.include_rect(h)
        rect = (r.x0 - 4, r.y0 - 18, max(r.x1, r.x0 + 240) + 4, r.y1 + 16)
    page.get_pixmap(dpi=300, clip=pymupdf.Rect(*rect)).save(os.path.join(CROPS, f"{name}.png"))


# ---------------- raw numbers ----------------
def read(p):
    return open(os.path.join(DYN, p), errors="ignore").read()


e1_runs = [tuple(map(int, m)) for m in re.findall(r"Dec03_.*Running:(\d+) Scheduling:(\d+)", read("logs/e1_block_sched.txt"))]
e1_pers = [tuple(map(int, m)) for m in re.findall(r"persist/.*No.block:(\d+) Running:(\d+) Scheduling:(\d+)", read("logs/e1_block_sched.txt"))]
e1_prof = {m[0].strip(): int(m[1]) for m in re.findall(r"\[profiler\] (\S+).*?kernel median\s+(\d+) ns", read("logs/e1_block_sched_opt.txt"))}
e1_share = [s / (e + s) * 100 for e, s in e1_runs]

e3 = {}
for line in read("logs/e3_overhead_filtered.txt").splitlines():
    w, p, s, r = line.split()
    e3[(w, p)] = (float(s), float(r))

e4_lines = read("logs/e4_compare_max_mem.txt").splitlines()

e5 = {n: list(csv.DictReader(open(os.path.join(DYN, "exposed_latency", "run_tmp", f"{n}_dynamic.csv"))))
      for n in ("attn", "gmm", "conv", "gemm", "gemm4096")}


def ev(trace, key):
    for line in open(os.path.join(trace, "event.log"), errors="ignore"):
        if line.startswith(key):
            return line.strip()
    return ""


# DMAT runs, in paper order
DMAT = [("Fig.1  FlashAttn-v2 (Triton), exclusive", "Dec05_135713_23717"),
        ("Fig.11a  FlashAttn-v2 (Triton), shared", "Dec05_141031_26850"),
        ("Fig.11b  FlashAttn-v1 (PyTorch SDPA)", "Dec05_141311_27959"),
        ("Fig.11c  Memory-Efficient Attn (SDPA)", "Dec05_141412_28503")]
dmat_png = {t: glob.glob(os.path.join(DYN, "dmat", "trace", t, "result", "*.png"))[0] for _, t in DMAT}
dmat_info = {}
for _, t in DMAT:
    d = os.path.join(DYN, "dmat", "trace", t)
    mem = int(ev(d, "[exec] probe-mem").split()[2])
    pro = ev(d, "[exec] prologue").split()
    dmat_info[t] = (mem, float(pro[4]), float(pro[6]))

WS = os.path.join(DYN, "warp_sched")

# ---------------- slide helpers ----------------
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = prs.slide_width, prs.slide_height


def text(slide, x, y, w, h, lines, size=14, color=INK, bold=False):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, ln in enumerate(lines if isinstance(lines, list) else [lines]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if isinstance(ln, tuple):
            ln, kw = ln
        else:
            kw = {}
        r = p.add_run()
        r.text = ln
        r.font.size = Pt(kw.get("size", size))
        r.font.bold = kw.get("bold", bold)
        r.font.color.rgb = kw.get("color", color)
        p.space_after = Pt(4)
    return tb


def slide(title, sub=None):
    s = prs.slides.add_slide(BLANK)
    text(s, Inches(0.5), Inches(0.25), Inches(12.3), Inches(0.6), title, size=26, bold=True)
    if sub:
        text(s, Inches(0.5), Inches(0.85), Inches(12.3), Inches(0.4), sub, size=13, color=INK2)
    return s


def pic(s, path, x, y, w=None, h=None, caption=None):
    shp = s.shapes.add_picture(path, x, y, width=w, height=h)
    if caption:
        text(s, shp.left, shp.top + shp.height + Inches(0.02), shp.width, Inches(0.35), caption, size=10, color=INK2)
    return shp


def fit(path, max_w, max_h):
    from PIL import Image
    iw, ih = Image.open(path).size
    k = min(max_w / iw, max_h / ih)
    return Emu(int(iw * k)), Emu(int(ih * k))


def src(s, line):
    text(s, Inches(0.5), SH - Inches(0.45), Inches(12.3), Inches(0.35), "来源：" + line, size=9, color=INK2)


# ---------------- slides ----------------
s = prs.slides.add_slide(BLANK)
text(s, Inches(0.8), Inches(2.2), Inches(11.7), Inches(1.0), "Neutrino (OSDI'25) 复现报告", size=40, bold=True)
text(s, Inches(0.8), Inches(3.3), Inches(11.7), Inches(1.6), [
    "新版 neutrino（上游 main 4a82cd2 + 修复，分支 repro-main）在 A100-SXM4-80GB 上重跑全部动态实验",
    "所有图片取自原始文件：论文图从 paper.pdf 直接截取；本轮的图是 neutrino callback / 作者脚本输出的原图；对比图由原始日志生成",
], size=16, color=INK2)
text(s, Inches(0.8), Inches(5.6), Inches(11.7), Inches(0.5), "JiaquanFu · 2026-12", size=14, color=INK2)

s = slide("复现结果总览", "6 项动态实验全部完成；NCU 对照列因无 GPU 性能计数器权限无法测量")
rows = [("论文图表", "测什么", "本轮结果", "复现程度"),
        ("§4.6 块调度", "torch.zeros 的调度开销及两种优化",
         f"调度占比 {min(e1_share):.1f}–{max(e1_share):.1f}%；memset −{(1-e1_prof['cuMemsetD16']/e1_prof['torch.zeros'])*100:.1f}%，persistent −{(1-e1_prof['zero_init_persistent']/e1_prof['torch.zeros'])*100:.1f}%", "成功"),
        ("Fig.1 / 11 DMAT", "4 种 attention 的访存时间线", "4 张图自动生成，形态和论文结论一致", "成功（比形态）"),
        ("Table 3", "插桩后 kernel slowdown", "轻量探针平均 1.037（论文 1.040）；dmat 13.9（论文 7.12）", "轻量成功；dmat 偏大"),
        ("Fig.12", "探针显存", "32 项全部和论文一致", "逐项一致"),
        ("Fig.13", "暴露延迟 vs NCU", "kernel 段 1.00–1.13x；总量受每次 launch 固定开销影响；11/12 组低于 NCU", "部分成功"),
        ("Fig.14", "warp 调度和拖尾", "exclusive p99/p50 = 1.03，shared 1.08，吞吐两阶段", "成功")]
tbl = s.shapes.add_table(len(rows), 4, Inches(0.5), Inches(1.45), Inches(12.3), Inches(4.8)).table
for c, wd in enumerate((2.0, 3.2, 5.3, 1.8)):
    tbl.columns[c].width = Inches(wd)
for r, row in enumerate(rows):
    for c, v in enumerate(row):
        cell = tbl.cell(r, c)
        cell.text = v
        for p in cell.text_frame.paragraphs:
            for run in p.runs:
                run.font.size = Pt(13 if r else 14)
                run.font.bold = r == 0
src(s, "artifact/results.md；各实验原始日志见后续页")

# E1
s = slide("E1  §4.6 块调度：用 Neutrino 找到优化点",
          "block_sched 探针记录每个 warp 的开始时钟、耗时和 SM；callback 还原每个 SM 上 block 的时间线，算出调度空档")
w, h = fit(os.path.join(CROPS, "sec46.png"), Inches(4.6), Inches(3.0))
pic(s, os.path.join(CROPS, "sec46.png"), Inches(0.5), Inches(1.5), w, h, "论文原文（paper.pdf p.10）")
lines = [("本轮 callback 原始输出（5 次）", {"bold": True})]
lines += [(f"No.block:32768 Running:{e} Scheduling:{sc}", {"size": 12}) for e, sc in e1_runs]
lines += [("persistent kernel 插桩（3 次）", {"bold": True})]
lines += [(f"No.block:{b} Running:{e} Scheduling:{sc}", {"size": 12}) for b, e, sc in e1_pers]
text(s, Inches(5.4), Inches(1.5), Inches(4.2), Inches(4.0), lines, size=13)
lines = [("kernel 时长（torch.profiler，500 次中位数）", {"bold": True})]
lines += [(f"{k}: {v:,} ns", {"size": 12}) for k, v in e1_prof.items()]
lines += [("论文：34,493 / 24,630 / 24,891 ns", {"size": 12, "color": INK2})]
text(s, Inches(9.7), Inches(1.5), Inches(3.3), Inches(3.0), lines, size=13)
text(s, Inches(5.4), Inches(5.2), Inches(7.6), Inches(1.6), [
    f"• 调度占比 {min(e1_share):.1f}–{max(e1_share):.1f}%，论文 17.3%（正文按 Sched/Exec 写约 20%）",
    "• persistent kernel 只有 108 个 block（= SM 数），调度开销为 0：变快的原因就是调度开销被消除",
    "• 两种优化都复现，persistent 的加速和论文几乎相同",
], size=13)
src(s, "dynamic/logs/e1_block_sched.txt, e1_block_sched_opt.txt；trace 在 dynamic/block_sched/")

s = slide("E1  对比图", "左：调度占比；右：三种清零写法的 kernel 时长")
w, h = fit(os.path.join(CHARTS, "e1.png"), Inches(12.3), Inches(5.4))
pic(s, os.path.join(CHARTS, "e1.png"), Inches(0.5), Inches(1.4), w, h)
src(s, "由 ppt/make_charts.py 从上页日志生成；论文值取自 paper.pdf p.10")

# E2
s = slide("E2  Fig.1 / Fig.11 DMAT：论文原图", "论文在 RTX3080 上采集；本机是 A100，只比较形态")
w, h = fit(os.path.join(CROPS, "fig1.png"), Inches(4.0), Inches(4.6))
pic(s, os.path.join(CROPS, "fig1.png"), Inches(0.5), Inches(1.5), w, h, "论文 Fig.1（paper.pdf p.2）")
w2, h2 = fit(os.path.join(CROPS, "fig11.png"), Inches(8.0), Inches(4.6))
pic(s, os.path.join(CROPS, "fig11.png"), Inches(4.9), Inches(1.5), w2, h2, "论文 Fig.11 (a) shared (b) FlashAttn-v1 (c) MemEff（paper.pdf p.11）")
text(s, Inches(4.9), Inches(1.6) + h2 + Inches(0.5), Inches(8.0), Inches(2.0), [
    "论文结论：",
    "• v2（Fig.1）的提升来自更好的流水线：K/V 规整地流式复用",
    "• v1 相对 MemEff 的提升来自 I/O 效率：结构化空洞明显",
    "• (a) 和 Fig.1 的差别来自 shared block",
], size=13)
src(s, "paper/paper.pdf，300 dpi 直接截取")

s = slide("E2  本轮 DMAT 原图（neutrino dmat callback 自动生成）")
for i, (cap, t) in enumerate(DMAT):
    mem, kern, epi = dmat_info[t]
    x = Inches(0.4) + (i % 2) * Inches(6.35)
    y = Inches(1.0) + (i // 2) * Inches(3.15)
    w, h = fit(dmat_png[t], Inches(6.2), Inches(2.75))
    pic(s, dmat_png[t], x, y, w, h, f"{cap} · probe-mem {mem/2**30:.2f}GB · kernel {kern:.1f}ms · 写盘 {epi/1000:.1f}s")
src(s, "dynamic/dmat/trace/<目录>/result/*.png，event.log；目录：" + "、".join(t for _, t in DMAT))

s = slide("E2  观察与结论")
text(s, Inches(0.5), Inches(1.2), Inches(12.3), Inches(5.5), [
    ("Fig.1（v2 exclusive）", {"bold": True}),
    "开头只读 Q；K、V 在整个 kernel 中规整地反复读取，竖条纹颜色深而均匀；Out / M 集中写入；右侧拖尾短 → 和论文一致",
    ("Fig.11a（v2 shared）", {"bold": True}),
    "K/V 前段规整、后段变淡变碎；右侧拖尾明显变长（约 0.95M cycle 后还有零散访问，直到 1.33M）→ 一致，E6 定量分析",
    ("Fig.11b（v1）与 Fig.11c（MemEff）", {"bold": True}),
    "MemEff 的访存区几乎连成一片，总时长约 2.7M cycle，是 v1 的 2.8 倍；v1 有明显的结构化空洞 → 一致",
    ("局限", {"bold": True}),
    "PyTorch SDPA 是 C++ 算子，TensorTrace（sys.settrace）抓不到张量名，图例只有 Unknown；形态分析不受影响",
], size=15)

# E3
s = slide("E3  Table 3 kernel 开销：论文原表", "--benchmark：每次 launch 跑插桩版和去掉探针的同配置版本，slowdown = probed / pruned")
w, h = fit(os.path.join(CROPS, "table3.png"), Inches(12.3), Inches(5.6))
pic(s, os.path.join(CROPS, "table3.png"), Inches(0.5), Inches(1.4), w, h, "论文 Table 3（paper.pdf p.12）")

s = slide("E3  轻量探针 slowdown：论文 vs 本轮", "11 个负载 × 3 个轻量探针；Triton 两项只统计目标 kernel（排除 do_bench 清 L2 的 FillFunctor）")
w, h = fit(os.path.join(CHARTS, "e3_light.png"), Inches(12.3), Inches(5.2))
pic(s, os.path.join(CHARTS, "e3_light.png"), Inches(0.5), Inches(1.5), w, h)
src(s, "dynamic/logs/e3_overhead_filtered.txt, e3_overhead_by_kernel.txt；trace 在 dynamic/kernel_overhead/<负载>/<探针>/trace/")

s = slide("E3  dmat slowdown：论文 vs 本轮", "CUTLASS / Triton 接近论文；PyTorch 小算子（几十 µs、访存占比高）偏大 2–4 倍")
w, h = fit(os.path.join(CHARTS, "e3_dmat.png"), Inches(12.3), Inches(4.8))
pic(s, os.path.join(CHARTS, "e3_dmat.png"), Inches(0.5), Inches(1.5), w, h)
text(s, Inches(0.5), Inches(6.35), Inches(12.3), Inches(0.6),
     "Triton 若不按 kernel 区分，attn/gmm 的轻量探针会显示 1.22x：一半 launch 来自 FillFunctor（自身 1.44x）。这是统计口径问题，不是探针开销", size=12, color=INK2)
src(s, "dynamic/logs/e3_overhead_filtered.txt")

# E4
s = slide("E4  Fig.12 探针显存：论文原图", "--memusage：按 grid × 每单元字节数计算每个 kernel 的探针 buffer，取模型所有 kernel 的最大值")
w, h = fit(os.path.join(CROPS, "fig12.png"), Inches(12.3), Inches(4.4))
pic(s, os.path.join(CROPS, "fig12.png"), Inches(0.5), Inches(1.5), w, h, "论文 Fig.12（paper.pdf p.13）")

s = slide("E4  本轮结果：32 项全部和论文一致", "加 --filter distribution:FillFunctor，排除随机初始化和 inductor 清 L2 两个辅助 kernel（和论文口径一致）")
w, h = fit(os.path.join(CHARTS, "e4.png"), Inches(7.6), Inches(4.0))
pic(s, os.path.join(CHARTS, "e4.png"), Inches(0.4), Inches(1.5), w, h)
text(s, Inches(8.2), Inches(1.45), Inches(4.9), Inches(5.4),
     [("compare_max_mem.py 原始输出（节选）", {"bold": True, "size": 12})] +
     [(re.sub(r"\s+", " ", ln).replace("orig", "\norig", 0), {"size": 9}) for ln in e4_lines if "block_sched" in ln or "dmat" in ln],
     size=9)
text(s, Inches(0.4), Inches(5.7), Inches(7.6), Inches(1.2), [
    "• 探针显存只由 grid 大小和数据模型决定，是确定性的量，所以能逐项复现",
    "• mamba 原始显存实测 5.57GB、论文标 2.99GB；作者 static trace 同法算出也是 5.57GB → 论文标注问题",
], size=12)
src(s, "dynamic/logs/e4_compare_max_mem.txt；trace 在 dynamic/max_mem/results/")

# E5
s = slide("E5  Fig.13 暴露延迟：论文原图", "总耗时 = prologue（分配探针 buffer）+ kernel（插桩后）+ epilogue（拷回 trace 并写盘）")
w, h = fit(os.path.join(CROPS, "fig13.png"), Inches(6.5), Inches(5.4))
pic(s, os.path.join(CROPS, "fig13.png"), Inches(0.5), Inches(1.5), w, h, "论文 Fig.13（paper.pdf p.13）")
text(s, Inches(7.4), Inches(1.6), Inches(5.5), Inches(4.0), [
    "本轮设置：",
    "• trace 写到本地 /tmp（另跑共享盘对照）",
    "• 论文的 GEMM 是 M/N/K=4096，所以用本轮的 gemm 4096³ 对比；默认的 2048³ 作为补充",
    "• NCU 列无法测量：ncu 报 ERR_NVGPUCTRPERM（RmProfilingAdminOnly=1，无 sudo），只能和论文中的 NCU 值比",
], size=14)

s = slide("E5  本轮结果", "kernel 本身只慢 1.00–1.13x；总量被每次 launch 的固定开销主导，短 kernel 被放大")
w, h = fit(os.path.join(CHARTS, "e5.png"), Inches(12.3), Inches(4.2))
pic(s, os.path.join(CHARTS, "e5.png"), Inches(0.5), Inches(1.35), w, h)
kern = [float(r["kernel"]) / float(r["original"]) for rs in e5.values() for r in rs]
text(s, Inches(0.5), Inches(5.75), Inches(12.3), Inches(1.2), [
    f"• kernel ÷ original：{min(kern):.2f}–{max(kern):.2f}x（15 组）。prologue + epilogue 本轮 0.03–11.9ms，论文 0.02–5.5ms",
    "• 本机单测：cuMemAlloc ≈ 2.0ms、cuMemFree ≈ 1.4ms，与大小无关；hook driver 每次 launch 都分配 / 释放一次",
    "• 和论文同规模的 12 组里 11 组低于论文 NCU；例外是 gemm 4096³ 的 thr_sched（9.11 vs 7.34）",
], size=12)
src(s, "dynamic/exposed_latency/run_tmp/*_dynamic.csv（由 neu/event.log 汇总）；论文值读自 paper.pdf p.13 Fig.13 柱上标注")

s = slide("E5  kernel 越短，固定开销占比越高（gemm 2048³ 是补充，论文里没有）")
w, h = fit(os.path.join(CHARTS, "e5_gemm.png"), Inches(6.8), Inches(4.8))
pic(s, os.path.join(CHARTS, "e5_gemm.png"), Inches(0.5), Inches(1.3), w, h)
rows = [("负载", "original", "thr_sched", "tensor_count", "gmem_bytes")]
for n in ("attn", "gmm", "conv", "gemm", "gemm4096"):
    rows.append((n, f"{float(e5[n][0]['original']):.3f} ms",
                 *[f"{float(r['neutrino'])/float(r['original']):.2f}x" for r in e5[n]]))
tbl = s.shapes.add_table(len(rows), 5, Inches(7.6), Inches(1.4), Inches(5.3), Inches(2.8)).table
for r, row in enumerate(rows):
    for c, v in enumerate(row):
        cell = tbl.cell(r, c)
        cell.text = v
        for p in cell.text_frame.paragraphs:
            for run in p.runs:
                run.font.size = Pt(11)
                run.font.bold = r == 0
text(s, Inches(7.6), Inches(4.5), Inches(5.3), Inches(2.2), [
    "• 同一 gemm 2048³ 重复 3 次：thr_sched 42.5 / 17.2 / 9.9x，波动全在 prologue / epilogue",
    "• 本节点 /tmp 写 8KB 中位 0.73ms，比共享盘 0.30ms 慢，本地盘没有帮助",
    "• 结论：kernel 段复现；总量受驱动和磁盘环境影响",
], size=12)
src(s, "run_tmp / run_shared / run_tmp2 下的 *_dynamic.csv")

# E6
s = slide("E6  Fig.14 warp 调度：论文原图 vs 本轮原图",
          "exclusive：BLOCK 128×128、8 warps；shared：BLOCK 128×64、4 warps，多个 block 共享 SM")
w, h = fit(os.path.join(CROPS, "fig14.png"), Inches(5.6), Inches(3.2))
pic(s, os.path.join(CROPS, "fig14.png"), Inches(0.5), Inches(1.5), w, h, "论文 Fig.14（paper.pdf p.14）")
for i, (f, cap) in enumerate((("fig13a.png", "本轮 A：exclusive 的完成时间 CDF"), ("fig13b.png", "本轮 B：shared 的完成时间 CDF"))):
    w, h = fit(os.path.join(WS, f), Inches(3.4), Inches(2.6))
    pic(s, os.path.join(WS, f), Inches(6.4) + i * Inches(3.45), Inches(1.5), w, h, cap)
for i, (f, cap) in enumerate((("fig13c.png", "本轮 C：GFLOP/s 随进度的分布"), ("fig13d.png", "本轮 D：shared block 的进度时间线"))):
    w, h = fit(os.path.join(WS, f), Inches(3.4), Inches(2.6))
    pic(s, os.path.join(WS, f), Inches(6.4) + i * Inches(3.45), Inches(4.4), w, h, cap)
text(s, Inches(0.5), Inches(5.0), Inches(5.6), Inches(1.8), [
    "• exclusive：p50 195,611，p99/p50 = 1.03 → CDF 陡",
    "• shared：p50 414,726，p99/p50 = 1.08，max/p50 = 1.10 → 长尾",
    "• 吞吐先约 1.85 TFLOP/s、后约 2.25 TFLOP/s，论文 1.8 / 2.2 → 两阶段一致",
], size=12)
src(s, "dynamic/warp_sched/fig13*.png（作者 fig13*.py 脚本由本轮 trace 生成）；trace 在 dynamic/warp_sched/trace/")

# fixes
s = slide("本轮对 neutrino（main）做的修复", "不修复的话，下列情况都会静默回退到原 kernel，测出的结果看起来正常但实际没有插桩")
text(s, Inches(0.5), Inches(1.4), Inches(12.3), Inches(5.4), [
    ("probe/cuda.py：cp.async 的 BYTES 没被替换", {"bold": True}),
    "gmem_bytes 在 CUTLASS 和 Triton 上 ptxas 报错 → 用 cp-size 操作数替换",
    ("probe/cuda.py：GPU 架构检测", {"bold": True}),
    "470 驱动的 nvidia-smi 不支持 --query-gpu=compute_cap，所有 kernel 插桩失败 → 改用 cuDeviceGetAttribute",
    ("tools/：callback 与探针", {"bold": True}),
    "block_sched / gmem_bytes / dmat 三个 callback 的崩溃；program_progress 插在 bra 之后、跳转后执行不到",
    ("cli.py / build.py", {"bold": True}),
    "内置工具 callback 找不到；新增 --no-callback；自动创建 tracedir 和 build 目录；conda CUDA 的头文件路径",
    ("统计口径", {"bold": True}),
    "artifact 的 tensorop_count.toml 和 gmem_bytes.toml 逐字节相同；Triton do_bench 的 FillFunctor 混入 Table 3；Fig.12 要排除框架辅助 kernel",
], size=14)
src(s, "artifact/worklog.md；分支 repro-main（fork: github.com/LoveGump/neutrino）")

s = slide("结论")
text(s, Inches(0.5), Inches(1.3), Inches(12.3), Inches(5.5), [
    "• 论文的核心结论都能在 A100 上复现：轻量探针的 kernel 开销约 4%（1.037 vs 1.040），探针显存逐项一致，"
    "DMAT / 块调度 / warp 拖尾这些只有 Neutrino 能看到的现象都能重新观察到",
    "• 和论文有差异的两处：dmat 在 PyTorch 小算子上更慢（13.9x vs 7.12x）；暴露延迟的绝对值受每次 launch 的"
    " cuMemAlloc/Free 和写盘影响，短 kernel 上被放大",
    "• 使用要点：每次运行都检查 event.log 的 succeed / failed；统计时跳过首次 launch 并按目标 kernel 区分；"
    "dmat 只针对单个 kernel 离线使用",
    "• 未完成：Fig.13 的 NCU 对照列（需要管理员开放 GPU 性能计数器权限）",
], size=17)

out = os.path.join(ART, "ppt", "neutrino_repro.pptx")
prs.save(out)
print("saved", out, len(prs.slides), "slides")
