# Custom Neutrino probe: per-warp counts of global loads/stores, shared loads/stores, barriers,
# plus warp start clock and lifetime in cycles. One 32-byte record per warp.
# Keep the record a multiple of 16 bytes: the compiler writes 4 u32 fields with one
# st.global.v4.u32, which needs 16-byte alignment (24 bytes -> CUDA_ERROR_MISALIGNED_ADDRESS).
from neutrino import probe, Map
import neutrino.language as nl

@Map(level="warp", type="array", size=32, cap=1)
class SmemStat:
    # declare u64 fields first: the compiler sorts fields u64-first, but save() writes its
    # arguments in the order given, so any other order silently mislabels the fields
    start: nl.u64
    elapsed: nl.u64
    gmem_ops: nl.u32
    smem_ops: nl.u32
    barriers: nl.u32
    cuid: nl.u32

gmem_ops: nl.u64 = 0
smem_ops: nl.u64 = 0
barriers: nl.u64 = 0
start: nl.u64 = 0
elapsed: nl.u64 = 0

@probe(level="warp", pos="kernel", before=True)
def init():
    gmem_ops = 0
    smem_ops = 0
    barriers = 0
    start = nl.clock()

@probe(level="warp", pos="ld.global:st.global")
def on_gmem():
    gmem_ops += 1

@probe(level="warp", pos="ld.shared:st.shared")
def on_smem():
    smem_ops += 1

@probe(level="warp", pos="bar.sync")
def on_bar():
    barriers += 1

@probe(level="warp", pos="kernel")
def fini():
    elapsed = nl.clock() - start
    SmemStat.save(start, elapsed, gmem_ops, smem_ops, barriers, nl.cuid())
