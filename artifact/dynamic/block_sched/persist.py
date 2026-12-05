# Persistent zero-fill kernel (dynamic.ipynb / paper Appendix F), for block_sched instrumentation
import torch
import triton
import triton.language as tl

@triton.jit
def zero_init_kernel_persistent(output_ptr, numel, BLOCK_SIZE: tl.constexpr, NUM_SMS: tl.constexpr):
    start_pid = tl.program_id(axis=0)
    num_blocks = tl.cdiv(numel, BLOCK_SIZE)
    blocks_per_sm = num_blocks // NUM_SMS
    if start_pid < num_blocks % NUM_SMS:
        blocks_per_sm += 1
    block_id = start_pid - NUM_SMS
    for _ in range(blocks_per_sm):
        block_id += NUM_SMS
        offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < numel
        tl.store(output_ptr + offsets, tl.zeros([BLOCK_SIZE], dtype=tl.float16), mask=mask)

x = torch.empty((4096, 4096), dtype=torch.float16, device="cuda")
num_sms = torch.cuda.get_device_properties("cuda").multi_processor_count
grid = (min(num_sms, triton.cdiv(x.numel(), 128)),)
zero_init_kernel_persistent[grid](x, x.numel(), BLOCK_SIZE=128, NUM_SMS=num_sms, num_warps=8)
torch.cuda.synchronize()
assert torch.count_nonzero(x).item() == 0
