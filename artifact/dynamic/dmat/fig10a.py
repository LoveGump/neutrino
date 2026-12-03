# Fig. 10A code
import torch
from neutrino.utils.tensortrace import TensorTrace
from common import forward # defined above

BLOCK_M, BLOCK_N, NUM_STAGES, NUM_WARPS = 64, 64, 2, 4

torch.manual_seed(42)

with TensorTrace() as t:
    shape = (4, 32, 4096, 64) # batch_size, head_num, seq_len, head_dim
    q = torch.empty(shape, dtype=torch.float16, device="cuda").normal_(mean=0.0, std=0.5)
    k = torch.empty(shape, dtype=torch.float16, device="cuda").normal_(mean=0.0, std=0.5)
    v = torch.empty(shape, dtype=torch.float16, device="cuda").normal_(mean=0.0, std=0.5)
    # dout = torch.randn_like(q) # a random gradient
    causal = False
    sm_scale = 0.5

    forward(q, k, v, causal, sm_scale, BLOCK_M, BLOCK_N, NUM_STAGES, NUM_WARPS)