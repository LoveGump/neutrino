import torch
from neutrino.utils.tensortrace import TensorTrace

torch.manual_seed(42)

with TensorTrace() as t:
    shape = (4, 32, 4096, 64) # batch_size, head_num, seq_len, head_dim
    q = torch.empty(shape, dtype=torch.float16, device="cuda").normal_(mean=0.0, std=0.5)
    k = torch.empty(shape, dtype=torch.float16, device="cuda").normal_(mean=0.0, std=0.5)
    v = torch.empty(shape, dtype=torch.float16, device="cuda").normal_(mean=0.0, std=0.5)
    # dout = torch.randn_like(q) # a random gradient
    causal = False
    sm_scale = 0.5

    with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.FLASH_ATTENTION, ]):
        torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=sm_scale)