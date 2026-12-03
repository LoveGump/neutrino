import operator_benchmark as op_bench

import torch
import torch.nn.functional as F


"""Microbenchmarks for layernorm operator."""

layernorm_configs_short = op_bench.cross_product_configs(
    # dims=(
    #     # (1, 8, 16),
    #     # (8, 8, 16),
    #     # (32, 8, 16),
    #     (64, 4096, 2048),
    #     (128, 1024, 4096),
    #     (512, 1024, 2048),
    # ),
    M=[64, 128],
    N=[512, 1024],
    K=[512, 1024, 2048],
    device=["cuda"], 
    tags=["short"],
)


class LayerNormBenchmark(op_bench.TorchBenchmarkBase):
    def init(self, M, N, K, device):
        input = (torch.rand(M, N, K, device=device) - 0.5) * 256
        self.inputs = {
            "input": input,
            "weight": torch.rand(N, K, dtype=torch.float, device=device),
            "bias": torch.rand(N, K, dtype=torch.float, device=device),
            "eps": 1e-5,
        }

    def forward(self, input, weight, bias, eps: float):
        return F.layer_norm(input, input.size()[1:], weight=weight, bias=bias, eps=eps)


op_bench.generate_pt_test(layernorm_configs_short, LayerNormBenchmark)


if __name__ == "__main__":
    op_bench.benchmark_runner.main()
