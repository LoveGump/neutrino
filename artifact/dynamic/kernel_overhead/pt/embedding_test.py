import operator_benchmark as op_bench

import torch
import numpy

embedding_short_configs = op_bench.cross_product_configs(
    num_embeddings=[20000, 40000],
    embedding_dim=[8192, 16384],
    input_size=[1024, 2048],
    device=["cuda"],
    tags=["short"],
)

class EmbeddingBenchmark(op_bench.TorchBenchmarkBase):
    def init(self, num_embeddings, embedding_dim, input_size, device):
        self.embedding = torch.nn.Embedding(
            num_embeddings=num_embeddings, embedding_dim=embedding_dim
        ).to(device=device)
        numpy.random.seed((1 << 32) - 1)
        input = torch.tensor(
            numpy.random.randint(0, num_embeddings, input_size), device=device, dtype=torch.int64
        ).long()
        self.inputs = {"input": input}
        self.set_module_name("embedding")

    def forward(self, input):
        return self.embedding(input)


op_bench.generate_pt_test(embedding_short_configs, EmbeddingBenchmark)
# op_bench.generate_pt_gradient_test(embedding_short_configs, EmbeddingBenchmark)

if __name__ == "__main__":
    op_bench.benchmark_runner.main()
