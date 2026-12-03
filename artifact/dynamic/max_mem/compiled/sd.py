"""Testing Stable Diffusion related

NOTE taken from https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5

$ TORCHINDUCTOR_UNIQUE_KERNEL_NAMES=1 TORCHINDUCTOR_BENCHMARK_KERNEL=1 TORCHINDUCTOR_MAX_AUTOTUNE=1 TORCHINDUCTOR_MAX_AUTOTUNE_
GEMM_BACKEND=TRITON python sd.py
"""
from diffusers import StableDiffusionPipeline
import torch

model_id = "runwayml/stable-diffusion-v1-5"
pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16)
pipe.unet = torch.compile(pipe.unet, mode="max-autotune", fullgraph=True)
pipe = pipe.to("cuda")

prompt = "ultimate answer to life the universe and everything"
image = pipe(prompt, num_inference_steps=3, safety_checker = None).images[0]  
    
image.save("answer.png")
