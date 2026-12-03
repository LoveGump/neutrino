"""Test Llama Model Structure 

NOTE taken from https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct
NOTE use unsloth/Llama-3.2-1B-Instruct to make it login-free
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# pip install accelerate
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# unsloth's version don't require Huggingface Login
checkpoint = "unsloth/Meta-Llama-3.1-8B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(checkpoint)
# for fp16 use `torch_dtype=torch.float16` instead
model = AutoModelForCausalLM.from_pretrained(checkpoint, device_map="auto", torch_dtype=torch.bfloat16)
model.forward = torch.compile(model.forward, fullgraph=True)

inputs = tokenizer.encode("What's the answer to life, universe and everything?", return_tensors="pt").to("cuda")
inputs = inputs.repeat((32, 1))

outputs = model.generate(inputs,  max_new_tokens=32)

print(tokenizer.decode(outputs[0]))