"""Test State Space Models like Mamba

NOTE taken from https://huggingface.co/state-spaces/mamba-1.4b-hf
"""

from transformers import MambaForCausalLM, AutoTokenizer
import torch
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# set device
torch.set_default_device('cuda')  # or 'cpu'

tokenizer = AutoTokenizer.from_pretrained("state-spaces/mamba-1.4b-hf")
input_ids = tokenizer("What's the answer to life, universe and everything?", return_tensors="pt")["input_ids"]
input_ids = input_ids.repeat((32, 1))

model = MambaForCausalLM.from_pretrained("state-spaces/mamba-1.4b-hf", torch_dtype=torch.float16)
model.forward = torch.compile(model.forward, fullgraph=True)

out = model.generate(input_ids, max_new_tokens=32)
print(tokenizer.batch_decode(out))