from transformers import OlmoeForCausalLM, AutoTokenizer
import torch
from safetensors import safe_open
import os
import json

model_path = "/home/suleman/.cache/huggingface/hub/models--allenai--OLMoE-1B-7B-0924/snapshots/6d84c48581ece794365f2b8e9cfb043c68ade9c5/"
config_file = "config.json"
'''
tensors = {}
for i in range(1,4):
    safetensor = f"model-0000{i}-of-00003.safetensors"
    with safe_open(os.path.join(model_path, safetensor), framework="pt") as f:
        for k in f.keys():
            tensor_slice = f.get_slice(k)
            shape = tensor_slice.get_shape()
            dtype = tensor_slice.get_dtype()
            print(f"Key: {k}, Shape: {shape}, Type: {dtype} \n ---------------------------------------")
'''
with open(os.path.join(model_path, config_file)) as f:
    configs = json.load(f)

    print(json.dumps(configs, indent=2))