from transformers import OlmoeForCausalLM, AutoTokenizer
import torch
from safetensors import safe_open
import os
import json

model_path = "/home/suleman/.cache/huggingface/hub/models--allenai--OLMoE-1B-7B-0924/snapshots/6d84c48581ece794365f2b8e9cfb043c68ade9c5/"
config_file = "config.json"

with open(os.path.join(model_path, config_file)) as f:
    configs = json.load(f)

    print(json.dumps(configs, indent=2))