from transformers import OlmoeForCausalLM, AutoTokenizer
import torch

device = "cpu"

model = OlmoeForCausalLM.from_pretrained(
    "allenai/OLMoE-1B-7B-0924",
    dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
).to(device)
tokenizer = AutoTokenizer.from_pretrained("allenai/OLMoE-1B-7B-0924")

inputs = tokenizer("The capital of France is", return_tensors="pt").to(device)

output = model.generate(**inputs, max_length=64)

print(tokenizer.decode(output[0]))