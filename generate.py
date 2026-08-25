#!/usr/bin/env python3

import argparse
import glob
import json
import os
import re
import sys
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download, try_to_load_from_cache

from olmoe import MyOLMoe

MODEL_ID = "allenai/OLMoE-1B-7B-0924"


def resolve_model_dir(model_id):
    cached = try_to_load_from_cache(model_id, "config.json")
    if cached is not None:
        return os.path.dirname(cached)
    return snapshot_download(model_id)

class RealConfig:
    def __init__(self, model_dir):
        with open(os.path.join(model_dir, "config.json")) as f:
            cfg = json.load(f)
        gen_cfg = {}
        gen_path = os.path.join(model_dir, "generation_config.json")
        if os.path.exists(gen_path):
            with open(gen_path) as f:
                gen_cfg = json.load(f)

        self.vocab_size = cfg["vocab_size"]                          # 50304
        self.embed_dim = cfg["hidden_size"]                          # 2048
        self.hidden_dim = cfg["intermediate_size"]                   # 1024 (expert width)
        self.block_size = cfg["max_position_embeddings"]             # 4096
        self.head_size = cfg["hidden_size"] // cfg["num_attention_heads"]  # 128
        self.num_layers = cfg["num_hidden_layers"]                   # 16
        self.head_num = cfg["num_attention_heads"]                   # 16
        self.rope_theta = cfg.get("rope_theta", 10000.0)
        self.num_experts = cfg["num_experts"]                        # 64
        self.active_experts = cfg["num_experts_per_tok"]             # 8
        self.jitter_noise = 0.0                                      # inference: off

        self.eos_token_id = gen_cfg.get("eos_token_id", 50279)


def hf_map(key):
    if key == "model.embed_tokens.weight":
        return "token_embeddings"
    if key == "model.norm.weight":
        return "norm.weight"
    if key == "lm_head.weight":
        return "proj.weight"

    parts = key.split(".")
    if len(parts) >= 5 and parts[0] == "model" and parts[1] == "layers":
        i = parts[2]
        rest = ".".join(parts[3:])
        direct = {
            "input_layernorm.weight": f"blocks.{i}.norm1.weight",
            "post_attention_layernorm.weight": f"blocks.{i}.norm2.weight",
            "self_attn.q_proj.weight": f"blocks.{i}.attention.query.weight",
            "self_attn.k_proj.weight": f"blocks.{i}.attention.key.weight",
            "self_attn.v_proj.weight": f"blocks.{i}.attention.value.weight",
            "self_attn.o_proj.weight": f"blocks.{i}.attention.proj.weight",
            "self_attn.q_norm.weight": f"blocks.{i}.attention.q_norm.weight",
            "self_attn.k_norm.weight": f"blocks.{i}.attention.k_norm.weight",
            "mlp.gate.weight": f"blocks.{i}.moe.router.map.weight",
        }
        if rest in direct:
            return direct[rest]
        m = re.match(r"mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight", rest)
        if m:
            e, kind = m.groups()
            return f"blocks.{i}.moe.experts.experts.{e}.{kind}.weight"

    raise KeyError(f"Unmapped weight key: {key}")


def load_weights(model, model_dir):
    params = dict(model.named_parameters())
    seen = set()
    shards = sorted(glob.glob(os.path.join(model_dir, "model-*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"No safetensors shards in {model_dir}")

    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as f:
            for hf_key in f.keys():
                ours = hf_map(hf_key)
                p = params.get(ours)
                if p is None:
                    raise RuntimeError(f"Mapped to unknown param: {hf_key} -> {ours}")
                p.data.copy_(f.get_tensor(hf_key))
                seen.add(ours)

    missing = set(params) - seen
    if missing:
        raise RuntimeError(f"Architecture mismatch — params never loaded: {sorted(missing)}")

    return sum(p.numel() for p in params.values())

@torch.no_grad()
def sample_next(logits, temperature, top_k, top_p, repetition_penalty=1.0, past_ids=None):
    if repetition_penalty != 1.0 and past_ids is not None and past_ids.numel() > 0:
        seen = torch.unique(past_ids)
        vals = logits[seen]
        vals = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
        logits = logits.clone()
        logits[seen] = vals

    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)

    logits = logits / temperature
    if top_k > 0:
        k = min(top_k, logits.numel())
        v, _ = torch.topk(logits, k)
        logits = logits.masked_fill(logits < v[-1], float("-inf"))
    if top_p < 1.0:
        sorted_logits, sort_idx = torch.sort(logits, descending=True)
        cum = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        keep = cum <= top_p
        keep[..., 0] = True
        sorted_logits = sorted_logits.masked_fill(~keep, float("-inf"))
        logits = torch.zeros_like(logits).scatter_(-1, sort_idx, sorted_logits)

    probs = F.softmax(logits.float(), dim=-1)
    return torch.multinomial(probs, 1)


@torch.no_grad()
def generate(model, cfg, tokenizer, prompt, max_new, temperature, top_k, top_p,
             repetition_penalty=1.0):
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if not ids:
        raise ValueError("Prompt tokenized to nothing — is it empty?")
    if len(ids) > cfg.block_size:
        print(f"WARNING: prompt {len(ids)} tokens > {cfg.block_size}; truncating", file=sys.stderr)
        ids = ids[-cfg.block_size:]

    ids = torch.tensor([ids], dtype=torch.long)
    generated = []
    cache = []
    start = time.time()

    for step in range(max_new):
        logits, cache = model(ids, cache)
        nxt = sample_next(logits[0, -1], temperature, top_k, top_p,
                          repetition_penalty, ids[0]).item()
        generated.append(nxt)
        ids = torch.tensor([[nxt]], dtype=torch.long)

        if nxt == cfg.eos_token_id:
            print(f"\n[hit EOS after {step + 1} tokens]", file=sys.stderr)
            break
        if (step + 1) % 10 == 0:
            elapsed = time.time() - start
            print(f"[{step + 1} tokens, {elapsed:.1f}s, {elapsed / (step + 1):.2f}s/tok]",
                  file=sys.stderr)

    print(f"[total {len(generated)} tokens in {time.time() - start:.1f}s]", file=sys.stderr)
    return tokenizer.decode(generated, skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser(description="MyOLMoe — OLMoE-1B-7B-0924 with our forward pass")
    ap.add_argument("prompt", help="text prompt to continue from")
    ap.add_argument("--model-dir", default=None,
                    help="path to model snapshot (default: resolved from HF cache)")
    ap.add_argument("--max-new-tokens", type=int, default=50)
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.0,
                    help=">1.0 penalizes repeated tokens (e.g. 1.1); 1.0 = off")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    model_dir = args.model_dir or resolve_model_dir(MODEL_ID)
    cfg = RealConfig(model_dir)
    print(f"config: {cfg.num_layers} layers x {cfg.embed_dim} hidden, "
          f"{cfg.num_experts} experts top-{cfg.active_experts}",
          file=sys.stderr)

    torch.set_default_dtype(torch.bfloat16)
    model = MyOLMoe(cfg)
    model.eval()

    n = load_weights(model, model_dir)
    print(f"loaded {n / 1e9:.2f}B params ({n / 1e9 * 2:.1f}GB bf16)", file=sys.stderr)

    print(f"loading tokenizer from {model_dir} ...", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    print(f"\n--- prompt ---\n{args.prompt}\n--- completion ---\n", flush=True)
    completion = generate(model, cfg, tokenizer, args.prompt,
                          args.max_new_tokens, args.temperature, args.top_k, args.top_p,
                          args.repetition_penalty)
    print(completion, flush=True)


if __name__ == "__main__":
    main()
