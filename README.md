# MyOLMoe

A from-scratch reimplementation of [OLMoE-1B-7B](https://huggingface.co/allenai/OLMoE-1B-7B-0924)'s
forward pass in PyTorch, built incrementally to understand modern Mixture-of-Experts
transformers from the ground up.

The approach: start with the simplest possible language model and add one mechanic at a
time — bigram counts → learned logits → MLP → attention → transformer → RMSNorm/RoPE/SwiGLU
→ MoE → KV cache — verifying each step against Hugging Face's reference implementation.

## Files

- `olmoe.py` — the model under construction (currently a character-level MLP)
- `causal.py` — reference generation using the real HF OLMoE model
- `explore.py` — inspect the real weights' tensor names, shapes, and config
- `input.txt` — tiny character-level training corpus

## Status

Learning phase — building toward loading the real OLMoE weights and matching HF logits
within tolerance.
