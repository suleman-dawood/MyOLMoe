# MyOLMoe

A from-scratch reimplementation of [OLMoE-1B-7B](https://huggingface.co/allenai/OLMoE-1B-7B-0924)'s forward pass in PyTorch, buil to understand modern Mixture-of-Experts transformers from the ground up.

## Files

- `olmoe.py` — the model under construction
- `causal.py` — reference generation using the real HF OLMoE model
- `explore.py` — inspect the real weights' tensor names, shapes, and config
- `input.txt` — tiny character-level training corpus for debugging
