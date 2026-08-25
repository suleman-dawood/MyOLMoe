import os
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
text = open(os.path.join(_HERE, "input.txt")).read()
characters = sorted(set(text))

active_experts = 2
batch_size = 16
block_size = 32
embed_dim = 64
eval_step = 500
head_num = 8
head_size = embed_dim // head_num
hidden_dim = 256  # MLP/expert intermediate width (4x embed in the toy; 1024 in the real OLMoE)
jitter_noise = 0.01
lr = 0.0001
num_epochs = 10000
num_experts = 8
num_layers = 8
rope_theta = 10000
vocab_size = len(characters)


class Tokenizer:
    def __init__(self, chars):
        self.stoi = {}
        self.itos = {}
        for i, ch in enumerate(chars):
            self.stoi[ch] = i
            self.itos[i] = ch

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)


class OLMoeConfig:
    def __init__(self):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.block_size = block_size
        self.head_size = head_size
        self.num_layers = num_layers
        self.head_num = head_num
        self.rope_theta = rope_theta
        self.active_experts = active_experts
        self.num_experts = num_experts
        self.jitter_noise = jitter_noise

class RMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        inp_dtype = x.dtype
        x = x.float()
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return (self.weight * x).to(inp_dtype)


class CausalAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.head_num = config.head_num
        self.head_size = config.head_size
        self.rope_theta = config.rope_theta

        # attention_bias: false (matches the real model)
        self.query = nn.Linear(config.embed_dim, config.embed_dim, bias=False)
        self.key = nn.Linear(config.embed_dim, config.embed_dim, bias=False)
        self.value = nn.Linear(config.embed_dim, config.embed_dim, bias=False)
        self.proj = nn.Linear(config.embed_dim, config.embed_dim, bias=False)

        self.q_norm = RMSNorm(config.embed_dim)
        self.k_norm = RMSNorm(config.embed_dim)

        half = config.head_size // 2
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, half).float() / half))
        pos = torch.arange(config.block_size).float()
        angles = torch.outer(pos, inv_freq)
        emb = torch.cat((angles, angles), dim=-1)
        self.register_buffer("rope_cos", emb.cos())
        self.register_buffer("rope_sin", emb.sin())

    def forward(self, x, cached_kv=None):
        batch, seq, embed = x.shape

        q = self.q_norm(self.query(x)).view(batch, seq, self.head_num, self.head_size).transpose(1, 2)
        k = self.k_norm(self.key(x)).view(batch, seq, self.head_num, self.head_size).transpose(1, 2)
        v = self.value(x).view(batch, seq, self.head_num, self.head_size).transpose(1, 2)

        past_len = 0
        if cached_kv is not None:
            past_len = cached_kv[0].shape[2]
            q, k = self.apply_rope(q, k, past_len, seq)
            k = torch.cat([cached_kv[0], k], dim=2)
            v = torch.cat([cached_kv[1], v], dim=2)
        else:
            q, k = self.apply_rope(q, k, 0, seq)

        attention = q @ k.transpose(-2, -1) / (self.head_size ** 0.5)
        mask = torch.tril(torch.ones(seq, past_len + seq, dtype=torch.bool, device=x.device),
                          diagonal=past_len)
        attention = attention.masked_fill(~mask, float('-inf'))
        attention = F.softmax(attention, dim=-1, dtype=torch.float32).to(attention.dtype)
        attention = attention @ v

        attention = attention.transpose(1, 2).reshape(batch, seq, embed)
        return self.proj(attention), (k, v)

    @staticmethod
    def rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def apply_rope(self, q, k, start, length):
        cos = self.rope_cos[start:start + length].to(q.dtype)
        sin = self.rope_sin[start:start + length].to(q.dtype)
        q = q * cos + self.rotate_half(q) * sin
        k = k * cos + self.rotate_half(k) * sin
        return q, k

class Router(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.map = nn.Linear(config.embed_dim, config.num_experts, bias=False)
        self.active_experts = config.active_experts
        self.jitter_noise = config.jitter_noise

    def forward(self, x):
        logits = self.map(x)

        if self.training and self.jitter_noise > 0:
            noise = torch.rand_like(logits) * self.jitter_noise
            logits = logits + noise

        probabilities = F.softmax(logits, dim=-1, dtype=torch.float32)  # fp32 like HF
        vals, indices = torch.topk(probabilities, k=self.active_experts, dim=-1)
        return indices, vals.to(logits.dtype), probabilities  # no renormalization (norm_topk_prob: false)

class Experts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.experts = nn.ModuleList([MLP(config, bias=False) for i in range(config.num_experts)])

    def forward(self, index, x):
        return self.experts[index](x)

class MOE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.experts = Experts(config)
        self.router = Router(config)
        self.active_experts = config.active_experts
        self.num_experts = config.num_experts

    def forward(self, x):
        indices, weights, probs = self.router(x)
        batch, block, embed = x.shape
        tokens = batch * block

        if self.training:
            f = torch.zeros(self.num_experts, device=x.device)
            for e in range(self.num_experts):
                f[e] = (indices == e).sum() / tokens
            P = probs.mean(dim=(0, 1))
            self.aux_loss = self.num_experts * (f * P).sum()
        else:
            self.aux_loss = 0.0

        output = torch.zeros_like(x)
        flat_x = x.view(tokens, embed)
        flat_output = output.view(tokens, embed)
        flat_indices = indices.view(tokens, self.active_experts)
        flat_weights = weights.view(tokens, self.active_experts)
        token_positions = torch.arange(tokens, device=x.device).view(tokens, 1).expand(tokens, self.active_experts)

        for e in range(self.num_experts):
            mask = flat_indices == e
            if mask.any():
                rows = flat_x[token_positions[mask]]   # direct gather (no [tokens,K,embed] expansion)
                w = flat_weights[mask]
                contribution = self.experts(e, rows) * w.unsqueeze(-1)
                flat_output.index_add_(0, token_positions[mask], contribution)

        return flat_output.view(batch, block, embed)



class MLP(nn.Module):
    def __init__(self, config, bias=False):
        super().__init__()
        self.up = nn.Linear(config.embed_dim, config.hidden_dim, bias=bias)
        self.gate = nn.Linear(config.embed_dim, config.hidden_dim, bias=bias)
        self.activate = nn.SiLU()
        self.down = nn.Linear(config.hidden_dim, config.embed_dim, bias=bias)

    def forward(self, x):
        x = self.activate(self.gate(x)) * self.up(x)
        x = self.down(x)
        return x

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.moe = MOE(config)
        self.attention = CausalAttention(config)
        self.norm1 = RMSNorm(config.embed_dim)
        self.norm2 = RMSNorm(config.embed_dim)

    def forward(self, x, cached_kv=None):
        attn_out, kv = self.attention(self.norm1(x), cached_kv)
        x = x + attn_out
        x = x + self.moe(self.norm2(x))
        return x, kv

class MyOLMoe(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.token_embeddings = nn.Parameter(torch.randn(config.vocab_size, config.embed_dim))
        blocks = []
        for _ in range(config.num_layers):
            blocks.append(Block(config))
        self.blocks = nn.Sequential(*blocks)
        self.norm = RMSNorm(config.embed_dim)
        self.proj = nn.Linear(config.embed_dim, config.vocab_size, bias=False)

    def forward(self, ids, cache=None):
        use_cache = cache is not None
        x = self.token_embeddings[ids]
        new_cache = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            cached_kv = cache[i] if use_cache and i < len(cache) else None
            x, kv = block(x, cached_kv)
            if use_cache:
                new_cache.append(kv)
        x = self.norm(x)
        return self.proj(x), new_cache

def get_batch(tok_ids):
    start_indices = torch.randint(len(tok_ids) - block_size - 1, (batch_size,))
    x = tok_ids[start_indices[:, None] + torch.arange(block_size)]
    y = tok_ids[start_indices[:, None] + torch.arange(block_size) + 1]

    return x,y

def evaluate(epoch, eval_step, model, vocab_size, tok_ids):
    if epoch % eval_step == 0:
        with torch.no_grad():
            total = 0.0
            for _ in range(50):
                x, y = get_batch(tok_ids)
                logits, _ = model(x)
                total += F.cross_entropy(logits.view(-1, vocab_size), y.view(-1)).item()
        print(f"Eval loss = {total / 50:.4f} at epoch {epoch}")

def main():
    tok = Tokenizer(characters)
    tok_ids = torch.tensor(tok.encode(text))

    model = MyOLMoe(OLMoeConfig())
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(num_epochs):
        current, target = get_batch(tok_ids)
        optimizer.zero_grad()
        logits, _ = model(current)
        loss = F.cross_entropy(logits.view(-1, vocab_size), target.view(-1))
        aux = 0
        for block in model.blocks:
            aux += block.moe.aux_loss
        loss = loss + 0.01 * aux
        loss.backward()
        optimizer.step()

        model.eval()
        evaluate(epoch, eval_step, model, vocab_size, tok_ids)
        model.train()

    print(f"Final Loss: {loss.item()}")


if __name__ == "__main__":
    main()
