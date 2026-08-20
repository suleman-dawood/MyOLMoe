import torch
import torch.nn as nn
import torch.nn.functional as F

text = open("input.txt").read()
characters = sorted(set(text))

batch_size = 16
block_size = 32
embed_dim = 64
eval_step = 500
head_num = 8
head_size = embed_dim // head_num
hidden_dim = 16
lr = 0.0001
num_epochs = 10000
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

class CausalAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.head_num = config.head_num
        self.head_size = config.head_size
        self.rope_theta = config.rope_theta

        self.query = nn.Linear(config.embed_dim, config.embed_dim)
        self.key = nn.Linear(config.embed_dim, config.embed_dim)
        self.value = nn.Linear(config.embed_dim, config.embed_dim)
        self.proj = nn.Linear(config.embed_dim, config.embed_dim)

        self.q_norm = nn.RMSNorm(config.head_size)
        self.k_norm = nn.RMSNorm(config.head_size)
        self.register_buffer("mask",
                             torch.tril(torch.ones(config.block_size, config.block_size)))

        half = config.head_size // 2
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, half).float() / half))
        pos = torch.arange(config.block_size).float()
        angles = torch.outer(pos, inv_freq)
        emb = torch.cat((angles, angles), dim=-1)
        self.register_buffer("rope_cos", emb.cos())
        self.register_buffer("rope_sin", emb.sin())

    def forward(self, x):
        batch, block, embed = x.shape

        q = self.query(x).view(batch, block, self.head_num, self.head_size).transpose(1, 2)
        q = self.q_norm(q)
        k = self.key(x).view(batch, block, self.head_num, self.head_size).transpose(1, 2)
        k = self.k_norm(k)
        v = self.value(x).view(batch, block, self.head_num, self.head_size).transpose(1, 2)
        q, k = self.apply_rope(q, k, block)
        attention = q @ k.transpose(-2, -1)
        attention = attention / (self.head_size ** 0.5)
        attention = attention.masked_fill(self.mask[:block, :block] == 0, float('-inf'))
        attention = F.softmax(attention, dim=-1)
        attention = attention @ v

        attention = attention.transpose(1, 2).reshape(batch, block, embed)
        return self.proj(attention)

    @staticmethod
    def rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def apply_rope(self, q, k, block):
        cos = self.rope_cos[:block]
        sin = self.rope_sin[:block]
        q = q * cos + self.rotate_half(q) * sin
        k = k * cos + self.rotate_half(k) * sin
        return q, k


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.up = nn.Linear(config.embed_dim, 4 * config.embed_dim)
        self.gate = nn.Linear(config.embed_dim, 4 * config.embed_dim)
        self.activate = nn.SiLU()
        self.down = nn.Linear(4 * config.embed_dim, config.embed_dim)

    def forward(self, x):
        x = self.activate(self.gate(x)) * self.up(x)
        x = self.down(x)
        return x

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.mlp = MLP(config)
        self.attention = CausalAttention(config)
        self.norm1 = nn.RMSNorm(config.embed_dim)
        self.norm2 = nn.RMSNorm(config.embed_dim)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class MyOLMoe(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.token_embeddings = nn.Parameter(torch.randn(config.vocab_size, config.embed_dim))
        blocks = []
        for _ in range(num_layers):
            blocks.append(Block(config))
        self.blocks = nn.Sequential(*blocks)
        self.proj = nn.Linear(config.embed_dim, vocab_size)

    def forward(self, x):
        embeddings = self.token_embeddings[x]
        x = self.blocks(embeddings)
        logits = self.proj(x)
        return logits

def get_batch(tok_ids):
    start_indices = torch.randint(len(tok_ids) - block_size - 1, (batch_size,))
    x = tok_ids[start_indices[:, None] + torch.arange(block_size)]
    y = tok_ids[start_indices[:, None] + torch.arange(block_size) + 1]

    return x,y

def evaluate(epoch, eval_step, model, vocab_size):
    if epoch % eval_step == 0:
        with torch.no_grad():
            total = 0.0
            for _ in range(50):
                x, y = get_batch(tok_ids)
                total += F.cross_entropy(model(x).view(-1, vocab_size), y.view(-1)).item()
        print(f"Eval loss = {total / 50:.4f} at epoch {epoch}")

tok = Tokenizer(characters)
tok_ids = torch.tensor(tok.encode(text))

model = MyOLMoe(OLMoeConfig())
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

for epoch in range(num_epochs):
    current, target = get_batch(tok_ids)
    optimizer.zero_grad()
    logits = model(current)
    loss = F.cross_entropy(logits.view(-1, vocab_size), target.view(-1))
    loss.backward()
    optimizer.step()

    evaluate(epoch, eval_step, model, vocab_size)

print(f"Final Loss: {loss.item()}")
