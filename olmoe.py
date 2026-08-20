import torch
import torch.nn as nn
import torch.nn.functional as F

text = open("input.txt").read()
characters = sorted(set(text))

batch_size = 16
block_size = 32
embed_dim = 64
eval_step = 1000
head_size = 8
hidden_dim = 16
lr = 0.0001
num_epochs = 100000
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

class CausalAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.head_size = config.head_size
        self.query = nn.Linear(config.embed_dim, config.head_size)
        self.key = nn.Linear(config.embed_dim, config.head_size)
        self.value = nn.Linear(config.embed_dim, config.head_size)
        self.register_buffer("mask",
                             torch.tril(torch.ones(config.block_size, config.block_size)))

    def forward(self, x):
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        block = x.shape[1]

        attention = q @ k.transpose(-2, -1)
        attention = attention / (self.head_size ** 0.5)
        attention = attention.masked_fill(self.mask[:block, :block] == 0, float('-inf'))
        attention = F.softmax(attention, dim=-1)
        
        return attention @ v

class MyOLMoe(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.token_embeddings = nn.Parameter(torch.randn(config.vocab_size, config.embed_dim))
        self.position_embeddings = nn.Parameter(torch.randn(config.block_size, config.embed_dim))
        self.attention = CausalAttention(config)
        self.proj = nn.Linear(config.head_size, vocab_size)

    def forward(self, x):
        embeddings = self.token_embeddings[x] + self.position_embeddings[:x.shape[1]]
        x = self.attention.forward(embeddings)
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
