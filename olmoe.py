import torch
import torch.nn as nn
import torch.nn.functional as F

text = open("input.txt").read()
characters = sorted(set(text))

batch_size = 16
block_size = 32
embed_dim = 32
eval_step = 1000
hidden_dim = 16
lr = 0.01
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


class MyOLMoe(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, block_size):
        super().__init__()
        self.token_embeddings = nn.Parameter(torch.randn(vocab_size, embed_dim))
        self.ln1 = nn.Linear(block_size * embed_dim, hidden_dim)
        self.ln2 = nn.Linear(hidden_dim, vocab_size)
        self.activate = nn.ReLU()

    def forward(self, x):
        embeddings = self.token_embeddings[x].flatten(start_dim=1)
        h = self.activate(self.ln1(embeddings))
        logits = self.ln2(h)
        return logits

def get_batch(tok_ids):
    start_indices = torch.randint(len(tok_ids) - block_size, (batch_size,))
    x = tok_ids[start_indices[:, None] + torch.arange(block_size)]
    y = tok_ids[start_indices + block_size]

    return x,y


tok = Tokenizer(characters)
tok_ids = torch.tensor(tok.encode(text))

model = MyOLMoe(vocab_size, embed_dim, hidden_dim, block_size)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

for epoch in range(num_epochs):
    current, target = get_batch(tok_ids)
    optimizer.zero_grad()
    logits = model(current)
    loss = F.cross_entropy(logits, target)
    loss.backward()
    optimizer.step()

    if epoch % eval_step == 0:
        print(f"Loss = {loss.item()} at epoch {epoch}")

print(f"Final Loss: {loss.item()}")
