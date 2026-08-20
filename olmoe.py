import torch
import torch.nn as nn
import torch.nn.functional as F

text = open("input.txt").read()
characters = sorted(set(text))
vocab_size = len(characters)
batch_size = 16
embed_dim = 32
hidden_dim = 16
eval_step = 1024
num_epochs = 1000
lr = 0.01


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
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.token_embeddings = nn.Parameter(torch.randn(vocab_size, embed_dim))
        self.weights1 = nn.Parameter(torch.randn(embed_dim, hidden_dim))
        self.weights2 = nn.Parameter(torch.randn(hidden_dim, vocab_size))

    def forward(self, x):
        embeddings = self.token_embeddings[x]
        h = F.relu(embeddings @ self.weights1)
        logits = h @ self.weights2
        return logits


tok = Tokenizer(characters)
tok_ids = torch.tensor(tok.encode(text))

model = MyOLMoe(vocab_size, embed_dim, hidden_dim)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

for epoch in range(num_epochs):
    for i in range(0, len(tok_ids) - batch_size, batch_size):
        current = tok_ids[i: i + batch_size]
        target = tok_ids[i + 1: i + 1 + batch_size]
        optimizer.zero_grad()
        logits = model(current)
        loss = F.cross_entropy(logits, target)
        loss.backward()
        optimizer.step()

        if i % eval_step == 0:
            print(f"Loss = {loss.item()} at epoch {epoch}")

print(f"Final Loss: {loss.item()}")
