# TODO

outline of implementation of custom chess position evaluator that will be used to evaluate custom open cl implementations of ml kernels. training will be done first in pytorch

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SoftKeyValueMemory(nn.Module):
    def __init__(self, num_slots, key_dim, value_dim, temperature=1.0):
        super().__init__()
        # Learnable keys and values. Initialized randomly; gradients will
        # shape them so similar board states map to nearby keys.
        self.keys = nn.Parameter(torch.randn(num_slots, key_dim))
        self.values = nn.Parameter(torch.randn(num_slots, value_dim))
        self.temperature = temperature

    def forward(self, query):
        # query: (batch, key_dim)
        # Normalize for cosine similarity
        q = F.normalize(query, dim=-1)
        k = F.normalize(self.keys, dim=-1)
        # Similarity scores: (batch, num_slots)
        sim = torch.matmul(q, k.t()) / self.temperature
        # Soft retrieval weights
        weights = F.softmax(sim, dim=-1)
        # Weighted sum of values
        retrieved = torch.matmul(weights, self.values)  # (batch, value_dim)
        return retrieved, weights
```

```python
class ChessEvalWithMemory(nn.Module):
    def __init__(self, encoder, mem_slots=512, mem_dim=256):
        super().__init__()
        self.encoder = encoder  # your existing CNN
        self.memory = SoftKeyValueMemory(mem_slots, mem_dim, mem_dim)
        self.head = nn.Sequential(
            nn.Linear(mem_dim * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 1)  # evaluation score
        )

    def forward(self, board):
        emb = self.encoder(board)               # (B, 256)
        retrieved, weights = self.memory(emb)   # (B, 256), (B, slots)
        fused = torch.cat([emb, retrieved], dim=-1)
        return self.head(fused), weights        # weights useful for inspection
```

after training in pytorch we test if we can use it in our custom open cl implementation. if yes we can try to deploy it to vm where it will play against itself and we use genetic alogorithm to improve performance.
also it would be nice to create some small python server that will show metric how is it improving how wrong is it compare to stockfish eval and also see the live game it plays against itself. this is not like super high priority project but just interesting experiment
