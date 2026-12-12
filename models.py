
# import os
import requests
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import Dataset



device = "cuda" if torch.cuda.is_available() else "cpu"

# A simple class Config
class Config:
    batch_size = 128
    block_size = 128
    eval_interval = 100
    lr = 3e-4
    n_embd = 768
    n_head = 8
    n_layer = 12
    dropout = 0.1
    vocab_size = None



class CharDataset(Dataset):
    """
    Emits batches of characters.
    """

    def __init__(self, config, data):

        self.data = data
        self.chars = sorted(list(set(self.data))) # get characters from the input data
        self.vocab_size = len(self.chars)
        self.stoi = { ch:i for i,ch in enumerate(self.chars) } # map characters to integer indices
        self.itos = {i:ch for ch,i in self.stoi.items()} # map integer indices to characters
        self.data_ids = torch.tensor([self.stoi[c] for c in data], dtype=torch.long)
        self.block_size = config.block_size

    def get_vocab_size(self):
        return self.vocab_size

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        chunk = self.data_ids[idx: idx + self.block_size + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y
    
#===========================================================#
    
# A single Head class
class Head(nn.Module):


    def __init__(self, head_size):
        super().__init__()
        config = Config()
        self.key = nn.Linear(config.n_embd, head_size, bias=False)
        self.query = nn.Linear(config.n_embd, head_size, bias=False)
        self.value = nn.Linear(config.n_embd, head_size, bias=False)
        self.register_buffer("causal_mask",
                            torch.tril(torch.ones(config.block_size, config.block_size)).bool()
                            )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        # x = torch.tensor(x, dtype=torch.float)
        _, N, _ = x.size()
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        att = (q @ k.transpose(-2,-1)) / torch.sqrt(torch.tensor(k.size(-1)))
        att = att.masked_fill(self.causal_mask[:N,:N]==0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)
        out = att @ v
        return out
    

    
#===========================================================#
    
    
# A multi-head class (Concatenation of Heads)
class MultiHead(nn.Module):


    def __init__(self, head_size):
        super().__init__()
        config = Config()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(config.n_head)])
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out
    
    
    
#===========================================================#
    
    
# Feed Forward class like MLP
class FeedForward(nn.Module):


    def __init__(self):
        super().__init__()
        config = Config()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4*config.n_embd),
            nn.GELU(),
            nn.Linear(4*config.n_embd, config.n_embd),
            nn.Dropout(config.dropout)
        )
    def forward(self, x):
        # x = torch.tensor(x, dtype=torch.float)
        return self.net(x)
    
    
    
#===========================================================#
    

# A block of tranformer decoder-only
class Block(nn.Module):


    def __init__(self):
        super().__init__()
        config =Config()
        head_size = config.n_embd // config.n_head
        self.sa = MultiHead(head_size)
        self.ffwd = FeedForward()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)
    def forward(self, x):
        # x = torch.tensor(x, dtype=torch.float)
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x
    

    
#===========================================================#
    

class GPTLanguageModel(nn.Module):


    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(num_embeddings=config.vocab_size, embedding_dim=config.n_embd)
        self.pos_emb = nn.Parameter(torch.zeros(1, config.block_size, config.n_embd))
        self.blocks = nn.Sequential(*[Block() for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, config.vocab_size)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, idx, targets=None):
        B, N = idx.size()
        tok = self.token_emb(idx)
        pos = self.pos_emb[:, :N, :]
        x = self.dropout(tok + pos)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)  # (B,N,vocab)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, - self.config.block_size:]
            logits = self(idx_cond)[:, -1, :] / temperature   # (B, V)

            # top-k
            if top_k is not None:
                values, _ = torch.topk(logits, top_k, dim=-1)
                min_values = values[..., -1].unsqueeze(-1)
                logits = torch.where(logits < min_values, torch.full_like(logits, float('-1e10')), logits)

            # top-p (nucleus)
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 0] = False
                sorted_logits = sorted_logits.masked_fill(sorted_indices_to_remove, float('-1e10'))
                logits = torch.zeros_like(logits).scatter(-1, sorted_indices, sorted_logits)

            probs = F.softmax(logits, dim=-1)   # (..., V)

            # flatten leading dims to (N, V)
            orig_shape = probs.shape[:-1]
            V = probs.shape[-1]
            flat_probs = probs.reshape(-1, V)
            # handle NaNs
            if torch.isnan(flat_probs).any():
                flat_probs = torch.where(torch.isnan(flat_probs), torch.ones_like(flat_probs) / V, flat_probs)

            next_flat = torch.multinomial(flat_probs, num_samples=1)
            next_ids = next_flat.view(*orig_shape, 1).to(idx.device)

            # typical case orig_shape == (B,) => next_ids shape (B,1)
            if next_ids.dim() == 3 and idx.dim() == 2:
                # reshape if there's an extra leading dim of size 1
                next_ids = next_ids.view(idx.size(0), 1)

            idx = torch.cat([idx, next_ids], dim=1)
        return idx
    
    
    
#===========================================================#
    
def get_batch(ids, config):
    ix = torch.randint(len(ids) - config.block_size, (config.batch_size,))
    x = torch.stack([ids[i:i+config.block_size] for i in ix])
    y = torch.stack([ids[i+1:i+config.block_size+1] for i in ix])
    return x.to(device), y.to(device)


    
#===========================================================#
    

# url for the data (shakespeare.txt)
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

response = requests.get(url)
response.encoding = 'utf-8'
if response.status_code == 200:
    raw_bytes = response.content
    data = raw_bytes.decode('utf-8-sig')
else:
    print("Error:", response.status_code)


chars = CharDataset(data=data, config=Config()).chars
vocab_size = CharDataset(data=data, config=Config()).vocab_size
stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for ch,i in stoi.items()}
tokenize = lambda s: [stoi[c] for c in s]
tokens_to_string = lambda l: "".join([itos[i] for i in l])
