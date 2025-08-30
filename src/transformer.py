import torch
import torch.nn as nn

class LastTokenAttention(nn.Module):
  """
  Only computes attention for the last token in the sequence.
  Hence no causal mask is required.
  """
  def __init__(self, d_model, n_heads, d_head):
    super().__init__()

    assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

    self.d_model = d_model
    self.n_heads = n_heads
    self.d_head = d_head

    # Linear layers for query, key, value
    self.Wq = nn.Linear(d_model, n_heads * d_head)
    self.Wk = nn.Linear(d_model, n_heads * d_head)
    self.Wv = nn.Linear(d_model, n_heads * d_head)

    # Output linear layer
    self.Wo = nn.Linear(n_heads * d_head, d_model)

  def forward(self, x):
    # x: (batch_size, seq_len, d_model)
    batch_size, seq_len, _ = x.shape

    # Only need query for the last token.
    q = self.Wq(x[:, -1, :]) # (batch_size, d_model)
    K = self.Wk(x) # (batch_size, seq_len, d_model)
    V = self.Wv(x) # (batch_size, seq_len, d_model)
    # Reshape d_model -> (n_heads, d_head)
    q = q.view(-1, self.n_heads, self.d_head)
    K = K.view(batch_size, seq_len, self.n_heads, self.d_head)
    V = V.view(batch_size, seq_len, self.n_heads, self.d_head)

    # Compute attention
    a = torch.einsum("bhd,bshd->bsh", q, K) / (self.d_head**0.5) # (batch_size, seq_len, n_heads)
    a[:, -1, :] = float("-inf") #! Mask out last token (like Nanda; more stable)
    a = torch.softmax(a, dim=-2)
    a = torch.einsum("bsh,bshd->bhd", a, V) # (batch_size, n_heads, d_head)

    # Reshape (n_heads, d_head) -> d_model, and apply output linear layer
    a = a.view(batch_size, self.n_heads * self.d_head)
    a = self.Wo(a) # (batch_size, d_model)

    return a # (batch_size, d_model)

class CausalAttention(nn.Module):
  """
  Pytorch self-attention with a causal mask.
  """
  def __init__(self, d_model, n_heads):
    super().__init__()
    self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
  
  def forward(self, x):
    # x: (batch_size, seq_len, d_model)
    seq_len = x.shape[1]

    attn_mask = torch.full(
        (seq_len, seq_len), -float("Inf"), device=x.device, dtype=x.dtype)
    attn_mask = torch.triu(attn_mask, diagonal=1)

    a, _ = self.attn(x, x, x, attn_mask=attn_mask, need_weights=False, is_causal=True)

    return a # (batch_size, seq_len, d_model)

class Block(nn.Module):
  """
  Transformer block with causal multi-head attention and MLP.

  output_last=True will only compute for the last token.
  """
  def __init__(self, d_model, n_heads, d_mlp, output_last=False, use_layernorm=False):
    super().__init__()

    # Attention
    if output_last:
      self.attn = LastTokenAttention(d_model, n_heads, d_model // n_heads)
    else:
      self.attn = CausalAttention(d_model, n_heads)

    self.output_last = output_last

    # Optional layernorm
    if use_layernorm:
      self.maybe_lnorm0 = nn.LayerNorm(d_model)
      self.maybe_lnorm1 = nn.LayerNorm(d_model)
    else:
      self.maybe_lnorm0 = lambda x: x
      self.maybe_lnorm1 = lambda x: x

    # MLP
    self.mlp = nn.Sequential(
      nn.Linear(d_model, d_mlp),
      nn.ReLU(),
      nn.Linear(d_mlp, d_model)
    )

  def forward(self, x):
    # x: (batch_size, seq_len, d_model)
    a = self.attn(x)
    # Might be last token only
    if self.output_last:
      x = x[:,-1,:]
    # Residual connection
    x = x + a
    # Optional layernorm
    x = self.maybe_lnorm0(x)
    # MLP
    x = x + self.mlp(x)
    # Optional layernorm
    x = self.maybe_lnorm1(x)
    # Done
    return x # (batch_size, seq_len, d_model) or (batch_size, d_model)


class ManyToOneTransformer(nn.Module): # Only predicts last token.
  """
  Transformer which outputs from the last token only.
  """

  def __init__(self, n_tokens, d_model=128, n_heads=4, n_layers=1, d_mlp=512, max_seq_len=5, use_layernorm=False):
    super().__init__()

    assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

    self.n_tokens = n_tokens
    self.n_layers = n_layers
    self.n_heads = n_heads

    # Token and position embeddings (both learned)
    self.tok_embed = nn.Embedding(n_tokens, d_model)
    self.pos_embed = nn.Parameter(torch.randn(1, max_seq_len, d_model))
    # Note sequence length is fixed.

    self.blocks = nn.Sequential(*[
      Block(d_model, n_heads, d_mlp, output_last=(n==n_layers-1), use_layernorm=use_layernorm) for n in range(n_layers)
    ]) # Last block will only compute for the last token.

    # Output layer
    self.fc_out = nn.Linear(d_model, n_tokens)

  def forward(self, x):
    # x: (batch_size, seq_len) of token ids

    # Token and position embeddings (broadcast)
    x = self.tok_embed(x) + self.pos_embed[:,:x.shape[1],:] # (batch_size, seq_len, d_model)

    x = self.blocks(x) # (batch_size, d_model)

    # Output layer (i.e. unembedding) (last token only) (logits)
    x = self.fc_out(x) # (batch_size, n_tokens)

    return x # (batch_size, n_tokens)
    # Note: no softmax, since this is done in the loss function.