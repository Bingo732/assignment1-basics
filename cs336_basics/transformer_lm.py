import torch
from torch import nn, Tensor
from jaxtyping import Float
from cs336_basics.embedding import Embedding
from cs336_basics.rope import RotaryPositionalEmbedding
from cs336_basics.transformer_block import TransformerBlock, TransformerBlock_ablate_rmsnorm, TransformerBlock_postnorm, TransformerBlock_silu
from cs336_basics.rmsnorm import RMSNorm
from cs336_basics.softmax import softmax
from cs336_basics.linear import Linear

class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        block_class: type[nn.Module] = TransformerBlock
    ):
        super().__init__()
        self.token_embeddings = Embedding(num_embeddings=vocab_size, embedding_dim=d_model, device=device, dtype=dtype)
        rope = None
        if rope_theta is not None:
            rope = RotaryPositionalEmbedding(rope_theta, d_model // num_heads, context_length, device=device)
        self.layers = nn.ModuleList([ block_class(d_model, num_heads, d_ff, rope, device=device, dtype=dtype) for i in range(num_layers)])
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(
        self,
        in_features: Float[Tensor, " batch sequence_length"]
    ) -> Float[Tensor, " batch sequence_length vocab_size"]:
        x = self.token_embeddings(in_features)
        for layer in self.layers:
            x = layer(x)
        x = self.ln_final(x)
        x = self.lm_head(x)
        return x

class TransformerLM_ablate_rmsnorm(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        block_class: type[nn.Module] = TransformerBlock_ablate_rmsnorm
    ):
        super().__init__()
        self.token_embeddings = Embedding(num_embeddings=vocab_size, embedding_dim=d_model, device=device, dtype=dtype)
        rope = None
        if rope_theta is not None:
            rope = RotaryPositionalEmbedding(rope_theta, d_model // num_heads, context_length, device=device)
        self.layers = nn.ModuleList([ block_class(d_model, num_heads, d_ff, rope, device=device, dtype=dtype) for i in range(num_layers)])
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(
        self,
        in_features: Float[Tensor, " batch sequence_length"]
    ) -> Float[Tensor, " batch sequence_length vocab_size"]:
        x = self.token_embeddings(in_features)
        for layer in self.layers:
            x = layer(x)
        x = self.lm_head(x)
        return x

class TransformerLM_ablate_postnorm(TransformerLM):
    def __init__(self, *args, **kwargs):
        kwargs["block_class"] = TransformerBlock_postnorm
        super().__init__(*args, **kwargs)

class TransformerLM_ablate_silu(TransformerLM):
    def __init__(self, *args, **kwargs):
        kwargs["block_class"] = TransformerBlock_silu
        super().__init__(*args, **kwargs)