import torch
import torch
import torch.nn as nn
from einops import rearrange
from models.positional_encoding import build_spatial_only_pe, sincos_time
from models.norms import AdaptiveNormalizer
from models.patch_embed import PatchEmbedding
import math
import torch.nn.functional as F

class SpatialAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, conditioning_dim=None):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, f"embed dim must be divisible by num heads"

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.norm = AdaptiveNormalizer(embed_dim, conditioning_dim)

    def forward(self, x, conditioning=None):
        B, T, P, E = x.shape

        # project to Q, K, V and split into heads: [B, T, P, E] -> [(B*T), H, P, E/H] 
        # (4 dims to work with torch compile attention)
        q = rearrange(self.q_proj(x), 'B T P (H D) -> (B T) H P D', H=self.num_heads)
        k = rearrange(self.k_proj(x), 'B T P (H D) -> (B T) H P D', H=self.num_heads)
        v = rearrange(self.v_proj(x), 'B T P (H D) -> (B T) H P D', H=self.num_heads)

        k_t = k.transpose(-2, -1) # [(B*T), H, P, D, P]

        # attention(q, k, v) = softmax(qk^T / sqrt(d)) v
        scores = torch.matmul(q, k_t) / math.sqrt(self.head_dim) # [(B*T), H, P, P]
        attn_weights = F.softmax(scores, dim=-1) # [(B*T), H, P, P]
        attn_output = torch.matmul(attn_weights, v) # [(B*T), H, P, D]
        attn_output = rearrange(attn_output, '(B T) H P D -> B T P (H D)', B=B, T=T) # [B, T, P, E]

        # out proj to mix head information
        attn_out = self.out_proj(attn_output)  # [B, T, P, E]

        # residual and optionally conditioned norm
        out = self.norm(x + attn_out, conditioning) # [B, T, P, E]

        return out # [B, T, P, E]

class TemporalAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, causal=True, conditioning_dim=None):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.norm = AdaptiveNormalizer(embed_dim, conditioning_dim)
        self.causal = causal
        
    def forward(self, x, conditioning=None):
        B, T, P, E = x.shape
        
        # project to Q, K, V and split into heads: [B, T, P, E] -> [(B*P), H, T, D] 
        # (4 dims to work with torch compile attention)
        q = rearrange(self.q_proj(x), 'b t p (h d) -> (b p) h t d', h=self.num_heads)
        k = rearrange(self.k_proj(x), 'b t p (h d) -> (b p) h t d', h=self.num_heads)
        v = rearrange(self.v_proj(x), 'b t p (h d) -> (b p) h t d', h=self.num_heads) # [B, P, H, T, D]

        k_t = k.transpose(-2, -1) # [(B*P), H, T, D, T]

        # attention(q, k, v) = softmax(qk^T / sqrt(d)) v
        scores = torch.matmul(q, k_t) / math.sqrt(self.head_dim) # [(B*P), H, T, T]

        # causal mask for each token t in seq, mask out all tokens to the right of t (after t)
        if self.causal:
            mask = torch.triu(torch.ones(T, T), diagonal=1).bool().to(x.device)
            scores = scores.masked_fill(mask, -torch.inf) # [(B*P), H, T, T]

        attn_weights = F.softmax(scores, dim=-1) # [(B*P), H, T, T]
        attn_output = torch.matmul(attn_weights, v) # [(B*P), H, T, D]
        attn_output = rearrange(attn_output, '(b p) h t d -> b t p (h d)', b=B, p=P) # [B, T, P, E]

        # out proj to mix head information
        attn_out = self.out_proj(attn_output)  # [B, T, P, E]

        # residual and optionally conditioned norm
        out = self.norm(x + attn_out, conditioning) # [B, T, P, E]

        return out # [B, T, P, E]

class SwiGLUFFN(nn.Module):
    # swiglu(x) = W3(sigmoid(W1(x) + b1) * (W2(x) + b2)) + b3
    def __init__(self, embed_dim, hidden_dim, conditioning_dim=None):
        super().__init__()
        # TODO: add MoE
        h = math.floor(2 * hidden_dim / 3)
        self.w_v = nn.Linear(embed_dim, h)
        self.w_g = nn.Linear(embed_dim, h)
        self.w_o = nn.Linear(h, embed_dim)
        self.norm = AdaptiveNormalizer(embed_dim, conditioning_dim)

    def forward(self, x, conditioning=None):
        v = F.silu(self.w_v(x)) # [B, T, P, h]
        g = self.w_g(x) # [B, T, P, h]
        out = self.w_o(v * g) # [B, T, P, E]
        return self.norm(x + out, conditioning) # [B, T, P, E]

class MoESwiGLUFFN(nn.Module):
    """Mixture-of-Experts SwiGLU FeedForward.

    Dense (non-sparse dispatch) initial implementation for simplicity/stability.
    Computes all experts then mixes with top-k gate weights.

    Args:
        embed_dim: model dimension (E)
        hidden_dim: base hidden dim used to derive SwiGLU inner size h = floor(2*hidden_dim/3)
        num_experts: number of experts (N)
        top_k: number of experts per token to keep (1 or 2 typical)
        conditioning_dim: optional FiLM conditioning passed through AdaptiveNormalizer
        normalize_topk: if True, renormalize probs over selected top-k
        aux_loss_weight: weight factor (stored but not applied here) for load balancing loss

    Exposed attributes:
        last_aux_loss: scalar tensor with load balancing loss (Switch-style)
    """
    def __init__(self, embed_dim, hidden_dim, conditioning_dim=None, num_experts=4, top_k=1, normalize_topk=True, aux_loss_weight=0.01):
        super().__init__()
        assert top_k <= num_experts, "top_k must be <= num_experts"
        assert top_k >= 1, "top_k must be >= 1"
        self.embed_dim = embed_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.normalize_topk = normalize_topk
        self.aux_loss_weight = aux_loss_weight
        h = math.floor(2 * hidden_dim / 3)

        # Per-expert parameters (dense): use ModuleList for clarity
        self.w_v = nn.ModuleList([nn.Linear(embed_dim, h) for _ in range(num_experts)])
        self.w_g = nn.ModuleList([nn.Linear(embed_dim, h) for _ in range(num_experts)])
        self.w_o = nn.ModuleList([nn.Linear(h, embed_dim) for _ in range(num_experts)])

        # Gating projection
        self.gate = nn.Linear(embed_dim, num_experts)

        self.norm = AdaptiveNormalizer(embed_dim, conditioning_dim)
        self.last_aux_loss = torch.tensor(0.0)
        self.last_load = None
        self.last_importance = None
        self.last_gate_entropy = None

    def forward(self, x, conditioning=None):
        # x: [B, T, P, E]
        B, T, P, E = x.shape
        tokens = B * T * P
        x_flat = x.reshape(tokens, E)

        gate_logits = self.gate(x_flat)                 # [tokens, N]
        gate_probs = F.softmax(gate_logits, dim=-1)      # [tokens, N]

        if self.top_k < self.num_experts:
            topk_vals, topk_idx = gate_probs.topk(self.top_k, dim=-1)  # [tokens, k]
            if self.normalize_topk:
                weights = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)
            else:
                weights = topk_vals
            # Build sparse mask
            mask = F.one_hot(topk_idx, num_classes=self.num_experts).sum(dim=1).float()  # [tokens, N]
            effective_probs = gate_probs * mask
            if self.normalize_topk:
                denom = effective_probs.sum(dim=-1, keepdim=True) + 1e-9
                effective_probs = effective_probs / denom
        else:
            effective_probs = gate_probs

        # Dense expert compute: collect outputs into [tokens, N, E]
        expert_outs = []
        for i in range(self.num_experts):
            v = F.silu(self.w_v[i](x_flat))          # [tokens, h]
            g = self.w_g[i](x_flat)                  # [tokens, h]
            o = self.w_o[i](v * g)                   # [tokens, E]
            expert_outs.append(o)
        all_out = torch.stack(expert_outs, dim=1)    # [tokens, N, E]

        mixed = (effective_probs.unsqueeze(-1) * all_out).sum(dim=1)  # [tokens, E]
        mixed = mixed.view(B, T, P, E)

        # Load balancing auxiliary loss (Switch style)
        # Fraction of tokens routed (non-zero weight) & mean prob usage
        usage = (effective_probs > 0).float().sum(dim=0) / tokens       # [N]
        mean_prob = gate_probs.mean(dim=0)                              # [N]
        aux_loss = self.num_experts * torch.sum(usage * mean_prob)
        self.last_aux_loss = aux_loss
        # Debug stats (detached to avoid autograd overhead)
        self.last_load = usage.detach()
        self.last_importance = mean_prob.detach()
        # normalized entropy in [0,1] where 1 == uniform gate_probs
        ent = -(gate_probs * (gate_probs.clamp_min(1e-9)).log()).sum(dim=-1).mean()
        self.last_gate_entropy = (ent / math.log(self.num_experts)).detach()

        return self.norm(x + mixed, conditioning)

class STTransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, hidden_dim, causal=True, conditioning_dim=None,
                 use_moe_ffn: bool = False, moe_num_experts: int = 4, moe_top_k: int = 1,
                 moe_normalize_topk: bool = True, moe_aux_loss_weight: float = 0.01):
        super().__init__()
        self.spatial_attn = SpatialAttention(embed_dim, num_heads, conditioning_dim)
        self.temporal_attn = TemporalAttention(embed_dim, num_heads, causal, conditioning_dim)
        print("use_moe_ffn:", use_moe_ffn)
        if use_moe_ffn:
            print("using MoE FFN with", moe_num_experts, "experts and top_k =", moe_top_k)
            self.ffn = MoESwiGLUFFN(
                embed_dim, hidden_dim, conditioning_dim,
                num_experts=moe_num_experts,
                top_k=moe_top_k,
                normalize_topk=moe_normalize_topk,
                aux_loss_weight=moe_aux_loss_weight,
            )
        else:
            self.ffn = SwiGLUFFN(embed_dim, hidden_dim, conditioning_dim)
        self.use_moe_ffn = use_moe_ffn

    def forward(self, x, conditioning=None):
        # x: [B, T, P, E]
        # out: [B, T, P, E]
        x = self.spatial_attn(x, conditioning)
        x = self.temporal_attn(x, conditioning)
        x = self.ffn(x, conditioning)
        return x

class STTransformer(nn.Module):
    def __init__(self, embed_dim, num_heads, hidden_dim, num_blocks, causal=True, conditioning_dim=None,
                 use_moe_ffn: bool = False, moe_num_experts: int = 4, moe_top_k: int = 1,
                 moe_normalize_topk: bool = True, moe_aux_loss_weight: float = 0.01):
        super().__init__()
        # calculate temporal PE dim
        self.temporal_dim = (embed_dim // 3) & ~1  # round down to even number
        self.spatial_dims = embed_dim - self.temporal_dim  # rest goes to spatial
        self.use_moe_ffn = use_moe_ffn
        self.blocks = nn.ModuleList([
            STTransformerBlock(
                embed_dim, num_heads, hidden_dim, causal, conditioning_dim,
                use_moe_ffn=use_moe_ffn,
                moe_num_experts=moe_num_experts,
                moe_top_k=moe_top_k,
                moe_normalize_topk=moe_normalize_topk,
                moe_aux_loss_weight=moe_aux_loss_weight,
            )
            for _ in range(num_blocks)
        ])
        self.moe_aux_loss_weight = moe_aux_loss_weight

    def forward(self, x, conditioning=None):
        # x: [B, T, P, E]
        # conditioning: [B, T, E]
        B, T, P, E = x.shape
        tpe = sincos_time(T, self.temporal_dim, x.device, x.dtype)  # [T, E/3]

        # temporal PE (pad with 0s for first 2/3s spatial PE, last 1/3 temporal PE)
        tpe_padded = torch.cat([
            torch.zeros(T, self.spatial_dims, device=x.device, dtype=x.dtype),
            tpe
        ], dim=-1)  # [T, E]
        x = x + tpe_padded[None, :, None, :]  # [B,T,P,E]

        # apply transformer blocks
        total_aux = 0.0
        for block in self.blocks:
            x = block(x, conditioning)
            # accumulate aux loss if MoE
            if self.use_moe_ffn and hasattr(block.ffn, 'last_aux_loss'):
                total_aux = total_aux + block.ffn.last_aux_loss
        # store aggregated aux loss (unweighted) for external use
        # average over blocks to keep scale stable vs depth
        if self.use_moe_ffn and len(self.blocks) > 0:
            total_aux = total_aux / float(len(self.blocks))
        self.last_moe_aux_loss = total_aux
        return x
