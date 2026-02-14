import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from models.st_transformer import STTransformer
from models.fsq import FiniteScalarQuantizer
from models.patch_embed import PatchEmbedding
from models.positional_encoding import build_spatial_only_pe

class VideoTokenizerEncoder(nn.Module):
    def __init__(self, frame_size=(128, 128), patch_size=8, embed_dim=128, num_heads=8, 
                 hidden_dim=256, num_blocks=4, latent_dim=5,
                 use_moe_ffn: bool = False, moe_num_experts: int = 4, moe_top_k: int = 1,
                 moe_aux_loss_weight: float = 0.01, moe_normalize_topk: bool = True):
        super().__init__()
        self.patch_embed = PatchEmbedding(frame_size, patch_size, embed_dim)
        self.transformer = STTransformer(
            embed_dim, num_heads, hidden_dim, num_blocks, causal=True,
            use_moe_ffn=use_moe_ffn,
            moe_num_experts=moe_num_experts,
            moe_top_k=moe_top_k,
            moe_aux_loss_weight=moe_aux_loss_weight,
            moe_normalize_topk=moe_normalize_topk,
        )
        self.latent_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, latent_dim)
        )

    def forward(self, frames):
        # frames: [B, T, C, H, W]
        # frames to patch embeddings, pass through transformer, project to latent dim
        embeddings = self.patch_embed(frames)  # [B, T, P, E]
        transformed = self.transformer(embeddings) # [B, T, P, E]
        predicted_latents = self.latent_head(transformed) # [B, T, P, L]
        return predicted_latents


class PixelShuffleFrameHead(nn.Module):
    # conv2D embeddings to pixels head
    def __init__(self, embed_dim, patch_size=8, channels=3, H=128, W=128):
        super().__init__()
        self.patch_size = patch_size
        self.Hp, self.Wp = H // patch_size, W // patch_size
        self.to_pixels = nn.Conv2d(embed_dim, channels * (patch_size ** 2), kernel_size=1)

    def forward(self, tokens):  # [B, T, P, E]
        B, T, P, E = tokens.shape
        x = rearrange(tokens, 'b t (hp wp) e -> (b t) e hp wp', hp=self.Hp, wp=self.Wp) # [(B*T), E, Hp, Wp]
        x = self.to_pixels(x)                  # [(B*T), C*p^2, Hp, Wp]
        x = rearrange(x, '(b t) (c p1 p2) hp wp -> b t c (hp p1) (wp p2)', p1=self.patch_size, p2=self.patch_size, b=B, t=T) # [B, T, C, H, W]
        return x


class VideoTokenizerDecoder(nn.Module):
    def __init__(self, frame_size=(128, 128), patch_size=8, embed_dim=128, num_heads=8,
                 hidden_dim=256, num_blocks=4, latent_dim=5,
                 use_moe_ffn: bool = False, moe_num_experts: int = 4, moe_top_k: int = 1,
                 moe_aux_loss_weight: float = 0.01, moe_normalize_topk: bool = True):
        super().__init__()
        H, W = frame_size
        self.patch_size = patch_size
        self.Hp, self.Wp = H // patch_size, W // patch_size
        self.num_patches = self.Hp * self.Wp
        
        self.latent_embed = nn.Linear(latent_dim, embed_dim)
        self.transformer = STTransformer(
            embed_dim, num_heads, hidden_dim, num_blocks, causal=True,
            use_moe_ffn=use_moe_ffn,
            moe_num_experts=moe_num_experts,
            moe_top_k=moe_top_k,
            moe_aux_loss_weight=moe_aux_loss_weight,
            moe_normalize_topk=moe_normalize_topk,
        )
        self.frame_head = PixelShuffleFrameHead(embed_dim, patch_size=patch_size, channels=3, H=H, W=W)

        # first 2/3 spatial PE (temporal is last 1/3)
        pe_spatial_dec = build_spatial_only_pe((H, W), self.patch_size, embed_dim, device='cpu', dtype=torch.float32)  # [1,P,E]
        self.register_buffer("pos_spatial_dec", pe_spatial_dec, persistent=False)

    def forward(self, latents):
        # latents: [B, T, P, L]
        # embed latents and add spatial PE
        embedding = self.latent_embed(latents)  # [B, T, P, E]
        embedding = embedding + self.pos_spatial_dec.to(dtype=embedding.dtype, device=embedding.device)

        # apply transformer (temporal PE added inside)
        embedding = self.transformer(embedding)  # [B, T, P, E]

        # reconstruct frames using patch-wise head
        frames_out = self.frame_head(embedding)  # [B, T, C, H, W]

        return frames_out


class VideoTokenizer(nn.Module):
    def __init__(self, frame_size=(128, 128), patch_size=8, embed_dim=128, num_heads=8,
                 hidden_dim=256, num_blocks=4, latent_dim=3, num_bins=4,
                 use_moe_ffn: bool = False, moe_num_experts: int = 4, moe_top_k: int = 1,
                 moe_aux_loss_weight: float = 0.01, moe_normalize_topk: bool = True):
        super().__init__()
        self.encoder = VideoTokenizerEncoder(
            frame_size, patch_size, embed_dim, num_heads, hidden_dim, num_blocks, latent_dim,
            use_moe_ffn=use_moe_ffn, moe_num_experts=moe_num_experts, moe_top_k=moe_top_k,
            moe_aux_loss_weight=moe_aux_loss_weight, moe_normalize_topk=moe_normalize_topk,
        )
        self.decoder = VideoTokenizerDecoder(
            frame_size, patch_size, embed_dim, num_heads, hidden_dim, num_blocks, latent_dim,
            use_moe_ffn=use_moe_ffn, moe_num_experts=moe_num_experts, moe_top_k=moe_top_k,
            moe_aux_loss_weight=moe_aux_loss_weight, moe_normalize_topk=moe_normalize_topk,
        )
        self.quantizer = FiniteScalarQuantizer(latent_dim, num_bins)
        self.codebook_size = num_bins**latent_dim
        # expose aux loss after forward if MoE enabled
        self.use_moe_ffn = use_moe_ffn
        self.moe_aux_loss_weight = moe_aux_loss_weight

    def forward(self, frames):
        # encode frames to latent representations, quantize, and decode back to frames
        embeddings = self.encoder(frames)  # [B, T, P, L]
        quantized_z = self.quantizer(embeddings)
        x_hat = self.decoder(quantized_z)  # [B, T, C, H, W]
        recon_loss = F.smooth_l1_loss(x_hat, frames)
        aux = 0.0
        if self.use_moe_ffn:
            # both encoder and decoder transformers may have aux loss; sum them
            enc_aux = getattr(self.encoder.transformer, 'last_moe_aux_loss', 0.0)
            dec_aux = getattr(self.decoder.transformer, 'last_moe_aux_loss', 0.0)
            aux = (enc_aux + dec_aux) * self.moe_aux_loss_weight
        total_loss = recon_loss + aux
        # expose components for debugging/logging
        self.last_recon_loss = recon_loss.detach()
        self.last_moe_aux_loss = (aux.detach() if torch.is_tensor(aux) else torch.tensor(float(aux)))
        self.last_total_loss = total_loss.detach()
        return total_loss, x_hat

    def tokenize(self, frames):
        # encode frames to latent representations, quantize, and return indices
        embeddings = self.encoder(frames)  # [B, T, P, L]
        quantized_z = self.quantizer(embeddings)
        indices = self.quantizer.get_indices_from_latents(quantized_z, dim=-1)
        return indices

    def detokenize(self, quantized_z):
        # decode quantized latents back to frames
        x_hat = self.decoder(quantized_z)  # [B, T, C, H, W]
        return x_hat
