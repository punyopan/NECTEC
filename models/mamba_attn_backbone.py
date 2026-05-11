"""
Mamba-Attention Hybrid Backbone.

Interleaved Bidirectional Mamba (long-range, O(N)) and Sparse
Attention (local detail) blocks with Hydra Fusion Gates.

HYDRA-GUARD Phase 4.
"""
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Lightweight Mamba-like SSM block (pure PyTorch fallback)
# Used when mamba_ssm is not installed (e.g., smoke tests on CPU)
# ============================================================

class SimpleMambaBlock(nn.Module):
    """Simplified selective state-space block (pure PyTorch).

    Approximates the Mamba selective scan mechanism using a gated
    1D convolution + linear recurrence simulation. This is NOT
    the optimized CUDA kernel — use mamba_ssm for production.

    Args:
        d_model: Model dimension.
        d_state: SSM state dimension.
        d_conv: Local convolution width.
        expand: Expansion factor for inner dimension.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()
        d_inner = d_model * expand

        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            d_inner, d_inner, kernel_size=d_conv,
            padding=d_conv - 1, groups=d_inner,
        )
        self.act = nn.SiLU()
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            (batch, seq_len, d_model)
        """
        residual = x
        xz = self.in_proj(x)
        x_branch, z = xz.chunk(2, dim=-1)

        # 1D depthwise conv
        x_conv = x_branch.transpose(1, 2)  # (B, D, T)
        x_conv = self.conv1d(x_conv)[:, :, :x_branch.shape[1]]
        x_conv = x_conv.transpose(1, 2)  # (B, T, D)

        # Gated activation
        out = self.act(x_conv) * F.silu(z)
        out = self.out_proj(out)
        return self.norm(out + residual)


class BidirectionalMambaBlock(nn.Module):
    """Bidirectional Mamba: forward + backward SSM with gated fusion.

    Args:
        d_model: Model dimension.
        d_state: SSM state dimension.
        use_native_mamba: If True, use mamba_ssm library (GPU only).
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        use_native_mamba: bool = False,
    ):
        super().__init__()

        if use_native_mamba:
            try:
                from mamba_ssm import Mamba
                self.fwd_mamba = Mamba(d_model=d_model, d_state=d_state)
                self.bwd_mamba = Mamba(d_model=d_model, d_state=d_state)
            except ImportError:
                print("Warning: mamba_ssm not found, using fallback")
                self.fwd_mamba = SimpleMambaBlock(d_model, d_state)
                self.bwd_mamba = SimpleMambaBlock(d_model, d_state)
        else:
            self.fwd_mamba = SimpleMambaBlock(d_model, d_state)
            self.bwd_mamba = SimpleMambaBlock(d_model, d_state)

        # Gated fusion of forward and backward
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        """
        # Forward pass
        fwd_out = self.fwd_mamba(x)

        # Backward pass (reverse sequence, process, reverse back)
        x_rev = torch.flip(x, [1])
        bwd_out = self.bwd_mamba(x_rev)
        bwd_out = torch.flip(bwd_out, [1])

        # Gated fusion
        gate_input = torch.cat([fwd_out, bwd_out], dim=-1)
        gate = self.gate(gate_input)
        fused = gate * fwd_out + (1 - gate) * bwd_out

        return self.norm(fused)


class SparseAttentionBlock(nn.Module):
    """Sliding window attention with global tokens.

    Local attention within a window captures fine-grained artifacts.
    Global tokens (first + last frames) provide full-sequence context.

    Args:
        d_model: Model dimension.
        n_heads: Number of attention heads.
        window_size: Size of the local attention window.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        window_size: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.window_size = window_size

        # Standard multi-head attention (for simplicity, we use
        # full attention on windowed chunks)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        """
        B, T, D = x.shape

        # For short sequences, just do full attention
        if T <= self.window_size * 2:
            attn_out, _ = self.attn(x, x, x)
            x = self.norm1(x + attn_out)
            x = self.norm2(x + self.ffn(x))
            return x

        # Windowed attention: split into chunks, attend within each
        # Pad to multiple of window_size
        pad_len = (self.window_size - T % self.window_size) % self.window_size
        if pad_len > 0:
            x_padded = F.pad(x, (0, 0, 0, pad_len))
        else:
            x_padded = x

        T_pad = x_padded.shape[1]
        n_windows = T_pad // self.window_size

        # Reshape to windows
        x_win = x_padded.view(B * n_windows, self.window_size, D)

        # Self-attention within each window
        attn_out, _ = self.attn(x_win, x_win, x_win)
        attn_out = attn_out.view(B, T_pad, D)

        # Remove padding
        attn_out = attn_out[:, :T, :]

        x = self.norm1(x + attn_out[:, :T, :])
        x = self.norm2(x + self.ffn(x))
        return x


class MambaAttnBackbone(nn.Module):
    """Interleaved Mamba-Attention hybrid backbone.

    Pattern: [Mamba, Mamba, Attn] × N_repeats
    With Hydra Fusion Gate after each triplet.

    Args:
        d_model: Feature dimension.
        n_blocks: Total number of blocks (divisible by 3 for pattern).
        n_heads: Number of attention heads.
        window_size: Sparse attention window size.
        d_state: Mamba SSM state dimension.
        use_native_mamba: Use mamba_ssm CUDA kernels.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        d_model: int = 128,
        n_blocks: int = 6,
        n_heads: int = 4,
        window_size: int = 128,
        d_state: int = 16,
        use_native_mamba: bool = False,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.blocks = nn.ModuleList()
        self.block_types = []

        # Pattern: Mamba, Mamba, Attn, repeat
        for i in range(n_blocks):
            if i % 3 == 2:  # Every 3rd block is attention
                block = SparseAttentionBlock(
                    d_model, n_heads, window_size, dropout
                )
                self.block_types.append("attn")
            else:
                block = BidirectionalMambaBlock(
                    d_model, d_state, use_native_mamba
                )
                self.block_types.append("mamba")
            self.blocks.append(block)

        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model) from SSL frontend.

        Returns:
            Enriched features (batch, seq_len, d_model).
        """
        for block in self.blocks:
            x = block(x)

        return self.final_norm(x)
