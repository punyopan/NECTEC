"""
Multi-View SSL Frontend with Gated Cross-Attention Fusion.

Combines features from 3 SSL models (WavLM, XLS-R, HuBERT)
using a gated cross-attention mechanism.

HYDRA-GUARD Phase 3.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.ssl_frontend import SSLFrontend, MockSSLFrontend


class GatedCrossAttentionFusion(nn.Module):
    """Fuse features from multiple SSL models using gated cross-attention.

    q = Linear(z1), k = Linear(z2), v = Linear(z3)
    attn_out = MultiHeadAttention(q, k, v)
    gate = sigmoid(Linear(concat(z1, z2, z3)))
    z_fused = gate * attn_out + (1 - gate) * mean(z1, z2, z3)

    Args:
        input_dim: Feature dimension of each SSL model output.
        n_heads: Number of attention heads.
        dropout: Dropout rate for attention.
    """

    def __init__(self, input_dim: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()

        self.q_proj = nn.Linear(input_dim, input_dim)
        self.k_proj = nn.Linear(input_dim, input_dim)
        self.v_proj = nn.Linear(input_dim, input_dim)

        self.attn = nn.MultiheadAttention(
            embed_dim=input_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Gating: takes concat of 3 views -> scalar gate per feature
        self.gate_proj = nn.Sequential(
            nn.Linear(input_dim * 3, input_dim),
            nn.Sigmoid(),
        )

        self.norm = nn.LayerNorm(input_dim)

    def forward(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
        z3: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            z1, z2, z3: Features from 3 SSL models, each (B, T, D).

        Returns:
            Fused features (B, T, D).
        """
        q = self.q_proj(z1)
        k = self.k_proj(z2)
        v = self.v_proj(z3)

        # Cross-attention
        attn_out, _ = self.attn(q, k, v)  # (B, T, D)

        # Mean of all views
        mean_view = (z1 + z2 + z3) / 3.0

        # Gating
        gate_input = torch.cat([z1, z2, z3], dim=-1)  # (B, T, 3D)
        gate = self.gate_proj(gate_input)  # (B, T, D)

        # Fuse
        fused = gate * attn_out + (1 - gate) * mean_view
        fused = self.norm(fused)

        return fused


class MultiSSLFrontend(nn.Module):
    """Multi-view SSL frontend combining WavLM + XLS-R + HuBERT.

    Each SSL model extracts features independently, then they are
    fused via Gated Cross-Attention.

    Args:
        output_dim: Final output feature dimension.
        ssl_cache_dir: Path to pre-staged models on Lanta.
        freeze_mode: Freeze strategy for SSL models.
        models_config: Optional dict to override which models to use.
    """

    DEFAULT_MODELS = [
        "microsoft/wavlm-large",
        "facebook/wav2vec2-xls-r-300m",
        "facebook/hubert-large-ll60k",
    ]

    def __init__(
        self,
        output_dim: int = 128,
        ssl_cache_dir: str = None,
        freeze_mode: str = "full",
        unfreeze_top_n: int = 4,
        models_config: list = None,
    ):
        super().__init__()

        model_names = models_config or self.DEFAULT_MODELS

        # All models project to the same intermediate dim
        intermediate_dim = 256

        # Create 3 SSL frontends
        self.frontends = nn.ModuleList()
        for name in model_names:
            frontend = SSLFrontend(
                ssl_model_name=name,
                output_dim=intermediate_dim,
                freeze_mode=freeze_mode,
                unfreeze_top_n=unfreeze_top_n,
                ssl_cache_dir=ssl_cache_dir,
            )
            self.frontends.append(frontend)

        # Gated cross-attention fusion
        self.fusion = GatedCrossAttentionFusion(
            input_dim=intermediate_dim,
            n_heads=4,
        )

        # Final projection
        self.output_proj = nn.Linear(intermediate_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Raw waveform (batch, samples).

        Returns:
            Fused features (batch, time, output_dim).
        """
        # Extract features from each SSL model
        features = [frontend(x) for frontend in self.frontends]

        # Align temporal lengths (different models may produce slightly
        # different frame counts)
        min_T = min(f.shape[1] for f in features)
        features = [f[:, :min_T, :] for f in features]

        # Fuse via gated cross-attention
        fused = self.fusion(features[0], features[1], features[2])

        # Project to output dim
        out = self.output_proj(fused)  # (B, T, output_dim)

        return out

    def get_output_dim(self) -> int:
        return self.output_proj.out_features

    def get_downsample_factor(self) -> int:
        return 320


class MockMultiSSLFrontend(nn.Module):
    """Mock multi-view frontend for smoke testing.

    Uses 3 tiny Conv1D networks instead of real SSL models.
    """

    def __init__(
        self,
        input_samples: int = 64600,
        output_dim: int = 128,
        mock_dim: int = 64,
        downsample_factor: int = 320,
    ):
        super().__init__()
        self.output_dim = output_dim

        # 3 mock "SSL models"
        self.mock_frontends = nn.ModuleList([
            MockSSLFrontend(input_samples, mock_dim, mock_dim // 2,
                            downsample_factor)
            for _ in range(3)
        ])

        # Fusion (simplified — just concat + project for speed)
        self.fusion_proj = nn.Sequential(
            nn.Linear(mock_dim * 3, output_dim),
            nn.LayerNorm(output_dim),
            nn.SELU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = [f(x) for f in self.mock_frontends]
        min_T = min(f.shape[1] for f in features)
        features = [f[:, :min_T, :] for f in features]
        concat = torch.cat(features, dim=-1)  # (B, T, 3*mock_dim)
        return self.fusion_proj(concat)

    def get_output_dim(self) -> int:
        return self.output_dim

    def get_downsample_factor(self) -> int:
        return 320
