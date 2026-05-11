"""
SSL (Self-Supervised Learning) Frontend for voice anti-spoofing.

Provides WavLM/XLS-R/HuBERT feature extraction with trainable
weighted layer aggregation.

HYDRA-GUARD Phase 2.
"""
import torch
import torch.nn as nn


class WeightedLayerSum(nn.Module):
    """Learnable weighted sum over transformer layer outputs.

    Given N hidden states from N transformer layers, produces a single
    representation as: out = sum(softmax(w_i) * h_i)

    Args:
        n_layers: Number of transformer layers to aggregate.
    """

    def __init__(self, n_layers: int):
        super().__init__()
        self.weights = nn.Parameter(torch.ones(n_layers) / n_layers)

    def forward(self, hidden_states: list) -> torch.Tensor:
        """
        Args:
            hidden_states: List of tensors, each (batch, time, dim).

        Returns:
            Weighted sum tensor (batch, time, dim).
        """
        stacked = torch.stack(hidden_states, dim=0)  # (n_layers, B, T, D)
        normed_weights = torch.softmax(self.weights, dim=0)
        # (n_layers, 1, 1, 1) for broadcasting
        normed_weights = normed_weights.view(-1, 1, 1, 1)
        return (stacked * normed_weights).sum(dim=0)  # (B, T, D)


class SSLFrontend(nn.Module):
    """Self-supervised learning frontend for audio processing.

    Extracts features from a pre-trained SSL model (WavLM, XLS-R, or HuBERT)
    with trainable weighted layer aggregation and output projection.

    Args:
        ssl_model_name: HuggingFace model identifier.
        output_dim: Desired output feature dimension.
        freeze_mode: 'full' (freeze all), 'partial' (unfreeze top-N),
                     'none' (train all).
        unfreeze_top_n: Number of top transformer layers to unfreeze
                        when freeze_mode='partial'.
        ssl_cache_dir: Local directory with pre-staged model weights.
                       If None, downloads from HuggingFace Hub.
    """

    # Map of known models to their hidden sizes and layer counts
    MODEL_INFO = {
        "microsoft/wavlm-large": {"dim": 1024, "layers": 24},
        "microsoft/wavlm-base": {"dim": 768, "layers": 12},
        "facebook/wav2vec2-xls-r-300m": {"dim": 1024, "layers": 24},
        "facebook/hubert-large-ll60k": {"dim": 1024, "layers": 24},
        "facebook/hubert-base-ls960": {"dim": 768, "layers": 12},
    }

    def __init__(
        self,
        ssl_model_name: str = "microsoft/wavlm-large",
        output_dim: int = 64,
        freeze_mode: str = "full",
        unfreeze_top_n: int = 4,
        ssl_cache_dir: str = None,
    ):
        super().__init__()

        self.ssl_model_name = ssl_model_name
        self.freeze_mode = freeze_mode
        self.unfreeze_top_n = unfreeze_top_n

        # Get model info
        info = self.MODEL_INFO.get(ssl_model_name, {"dim": 1024, "layers": 24})
        self.ssl_dim = info["dim"]
        self.n_layers = info["layers"]

        # Load SSL model
        self.ssl_model = self._load_ssl_model(ssl_model_name, ssl_cache_dir)

        # Weighted layer aggregation
        # +1 for the CNN feature extractor output (layer 0)
        self.layer_sum = WeightedLayerSum(self.n_layers + 1)

        # Output projection
        self.output_proj = nn.Linear(self.ssl_dim, output_dim)

        # Apply freeze settings
        self._apply_freeze()

    def _load_ssl_model(self, model_name: str, cache_dir: str = None):
        """Load a pre-trained SSL model from HuggingFace."""
        from transformers import AutoModel

        kwargs = {"output_hidden_states": True}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir

        model = AutoModel.from_pretrained(model_name, **kwargs)
        return model

    def _apply_freeze(self):
        """Apply freezing strategy to SSL model parameters."""
        if self.freeze_mode == "full":
            for param in self.ssl_model.parameters():
                param.requires_grad = False

        elif self.freeze_mode == "partial":
            # Freeze all first
            for param in self.ssl_model.parameters():
                param.requires_grad = False
            # Unfreeze top-N transformer layers
            if hasattr(self.ssl_model, "encoder") and \
               hasattr(self.ssl_model.encoder, "layers"):
                layers = self.ssl_model.encoder.layers
                for layer in layers[-self.unfreeze_top_n:]:
                    for param in layer.parameters():
                        param.requires_grad = True

        elif self.freeze_mode == "none":
            pass  # All parameters trainable

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract SSL features from raw waveform.

        Args:
            x: Raw waveform tensor (batch, samples).

        Returns:
            Features tensor (batch, time, output_dim).
        """
        # SSL model expects (batch, samples)
        ssl_out = self.ssl_model(x, output_hidden_states=True)
        hidden_states = ssl_out.hidden_states  # tuple of (B, T, D)

        # Weighted aggregation across all layers
        aggregated = self.layer_sum(list(hidden_states))  # (B, T, D)

        # Project to target dimension
        out = self.output_proj(aggregated)  # (B, T, output_dim)

        return out

    def get_output_dim(self) -> int:
        """Return the output feature dimension."""
        return self.output_proj.out_features

    def get_downsample_factor(self) -> int:
        """Return the temporal downsampling factor of the SSL model.

        Most SSL models downsample 16kHz audio by 320x (20ms per frame).
        """
        return 320


class MockSSLFrontend(nn.Module):
    """Lightweight mock SSL frontend for smoke testing.

    Replaces the heavy SSL model with simple linear projections
    so the pipeline can be tested on CPU without downloading models.

    Args:
        input_samples: Expected number of input samples (e.g., 64600).
        output_dim: Output feature dimension.
        mock_dim: Internal hidden dimension (keep small for speed).
        downsample_factor: Temporal downsampling factor.
    """

    def __init__(
        self,
        input_samples: int = 64600,
        output_dim: int = 64,
        mock_dim: int = 64,
        downsample_factor: int = 320,
    ):
        super().__init__()
        self.downsample_factor = downsample_factor
        self.output_dim = output_dim
        self.n_frames = input_samples // downsample_factor

        # Simple 1D conv to simulate SSL feature extraction
        self.conv = nn.Conv1d(1, mock_dim, kernel_size=downsample_factor,
                              stride=downsample_factor)
        self.proj = nn.Linear(mock_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Raw waveform (batch, samples).

        Returns:
            Mock features (batch, time, output_dim).
        """
        # (B, samples) -> (B, 1, samples) -> Conv1D -> (B, mock_dim, T)
        z = self.conv(x.unsqueeze(1))
        # (B, mock_dim, T) -> (B, T, mock_dim)
        z = z.transpose(1, 2)
        # Project and normalize
        z = self.norm(self.proj(z))
        return z

    def get_output_dim(self) -> int:
        return self.output_dim

    def get_downsample_factor(self) -> int:
        return self.downsample_factor
