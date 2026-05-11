"""
Kolmogorov-Arnold Network (KAN) Layers.

Drop-in replacement for nn.Linear that uses learnable B-spline
basis functions instead of W*x+b.

HYDRA-GUARD Phase 5.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class KANLinear(nn.Module):
    """KAN Linear layer using B-spline basis functions.

    Instead of y = Wx + b, computes y = sum(phi_i(x_i)) where each
    phi_i is a learnable B-spline function.

    This provides more expressive non-linear transformations per edge,
    which is especially powerful in graph attention networks where
    edge relationships between spectral/temporal nodes are complex.

    Args:
        in_features: Number of input features.
        out_features: Number of output features.
        grid_size: Number of grid intervals for B-splines.
        spline_order: Order of B-spline (default: 3 = cubic).
        base_activation: Activation for the residual (base) path.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        base_activation: nn.Module = nn.SiLU,
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        # Grid points for B-splines
        # Extended grid includes extra points for boundary splines
        n_knots = grid_size + spline_order + 1
        grid = torch.linspace(-1, 1, n_knots)
        self.register_buffer("grid", grid)

        # Number of B-spline basis functions
        n_bases = grid_size + spline_order

        # Spline weights: (out_features, in_features, n_bases)
        self.spline_weight = nn.Parameter(
            torch.randn(out_features, in_features, n_bases) * 0.1
        )

        # Base (residual) path: standard linear + activation
        self.base_weight = nn.Parameter(
            torch.randn(out_features, in_features)
            * (1.0 / math.sqrt(in_features))
        )
        self.base_activation = base_activation()

        # Bias
        self.bias = nn.Parameter(torch.zeros(out_features))

    def _b_spline_bases(self, x: torch.Tensor) -> torch.Tensor:
        """Compute B-spline basis function values.

        Uses the Cox-de Boor recursion formula.

        Args:
            x: Input tensor (..., in_features), values should be in [-1, 1].

        Returns:
            Basis values (..., in_features, n_bases).
        """
        x = x.unsqueeze(-1)  # (..., in_features, 1)
        grid = self.grid  # (n_knots,)

        # Order 0: piecewise constant
        bases = ((x >= grid[:-1]) & (x < grid[1:])).float()

        # Recursion for higher orders
        for k in range(1, self.spline_order + 1):
            left_num = x - grid[:-(k + 1)]
            left_den = grid[k:-1] - grid[:-(k + 1)]
            right_num = grid[k + 1:] - x
            right_den = grid[k + 1:] - grid[1:(-k if -k != 0 else None)]

            # Avoid division by zero
            left = torch.where(
                left_den.abs() > 1e-8,
                left_num / left_den * bases[:, :, :bases.shape[2] - 1],
                torch.zeros_like(bases[:, :, :bases.shape[2] - 1]),
            )
            right = torch.where(
                right_den.abs() > 1e-8,
                right_num / right_den * bases[:, :, 1:],
                torch.zeros_like(bases[:, :, 1:]),
            )
            bases = left + right

        return bases  # (..., in_features, n_bases)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (..., in_features).

        Returns:
            Output tensor (..., out_features).
        """
        original_shape = x.shape
        batch_dims = original_shape[:-1]

        # Clamp to grid range for stability
        x_clamped = torch.clamp(x, -1.0, 1.0)

        # ---- Spline path ----
        # Flatten batch dims for B-spline computation
        x_flat = x_clamped.reshape(-1, self.in_features)
        bases = self._b_spline_bases(x_flat)  # (N, in_features, n_bases)

        # Weighted sum of basis functions
        # spline_weight: (out, in, n_bases)
        # bases: (N, in, n_bases)
        # -> einsum: (N, out)
        spline_out = torch.einsum(
            "bin,oin->bo", bases, self.spline_weight
        )

        # ---- Base (residual) path ----
        base_out = F.linear(
            self.base_activation(x_flat), self.base_weight
        )

        # ---- Combine ----
        out = spline_out + base_out + self.bias

        # Restore batch dimensions
        out = out.reshape(*batch_dims, self.out_features)
        return out
