"""
Multi-Task Classification Heads.

Provides CM (countermeasure), Localization, and Speaker Verification
heads with AM-Softmax loss.

HYDRA-GUARD Phase 7.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AMSoftmaxLoss(nn.Module):
    """Additive Margin Softmax (AM-Softmax / CosFace) loss.

    Produces better decision boundaries than standard CrossEntropy
    by enforcing an angular margin between classes.

    Args:
        in_features: Input embedding dimension.
        n_classes: Number of classes (default: 2 for bonafide/spoof).
        margin: Additive angular margin.
        scale: Scaling factor.
    """

    def __init__(
        self,
        in_features: int,
        n_classes: int = 2,
        margin: float = 0.2,
        scale: float = 30.0,
    ):
        super().__init__()
        self.margin = margin
        self.scale = scale
        self.weight = nn.Parameter(torch.randn(n_classes, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(
        self, embeddings: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            embeddings: (batch, in_features)
            labels: (batch,) integer labels

        Returns:
            AM-Softmax loss scalar.
        """
        # Normalize
        embeddings = F.normalize(embeddings, dim=-1)
        weight = F.normalize(self.weight, dim=-1)

        # Cosine similarity
        cosine = F.linear(embeddings, weight)  # (B, n_classes)

        # Add margin to the target class
        one_hot = F.one_hot(labels, num_classes=cosine.shape[1]).float()
        cosine_m = cosine - one_hot * self.margin

        # Scale and compute loss
        logits = cosine_m * self.scale
        loss = F.cross_entropy(logits, labels)

        return loss


class MultiTaskHead(nn.Module):
    """Multi-task classification head.

    Three tasks:
        1. CM (primary): Binary bonafide vs spoof
        2. Localization: Frame-level spoof probability
        3. Speaker Verification: Speaker embedding extraction

    Args:
        input_dim: Dimension of the input embedding (last_hidden).
        frame_dim: Dimension of frame-level features (from backbone).
        n_classes: Number of CM classes (default: 2).
        sv_embed_dim: Speaker verification embedding dimension.
        use_am_softmax: Use AM-Softmax loss for CM head.
        am_margin: AM-Softmax margin.
        am_scale: AM-Softmax scale.
    """

    def __init__(
        self,
        input_dim: int,
        frame_dim: int = 128,
        n_classes: int = 2,
        sv_embed_dim: int = 128,
        use_am_softmax: bool = True,
        am_margin: float = 0.2,
        am_scale: float = 30.0,
    ):
        super().__init__()

        # CM head: utterance-level classification
        self.cm_head = nn.Linear(input_dim, n_classes)

        # AM-Softmax loss module (optional)
        self.use_am_softmax = use_am_softmax
        if use_am_softmax:
            self.am_softmax = AMSoftmaxLoss(
                input_dim, n_classes, am_margin, am_scale
            )

        # Localization head: frame-level spoof probability
        self.loc_head = nn.Sequential(
            nn.Linear(frame_dim, frame_dim // 2),
            nn.SELU(inplace=True),
            nn.Linear(frame_dim // 2, 1),
        )

        # Speaker verification head: extract speaker embedding
        self.sv_head = nn.Sequential(
            nn.Linear(input_dim, sv_embed_dim),
            nn.LayerNorm(sv_embed_dim),
        )

    def forward(
        self,
        last_hidden: torch.Tensor,
        frame_features: torch.Tensor = None,
    ) -> dict:
        """
        Args:
            last_hidden: Utterance-level embedding (batch, input_dim).
            frame_features: Frame-level features (batch, T, frame_dim).
                           If None, localization head is skipped.

        Returns:
            Dict with 'cm_out', 'loc_out' (optional), 'sv_embed'.
        """
        result = {}

        # CM classification
        result["cm_out"] = self.cm_head(last_hidden)  # (B, n_classes)

        # Localization (frame-level)
        if frame_features is not None:
            result["loc_out"] = self.loc_head(frame_features).squeeze(
                -1
            )  # (B, T)
        else:
            result["loc_out"] = None

        # Speaker embedding
        result["sv_embed"] = self.sv_head(last_hidden)  # (B, sv_embed_dim)

        return result

    def compute_loss(
        self,
        result: dict,
        labels: torch.Tensor,
        last_hidden: torch.Tensor,
        loc_labels: torch.Tensor = None,
        cm_weight: float = 1.0,
        loc_weight: float = 0.3,
        sv_weight: float = 0.2,
    ) -> dict:
        """Compute multi-task loss.

        Args:
            result: Output dict from forward().
            labels: CM labels (batch,) — 0=spoof, 1=bonafide.
            last_hidden: Utterance embedding for AM-Softmax.
            loc_labels: Frame-level labels (batch, T). If None, skip.
            cm_weight: Loss weight for CM task.
            loc_weight: Loss weight for localization.
            sv_weight: Loss weight for speaker verification.

        Returns:
            Dict with 'total_loss', 'cm_loss', 'loc_loss', 'sv_loss'.
        """
        losses = {}

        # CM loss
        if self.use_am_softmax:
            cm_loss = self.am_softmax(last_hidden, labels)
        else:
            weight = torch.FloatTensor([0.1, 0.9]).to(labels.device)
            cm_loss = F.cross_entropy(result["cm_out"], labels, weight=weight)
        losses["cm_loss"] = cm_loss

        # Localization loss
        loc_loss = torch.tensor(0.0, device=labels.device)
        if result["loc_out"] is not None and loc_labels is not None:
            loc_loss = F.binary_cross_entropy_with_logits(
                result["loc_out"], loc_labels.float()
            )
        losses["loc_loss"] = loc_loss

        # Speaker verification contrastive loss (simplified)
        # In full training, this would compare embeddings of same/different
        # speakers. For now, use a consistency regularization.
        sv_embed = result["sv_embed"]
        sv_loss = torch.mean(torch.norm(sv_embed, dim=-1))  # regularization
        losses["sv_loss"] = sv_loss * 0.01  # small weight

        # Total
        total = (
            cm_weight * cm_loss
            + loc_weight * loc_loss
            + sv_weight * losses["sv_loss"]
        )
        losses["total_loss"] = total

        return losses
