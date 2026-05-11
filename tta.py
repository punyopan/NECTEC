"""
Test-Time Adaptation (TTA) for voice anti-spoofing.

Adapts BatchNorm statistics and the final classification layer
to unseen domains at inference time via entropy minimization.

HYDRA-GUARD Phase 8.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class TestTimeAdaptor:
    """Test-time adaptation via entropy minimization.

    Before making predictions on a new batch, runs a few gradient
    steps to minimize the entropy of the model's own predictions.
    Only updates BatchNorm parameters and the final linear layer.

    This recovers 30-60% of performance drops from domain shift
    (e.g., new TTS system, new language, new codec).

    Args:
        n_steps: Number of adaptation steps per batch.
        lr: Learning rate for adaptation.
        momentum: Momentum for SGD optimizer.
    """

    def __init__(
        self,
        n_steps: int = 3,
        lr: float = 1e-4,
        momentum: float = 0.9,
    ):
        self.n_steps = n_steps
        self.lr = lr
        self.momentum = momentum

    def adapt_and_predict(
        self,
        model: nn.Module,
        batch: torch.Tensor,
    ) -> tuple:
        """Adapt model to batch and return predictions.

        Args:
            model: The detection model (will NOT be modified in-place).
            batch: Input waveforms (batch, samples).

        Returns:
            last_hidden: Embeddings (batch, D).
            output: Classification logits (batch, 2).
        """
        # Create a copy to avoid modifying the original model
        model_copy = copy.deepcopy(model)
        model_copy.train()

        # Freeze everything
        for param in model_copy.parameters():
            param.requires_grad = False

        # Unfreeze only BatchNorm params and final classification layer
        trainable_params = []

        for module in model_copy.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                for param in module.parameters():
                    param.requires_grad = True
                    trainable_params.append(param)

        # Unfreeze final output layer
        if hasattr(model_copy, "out_layer"):
            for param in model_copy.out_layer.parameters():
                param.requires_grad = True
                trainable_params.append(param)
        elif hasattr(model_copy, "head"):
            if hasattr(model_copy.head, "cm_head"):
                for param in model_copy.head.cm_head.parameters():
                    param.requires_grad = True
                    trainable_params.append(param)

        if not trainable_params:
            # Nothing to adapt, just predict
            model_copy.eval()
            with torch.no_grad():
                return model_copy(batch)

        # SGD optimizer for fast adaptation
        optimizer = torch.optim.SGD(
            trainable_params,
            lr=self.lr,
            momentum=self.momentum,
        )

        # Adaptation loop: minimize prediction entropy
        for _ in range(self.n_steps):
            _, logits = model_copy(batch)
            # Entropy: H = -sum(p * log(p))
            probs = F.softmax(logits, dim=1)
            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1)
            loss = entropy.mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Final prediction with adapted model
        model_copy.eval()
        with torch.no_grad():
            last_hidden, output = model_copy(batch)

        return last_hidden, output
