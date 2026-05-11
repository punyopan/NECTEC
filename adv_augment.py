"""
Adversarial Augmentation.

Implements Projected Gradient Descent (PGD) to generate
adversarial examples during training, making the model
robust against evasion attacks.

HYDRA-GUARD Phase 7.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AdversarialAugmentor:
    """Projected Gradient Descent (PGD) Adversarial Augmentor.
    
    Generates adversarial examples by maximizing the classification loss
    within an epsilon-ball of the original input.

    Args:
        model: The detection model to attack.
        epsilon: Maximum perturbation magnitude (L_inf norm).
        alpha: Step size for PGD iterations.
        num_steps: Number of PGD iterations.
        prob: Probability of applying adversarial attack.
    """

    def __init__(
        self,
        model: nn.Module,
        epsilon: float = 0.001,
        alpha: float = 0.0005,
        num_steps: int = 3,
        prob: float = 0.5,
    ):
        self.model = model
        self.epsilon = epsilon
        self.alpha = alpha
        self.num_steps = num_steps
        self.prob = prob

    def generate(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Generate adversarial examples for a batch.

        Args:
            x: Input waveforms (batch, samples).
            labels: True labels (batch,).

        Returns:
            Adversarial waveforms.
        """
        # Randomly decide whether to augment this batch
        if torch.rand(1).item() > self.prob:
            return x

        # Ensure model is in eval mode for attack generation
        # (we don't want to update BatchNorm stats with adversarial examples)
        training_mode = self.model.training
        self.model.eval()

        # Clone input and requires_grad to compute gradients
        x_adv = x.clone().detach()
        
        # Add small random uniform noise to start
        random_noise = torch.zeros_like(x_adv).uniform_(-self.epsilon, self.epsilon)
        x_adv = x_adv + random_noise
        x_adv = torch.clamp(x_adv, -1.0, 1.0)
        
        x_adv.requires_grad_(True)

        for _ in range(self.num_steps):
            x_adv.requires_grad_(True)
            
            # Forward pass
            # Note: For HYDRA_GUARD, forward returns (last_hidden, logits)
            outputs = self.model(x_adv)
            if isinstance(outputs, tuple):
                logits = outputs[1]
            else:
                logits = outputs
                
            # Calculate loss (we want to maximize this)
            loss = F.cross_entropy(logits, labels)
            
            # Backward pass
            self.model.zero_grad()
            loss.backward()

            with torch.no_grad():
                # FGSM step
                perturbation = self.alpha * x_adv.grad.sign()
                x_adv = x_adv + perturbation
                
                # Project back to epsilon-ball around original input
                delta = torch.clamp(x_adv - x, min=-self.epsilon, max=self.epsilon)
                x_adv = torch.clamp(x + delta, min=-1.0, max=1.0)

        # Restore model training mode
        self.model.train(mode=training_mode)

        return x_adv.detach()
