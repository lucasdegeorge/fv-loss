import math
import torch
import torch.nn as nn
import torch.fft


class FocalFrequencyLoss(nn.Module):
    """Focal Log-Frequency Loss (f-loss) for pixel-space flow matching.

    Adapted from:
        Focal Frequency Loss for Image Reconstruction and Synthesis (ICCV 2021)
        <https://arxiv.org/pdf/2012.12821.pdf>

    Proposed in:
        Balancing Frequencies and Pixels in Flow Matching (NeurIPS 2026)

    Args:
        loss_weight (float): Weight for focal frequency loss. Default: 100.0
        alpha (float): Scaling exponent alpha of the spectrum weight matrix. Default: 1.0
        t_eps (float): Minimum value of (1 - t) for timestep weighting. Default: 0.05
    """

    def __init__(
        self,
        loss_weight: float = 100.0,
        alpha: float = 1.0,
        t_eps: float = 0.05,
        **kwargs,
    ):
        super().__init__()
        self.loss_weight = loss_weight
        self.alpha = alpha
        self.t_eps = t_eps

    def tensor2freq(self, x: torch.Tensor) -> torch.Tensor:
        # 2D orthonormal DFT: (N, C, H, W) -> (N, C, H, W, 2)
        freq = torch.fft.fft2(x, norm="ortho")
        freq = torch.view_as_real(freq)
        return freq

    def loss_formulation(
        self,
        recon_freq: torch.Tensor,
        real_freq: torch.Tensor,
        one_minus_t: torch.Tensor,
    ) -> torch.Tensor:
        # Continuous dynamic spectrum distance
        matrix_tmp = (recon_freq - real_freq) ** 2
        matrix_tmp = (
            torch.sqrt(matrix_tmp[..., 0] + matrix_tmp[..., 1] + 1e-8) ** self.alpha
        )

        # Normalize the spectrum weight matrix (stop-gradient)
        weight_tmp = matrix_tmp / (
            matrix_tmp.max(-1).values.max(-1).values[:, :, None, None] + 1e-8
        )

        weight_tmp[torch.isnan(weight_tmp)] = 0.0
        weight_tmp[torch.isinf(weight_tmp)] = 0.0
        weight_tmp = torch.clamp(weight_tmp, min=0.0, max=1.0)
        weight_matrix = weight_tmp.clone().detach()

        assert weight_matrix.min().item() >= 0 and weight_matrix.max().item() <= 1, (
            "The values of spectrum weight matrix should be in the range [0, 1], "
            "but got Min: %.10f Max: %.10f"
            % (weight_matrix.min().item(), weight_matrix.max().item())
        )

        # Logarithmic compression
        matrix_tmp = torch.log1p(matrix_tmp)

        # Dynamic spectrum weighting (Hadamard product)
        loss = weight_matrix * matrix_tmp

        # Timestep weighting: batch-averaged 1/(1-t)^2 rescales the batch-averaged loss
        t_weight = (1.0 / (one_minus_t**2 + 1e-8)).mean()

        return torch.mean(loss) * t_weight

    def forward(self, batch: dict, **kwargs) -> dict:
        """Compute focal log-frequency loss.

        Args:
            batch (dict): Dictionary with keys:
                - 'out': x-prediction of the network. Shape: (N, C, H, W)
                - 'clean_imgs': Clean target images. Shape: (N, C, H, W)
                - 'timesteps': Flow-matching timesteps in [0, 1] (t=1 is clean). Shape: (N,)
        Returns:
            batch (dict): Input dict updated with 'loss' key.
        """
        pred = batch["out"]
        target = batch["clean_imgs"]

        t = batch["timesteps"].view(-1, 1, 1, 1)
        one_minus_t = (1.0 - t).clamp_min(self.t_eps)

        pred_freq = self.tensor2freq(pred.to(torch.float32))
        target_freq = self.tensor2freq(target.to(torch.float32))

        loss = self.loss_formulation(
            pred_freq,
            target_freq,
            one_minus_t=one_minus_t,
        )

        loss = loss.to(torch.bfloat16) * self.loss_weight

        batch["loss"] = loss
        return batch


class FrequencyPixelLoss(nn.Module):
    """Curriculum between the focal log-frequency loss (f-loss) and JiT v-loss (fv-loss).

        loss = lambda(s) * f_loss + (1 - lambda(s)) * v_loss
        lambda(s) = sigmoid((pivot - s) / tau)

    lambda starts near 1 (frequency loss) and decays to 0 (v-loss), crossing 0.5 at ``pivot``.

    Args:
        loss_weight (float): Weight of the focal frequency loss. Default: 100.0
        alpha (float): Scaling exponent alpha of the spectrum weight matrix. Default: 1.0
        pivot (int): Training step at which lambda = 0.5. Default: 200_000
        tau (float): Sharpness of the sigmoid transition (in steps). Default: 20_000
        t_eps (float): Minimum value of (1 - t) in the losses. Default: 0.05
    """

    def __init__(
        self,
        loss_weight: float = 100.0,
        alpha: float = 1.0,
        pivot: int = 200_000,
        tau: float = 20_000,
        t_eps: float = 0.05,
        **kwargs,
    ):
        super().__init__()
        self.ffl = FocalFrequencyLoss(
            loss_weight=loss_weight, alpha=alpha, t_eps=t_eps
        )
        self.pivot = pivot
        self.tau = tau
        self.t_eps = t_eps

    def v_loss(self, batch: dict) -> torch.Tensor:
        # JiT v-loss from x-prediction: v_pred = (x_pred - z) / (1 - t)
        x_pred = batch["out"]
        z = batch["noisy_imgs"]
        t = batch["timesteps"].view(-1, 1, 1, 1)
        one_minus_t = (1.0 - t).clamp_min(self.t_eps)
        v_pred = (x_pred - z) / one_minus_t
        return ((batch["true_velocity"] - v_pred) ** 2).mean()

    def get_lambda(self, step: int) -> float:
        exponent = max(-500.0, min(500.0, (step - self.pivot) / self.tau))
        return 1.0 / (1.0 + math.exp(exponent))

    def forward(self, batch: dict, step: int, **kwargs) -> dict:
        """Compute scheduled fv-loss.

        Args:
            batch (dict): Dictionary with keys:
                - 'out': x-prediction of the network. Shape: (N, C, H, W)
                - 'clean_imgs': Clean images x. Shape: (N, C, H, W)
                - 'noisy_imgs': Noisy images z = t * x + (1 - t) * e. Shape: (N, C, H, W)
                - 'true_velocity': Target velocity v = (x - z) / max(1 - t, t_eps). Shape: (N, C, H, W)
                - 'timesteps': Timesteps in [0, 1] (t=1 is clean). Shape: (N,)
            step (int): Current global training step.
        Returns:
            batch (dict): Input dict updated with 'loss', 'focal_frequency_loss',
                'vloss', and 'curriculum_lambda'.
        """
        lambda_value = self.get_lambda(step)

        f_loss = self.ffl(batch)["loss"]
        v_loss = self.v_loss(batch)

        batch["loss"] = lambda_value * f_loss + (1.0 - lambda_value) * v_loss
        batch["focal_frequency_loss"] = f_loss
        batch["vloss"] = v_loss
        batch["curriculum_lambda"] = lambda_value
        return batch
