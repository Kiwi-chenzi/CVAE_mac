"""
Conditional VAE (CVAE) for 3D HVI Physical Fields

组装 Encoder + Decoder，实现 reparameterization trick 和 loss 函数。
"""

import torch
import torch.nn as nn

from models.encoder import Encoder3D
from models.decoder import Decoder3D


class CVAE3D(nn.Module):
    """
    Conditional Variational Autoencoder for 3D Physical Fields

    训练: x + c → Encoder(x, c) → μ, logvar → z (reparameterize) → Decoder(z, c) → x̂
    推理: c → z ~ N(0, I) → Decoder(z, c) → predicted field
    """

    def __init__(
        self,
        in_channels: int = 2,
        latent_dim: int = 128,
        condition_dim: int = 2,
        condition_embed_dim: int = 64,
        base_channels: int = 32,
    ):
        super().__init__()
        self.latent_dim = latent_dim

        self.encoder = Encoder3D(
            in_channels=in_channels,
            latent_dim=latent_dim,
            condition_dim=condition_dim,
            condition_embed_dim=condition_embed_dim,
            base_channels=base_channels,
        )

        self.decoder = Decoder3D(
            out_channels=in_channels,
            latent_dim=latent_dim,
            condition_dim=condition_dim,
            condition_embed_dim=condition_embed_dim,
            base_channels=base_channels,
        )

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        重参数化技巧: z = μ + ε · σ, 其中 ε ~ N(0, I)

        参考: AI4S-101/analysis.py FlowVAE.reparameterize
        """
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            # 推理时直接用均值
            return mu

    def forward(self, x: torch.Tensor, condition: torch.Tensor):
        """
        Args:
            x: (B, 2, 64, 64, 64) 输入物理场
            condition: (B, 2) 归一化条件参数

        Returns:
            x_recon: (B, 2, 64, 64, 64) 重建物理场
            mu: (B, latent_dim) 编码均值
            logvar: (B, latent_dim) 编码 log 方差
        """
        mu, logvar = self.encoder(x, condition)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decoder(z, condition)
        return x_recon, mu, logvar

    @torch.no_grad()
    def predict(
        self,
        condition: torch.Tensor,
        num_samples: int = 1,
        device: torch.device = None,
    ) -> torch.Tensor:
        """
        推理：给定条件参数生成预测

        Args:
            condition: (2,) 或 (B, 2) 归一化条件参数
            num_samples: 采样数量
            device: 设备

        Returns:
            (num_samples, 2, 64, 64, 64) 预测的物理场
        """
        self.eval()
        if device is None:
            device = next(self.parameters()).device

        if condition.dim() == 1:
            condition = condition.unsqueeze(0).expand(num_samples, -1)

        z = torch.randn(num_samples, self.latent_dim, device=device)
        condition = condition.to(device)
        return self.decoder(z, condition)


def cvae_loss(
    recon_x: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1e-3,
    mask_weight: float = 5.0,
) -> tuple:
    """
    CVAE Loss = 加权重建损失 + β · KL散度

    Args:
        recon_x: (B, 2, D, H, W) 重建
        x: (B, 2, D, H, W) 真值
        mu: (B, latent_dim)
        logvar: (B, latent_dim)
        beta: KL 散度权重
        mask_weight: 材料区域额外权重 (空区域权重=1)

    Returns:
        total_loss, recon_loss, kl_loss
    """
    # 材料区域掩码：任一通道非零即为材料
    material_mask = (x.abs().sum(dim=1, keepdim=True) > 1e-6).float()  # (B, 1, D, H, W)
    weight = 1.0 + (mask_weight - 1.0) * material_mask  # 材料区域权重更高

    # 加权 MSE
    recon_loss = (weight * (recon_x - x) ** 2).mean()

    # KL 散度: D_KL(q(z|x,c) || p(z)) = -0.5 * Σ(1 + logvar - μ² - exp(logvar))
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    total_loss = recon_loss + beta * kl_loss

    return total_loss, recon_loss.detach(), kl_loss.detach()
