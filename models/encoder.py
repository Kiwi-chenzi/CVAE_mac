"""
3D CNN Encoder for CVAE

将 3D 物理场 (B, 2, 64, 64, 64) 编码为潜空间分布 (μ, logvar)，
条件参数 (thickness, angle) 通过 embedding 拼接注入。
"""

import torch
import torch.nn as nn


class Encoder3D(nn.Module):
    """
    3D 卷积编码器

    架构:
        (B, 2, 64, 64, 64)
        → Conv3d(2→32, k=4, s=2, p=1)  + IN + LeakyReLU → (B, 32, 32, 32, 32)
        → Conv3d(32→64, k=4, s=2, p=1) + IN + LeakyReLU → (B, 64, 16, 16, 16)
        → Conv3d(64→128, k=4, s=2, p=1)+ IN + LeakyReLU → (B, 128, 8, 8, 8)
        → Conv3d(128→256, k=4, s=2, p=1)+IN + LeakyReLU → (B, 256, 4, 4, 4)
        → Flatten → (B, 16384)
        → Concat condition_embed(64) → (B, 16448)
        → Linear → μ (B, latent_dim)
        → Linear → logvar (B, latent_dim)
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

        # 条件 embedding
        self.condition_embed = nn.Sequential(
            nn.Linear(condition_dim, condition_embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(condition_embed_dim, condition_embed_dim),
            nn.ReLU(inplace=True),
        )

        # 卷积层
        c = base_channels
        self.conv_blocks = nn.Sequential(
            # Block 1: (2, 64, 64, 64) → (32, 32, 32, 32)
            nn.Conv3d(in_channels, c, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm3d(c),
            nn.LeakyReLU(0.2, inplace=True),

            # Block 2: (32, 32, 32, 32) → (64, 16, 16, 16)
            nn.Conv3d(c, c * 2, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm3d(c * 2),
            nn.LeakyReLU(0.2, inplace=True),

            # Block 3: (64, 16, 16, 16) → (128, 8, 8, 8)
            nn.Conv3d(c * 2, c * 4, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm3d(c * 4),
            nn.LeakyReLU(0.2, inplace=True),

            # Block 4: (128, 8, 8, 8) → (256, 4, 4, 4)
            nn.Conv3d(c * 4, c * 8, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm3d(c * 8),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Flatten后的特征维度: 256 * 4 * 4 * 4 = 16384
        flatten_dim = c * 8 * 4 * 4 * 4

        # μ 和 logvar 头
        self.fc_mu = nn.Linear(flatten_dim + condition_embed_dim, latent_dim)
        self.fc_logvar = nn.Linear(flatten_dim + condition_embed_dim, latent_dim)

    def forward(self, x: torch.Tensor, condition: torch.Tensor):
        """
        Args:
            x: (B, 2, 64, 64, 64) 物理场
            condition: (B, 2) 归一化条件参数 [thickness, angle]

        Returns:
            mu: (B, latent_dim)
            logvar: (B, latent_dim)
        """
        # 卷积编码
        h = self.conv_blocks(x)  # (B, 256, 4, 4, 4)
        h = h.view(h.size(0), -1)  # (B, 16384)

        # 条件 embedding
        c_embed = self.condition_embed(condition)  # (B, 64)

        # 拼接
        h = torch.cat([h, c_embed], dim=1)  # (B, 16448)

        # 输出分布参数
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        return mu, logvar
