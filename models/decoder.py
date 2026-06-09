"""
3D CNN Decoder for CVAE with FiLM conditioning

从潜空间 z 和条件参数解码为 3D 物理场 (B, 2, 64, 64, 64)。
使用 FiLM (Feature-wise Linear Modulation) 在每个上采样层注入条件信息。
"""

import torch
import torch.nn as nn


class FiLMLayer(nn.Module):
    """
    Feature-wise Linear Modulation

    条件参数生成 scale (γ) 和 shift (β)，对特征图做:
        output = γ * feature + β

    这允许条件在每个空间尺度上调制特征，比简单拼接更有表达力。
    """

    def __init__(self, condition_dim: int, num_features: int):
        super().__init__()
        self.scale = nn.Linear(condition_dim, num_features)
        self.shift = nn.Linear(condition_dim, num_features)

        # 初始化为恒等变换 (scale=1, shift=0)
        nn.init.ones_(self.scale.weight.data[:, 0])
        nn.init.zeros_(self.scale.weight.data[:, 1:])
        nn.init.zeros_(self.scale.bias.data)
        nn.init.zeros_(self.shift.weight.data)
        nn.init.zeros_(self.shift.bias.data)

    def forward(self, feature: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feature: (B, C, D, H, W)
            condition: (B, condition_dim)
        Returns:
            (B, C, D, H, W)
        """
        gamma = self.scale(condition).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1, 1)
        beta = self.shift(condition).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)   # (B, C, 1, 1, 1)
        return gamma * feature + beta


class DecoderBlock(nn.Module):
    """转置卷积上采样块 + FiLM 条件注入"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        condition_dim: int,
        kernel_size: int = 4,
        stride: int = 2,
        padding: int = 1,
        output_padding: int = 0,
        is_last: bool = False,
    ):
        super().__init__()
        self.is_last = is_last

        self.deconv = nn.ConvTranspose3d(
            in_channels, out_channels,
            kernel_size=kernel_size, stride=stride,
            padding=padding, output_padding=output_padding,
        )

        if not is_last:
            self.norm = nn.InstanceNorm3d(out_channels)
            self.act = nn.LeakyReLU(0.2, inplace=True)
            self.film = FiLMLayer(condition_dim, out_channels)
        else:
            # 最后一层用 Sigmoid（数据归一化到 [0,1]）
            self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor, condition: torch.Tensor = None) -> torch.Tensor:
        x = self.deconv(x)
        if self.is_last:
            x = self.act(x)
        else:
            x = self.norm(x)
            x = self.act(x)
            x = self.film(x, condition)
        return x


class Decoder3D(nn.Module):
    """
    3D 转置卷积解码器 with FiLM

    架构:
        z(B, latent_dim) + condition_embed(64) → (B, 192)
        → Linear → Reshape → (B, 256, 4, 4, 4)
        → DeconvBlock + FiLM → (B, 128, 8, 8, 8)
        → DeconvBlock + FiLM → (B, 64, 16, 16, 16)
        → DeconvBlock + FiLM → (B, 32, 32, 32, 32)
        → DeconvBlock (last) → (B, 2, 64, 64, 64)
    """

    def __init__(
        self,
        out_channels: int = 2,
        latent_dim: int = 128,
        condition_dim: int = 2,
        condition_embed_dim: int = 64,
        base_channels: int = 32,
    ):
        super().__init__()

        c = base_channels

        # 条件 embedding (与 encoder 共享相同结构)
        self.condition_embed = nn.Sequential(
            nn.Linear(condition_dim, condition_embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(condition_embed_dim, condition_embed_dim),
            nn.ReLU(inplace=True),
        )

        # 从潜空间映射到初始体积
        self.fc = nn.Linear(latent_dim + condition_embed_dim, c * 8 * 4 * 4 * 4)
        self.fc_act = nn.LeakyReLU(0.2, inplace=True)

        # 上采样块
        self.blocks = nn.ModuleList([
            # (256, 4, 4, 4) → (128, 8, 8, 8)
            DecoderBlock(c * 8, c * 4, condition_embed_dim),
            # (128, 8, 8, 8) → (64, 16, 16, 16)
            DecoderBlock(c * 4, c * 2, condition_embed_dim),
            # (64, 16, 16, 16) → (32, 32, 32, 32)
            DecoderBlock(c * 2, c, condition_embed_dim),
            # (32, 32, 32, 32) → (2, 64, 64, 64)
            DecoderBlock(c, out_channels, condition_embed_dim, is_last=True),
        ])

        self._base_channels = c

    def forward(self, z: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: (B, latent_dim) 潜空间采样
            condition: (B, 2) 归一化条件参数

        Returns:
            (B, 2, 64, 64, 64) 重建的物理场
        """
        c = self._base_channels

        # 条件 embedding
        c_embed = self.condition_embed(condition)  # (B, 64)

        # 拼接 z 和条件
        h = torch.cat([z, c_embed], dim=1)  # (B, latent_dim + 64)
        h = self.fc(h)                       # (B, 256*4*4*4)
        h = self.fc_act(h)
        h = h.view(h.size(0), c * 8, 4, 4, 4)  # (B, 256, 4, 4, 4)

        # 上采样
        for block in self.blocks:
            h = block(h, c_embed)

        return h
