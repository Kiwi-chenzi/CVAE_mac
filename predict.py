"""
CVAE 预测脚本

给定新的 (thickness, angle) 参数，生成预测的 3D 物理场。

用法:
    python predict.py --thickness 1.75 --angle 12.0
    python predict.py --thickness 1.75 --angle 12.0 --num_samples 5
"""

import os
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.dataset import NormStats, normalize_condition
from models import CVAE3D


def denormalize_prediction(
    pred: np.ndarray,
    norm_stats: NormStats,
) -> np.ndarray:
    """
    反归一化预测结果，恢复真实物理量

    Args:
        pred: (2, D, H, W) 归一化后的预测
        norm_stats: 归一化统计量

    Returns:
        (2, D, H, W) 真实物理量
    """
    result = np.zeros_like(pred)
    result[0] = norm_stats.denormalize_effstr(pred[0])  # Effstr
    result[1] = norm_stats.denormalize_density(pred[1])  # density
    return result


def visualize_prediction(
    pred_physical: np.ndarray,
    thickness: float,
    angle: float,
    save_path: str,
):
    """可视化预测的 3D 场的多个切片"""
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))

    field_names = ["Effstr (有效应力)", "density (密度)"]

    for ch in range(2):
        volume = pred_physical[ch]
        D = volume.shape[-1]
        slice_indices = np.linspace(D // 4, 3 * D // 4, 5, dtype=int)

        for i, si in enumerate(slice_indices):
            im = axes[ch, i].imshow(volume[:, :, si], cmap="hot")
            axes[ch, i].set_title(f"z={si}")
            axes[ch, i].axis("off")
            plt.colorbar(im, ax=axes[ch, i], fraction=0.046)

        axes[ch, 0].set_ylabel(field_names[ch], fontsize=12, rotation=90, labelpad=10)

    plt.suptitle(
        f"CVAE Prediction: thickness={thickness}, angle={angle}",
        fontsize=14,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"可视化已保存: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Predict physical fields with trained CVAE")
    parser.add_argument("--thickness", type=float, required=True, help="Target thickness (1.0~3.0)")
    parser.add_argument("--angle", type=float, required=True, help="Target angle (0~30)")
    parser.add_argument("--num_samples", type=int, default=1, help="Number of samples to generate")
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/best_model.pth")
    parser.add_argument("--output_dir", type=str, default="outputs/predictions")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 加载模型
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]

    model = CVAE3D(**cfg["model"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"模型加载自: {args.checkpoint} (epoch {ckpt['epoch']})")

    # 归一化统计
    norm_stats = NormStats.load(os.path.join(cfg["output"]["dir"], "norm_stats.npz"))

    # 条件参数
    condition = torch.from_numpy(normalize_condition(args.thickness, args.angle))
    print(f"预测参数: thickness={args.thickness}, angle={args.angle}")
    print(f"归一化条件: {condition.numpy()}")

    # 预测
    predictions = model.predict(condition, num_samples=args.num_samples)
    predictions = predictions.cpu().numpy()  # (num_samples, 2, D, H, W)

    print(f"生成 {args.num_samples} 个预测, shape = {predictions.shape}")

    # 反归一化 + 保存 + 可视化
    for i in range(args.num_samples):
        pred_norm = predictions[i]  # (2, D, H, W)
        pred_physical = denormalize_prediction(pred_norm, norm_stats)

        # 保存
        save_name = f"pred_t{args.thickness}_a{args.angle}_s{i}"
        np.save(
            os.path.join(args.output_dir, f"{save_name}.npy"),
            pred_physical,
        )

        # 统计
        print(f"\n样本 {i}:")
        print(f"  Effstr: min={pred_physical[0].min():.2f}, max={pred_physical[0].max():.2e}, "
              f"mean={pred_physical[0][pred_physical[0]>0].mean():.2e}" if (pred_physical[0]>0).any() else "  Effstr: all zeros")
        print(f"  density: min={pred_physical[1].min():.2f}, max={pred_physical[1].max():.2f}")

        # 可视化
        visualize_prediction(
            pred_physical, args.thickness, args.angle,
            os.path.join(args.output_dir, f"{save_name}.png"),
        )

    print(f"\n预测完成! 结果保存在: {args.output_dir}/")


if __name__ == "__main__":
    main()
