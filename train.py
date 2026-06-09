"""
CVAE 训练脚本

用法:
    source venv/bin/activate
    python train.py [--config configs/default.yaml]
"""

import os
import argparse
import time
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.split import split_cases, print_split_summary
from data.dataset import (
    compute_norm_stats,
    NormStats,
    HVIGridDataset,
    create_dataloaders,
)
from models import CVAE3D, cvae_loss


def get_device():
    """选择设备，自动检测 MPS 可用性"""
    if torch.backends.mps.is_available():
        try:
            # 测试 Conv3d 在 MPS 上是否正常
            x = torch.randn(1, 2, 8, 8, 8, device="mps")
            conv = nn.Conv3d(2, 16, 3, padding=1).to("mps")
            _ = conv(x)
            del x, conv
            print("使用设备: MPS (Apple Silicon GPU)")
            return torch.device("mps")
        except Exception:
            pass
    print("使用设备: CPU")
    return torch.device("cpu")


def get_beta(epoch: int, warmup_epochs: int, beta_max: float) -> float:
    """计算当前 epoch 的 beta (KL weight)"""
    if epoch < warmup_epochs:
        return 0.0
    return beta_max * min(1.0, (epoch - warmup_epochs) / warmup_epochs)


def visualize_reconstruction(
    model: CVAE3D,
    dataset: HVIGridDataset,
    device: torch.device,
    epoch: int,
    save_dir: str,
    num_samples: int = 3,
):
    """可视化重建效果：中间切片对比"""
    model.eval()
    fig, axes = plt.subplots(num_samples, 6, figsize=(24, 4 * num_samples))

    indices = np.linspace(0, len(dataset) - 1, num_samples, dtype=int)

    for row, idx in enumerate(indices):
        field, condition = dataset[idx]
        field = field.unsqueeze(0).to(device)
        condition = condition.unsqueeze(0).to(device)

        with torch.no_grad():
            recon, _, _ = model(field, condition)

        field_np = field[0].cpu().numpy()
        recon_np = recon[0].cpu().numpy()

        # 中间切片 (z=32)
        z_slice = field_np.shape[-1] // 2

        for ch, ch_name in enumerate(["Effstr", "density"]):
            col = ch * 3
            gt = field_np[ch, :, :, z_slice]
            pred = recon_np[ch, :, :, z_slice]
            err = np.abs(gt - pred)

            vmax = max(gt.max(), 1e-6)

            axes[row, col].imshow(gt, cmap="hot", vmin=0, vmax=vmax)
            axes[row, col].set_title(f"{ch_name} GT")
            axes[row, col].axis("off")

            axes[row, col + 1].imshow(pred, cmap="hot", vmin=0, vmax=vmax)
            axes[row, col + 1].set_title(f"{ch_name} Pred")
            axes[row, col + 1].axis("off")

            axes[row, col + 2].imshow(err, cmap="viridis", vmin=0, vmax=vmax * 0.2)
            axes[row, col + 2].set_title(f"{ch_name} |Error|")
            axes[row, col + 2].axis("off")

    plt.tight_layout()
    save_path = os.path.join(save_dir, f"recon_epoch{epoch:04d}.png")
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close()
    return save_path


def train_one_epoch(
    model: CVAE3D,
    dataloader,
    optimizer,
    device: torch.device,
    beta: float,
    mask_weight: float,
    grad_clip: float,
    accumulation_steps: int,
    log_interval: int,
):
    """训练一个 epoch"""
    model.train()
    total_loss = 0
    total_recon = 0
    total_kl = 0
    n_batches = 0

    optimizer.zero_grad()

    pbar = tqdm(dataloader, desc="Train", leave=False)
    for batch_idx, (field, condition) in enumerate(pbar):
        field = field.to(device)
        condition = condition.to(device)

        # 前向传播
        recon, mu, logvar = model(field, condition)
        loss, recon_loss, kl_loss = cvae_loss(recon, field, mu, logvar, beta, mask_weight)

        # 梯度累积
        loss = loss / accumulation_steps
        loss.backward()

        if (batch_idx + 1) % accumulation_steps == 0:
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * accumulation_steps
        total_recon += recon_loss.item()
        total_kl += kl_loss.item()
        n_batches += 1

        if (batch_idx + 1) % log_interval == 0:
            pbar.set_postfix(
                loss=f"{total_loss/n_batches:.4f}",
                recon=f"{total_recon/n_batches:.4f}",
                kl=f"{total_kl/n_batches:.2f}",
                beta=f"{beta:.1e}",
            )

    # 处理剩余梯度
    if len(dataloader) % accumulation_steps != 0:
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        optimizer.zero_grad()

    return {
        "loss": total_loss / n_batches,
        "recon_loss": total_recon / n_batches,
        "kl_loss": total_kl / n_batches,
    }


@torch.no_grad()
def validate(
    model: CVAE3D,
    dataloader,
    device: torch.device,
    beta: float,
    mask_weight: float,
):
    """验证"""
    model.eval()
    total_loss = 0
    total_recon = 0
    total_kl = 0
    n_batches = 0

    for field, condition in dataloader:
        field = field.to(device)
        condition = condition.to(device)

        recon, mu, logvar = model(field, condition)
        loss, recon_loss, kl_loss = cvae_loss(recon, field, mu, logvar, beta, mask_weight)

        total_loss += loss.item()
        total_recon += recon_loss.item()
        total_kl += kl_loss.item()
        n_batches += 1

    return {
        "loss": total_loss / n_batches,
        "recon_loss": total_recon / n_batches,
        "kl_loss": total_kl / n_batches,
    }


def main():
    parser = argparse.ArgumentParser(description="Train CVAE for HVI field prediction")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    # 加载配置
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # 设置随机种子
    seed = cfg["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)

    # 创建输出目录
    for d in [cfg["output"]["checkpoint_dir"], cfg["output"]["log_dir"], cfg["output"]["figure_dir"]]:
        os.makedirs(d, exist_ok=True)

    # 设备
    device = get_device()

    # =========== 数据 ===========
    print("\n" + "=" * 60)
    print("Step 1: 数据准备")
    print("=" * 60)

    splits = split_cases()
    print_split_summary(splits)

    # 归一化统计
    norm_stats_path = os.path.join(cfg["output"]["dir"], "norm_stats.npz")
    if os.path.exists(norm_stats_path):
        print(f"加载已有归一化统计: {norm_stats_path}")
        norm_stats = NormStats.load(norm_stats_path)
    else:
        norm_stats = compute_norm_stats(cfg["data"]["h5_path"], splits["train"])
        norm_stats.save(norm_stats_path)
        print(f"归一化统计已保存: {norm_stats_path}")

    # DataLoaders
    dataloaders = create_dataloaders(
        h5_path=cfg["data"]["h5_path"],
        splits=splits,
        norm_stats=norm_stats,
        resolution=cfg["data"]["resolution"],
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
    )

    print(f"DataLoaders: {', '.join(f'{k}({len(v.dataset)})' for k, v in dataloaders.items())}")

    # =========== 模型 ===========
    print("\n" + "=" * 60)
    print("Step 2: 模型初始化")
    print("=" * 60)

    model = CVAE3D(**cfg["model"]).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,} ({total_params/1e6:.1f}M)")

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["training"]["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg["training"]["epochs"],
        eta_min=cfg["training"]["lr_min"],
    )

    writer = SummaryWriter(cfg["output"]["log_dir"])

    # =========== 训练 ===========
    print("\n" + "=" * 60)
    print("Step 3: 开始训练")
    print("=" * 60)

    tcfg = cfg["training"]
    best_val_loss = float("inf")
    patience_counter = 0
    start_time = time.time()

    for epoch in range(1, tcfg["epochs"] + 1):
        beta = get_beta(epoch, tcfg["beta_warmup_epochs"], tcfg["beta_max"])

        # 训练
        train_metrics = train_one_epoch(
            model, dataloaders["train"], optimizer, device,
            beta=beta,
            mask_weight=tcfg["mask_weight"],
            grad_clip=tcfg["grad_clip"],
            accumulation_steps=tcfg["grad_accumulation_steps"],
            log_interval=tcfg["log_interval"],
        )

        # 验证
        val_metrics = validate(
            model, dataloaders["val"], device,
            beta=beta,
            mask_weight=tcfg["mask_weight"],
        )

        scheduler.step()

        # 记录
        lr = optimizer.param_groups[0]["lr"]
        writer.add_scalar("train/loss", train_metrics["loss"], epoch)
        writer.add_scalar("train/recon_loss", train_metrics["recon_loss"], epoch)
        writer.add_scalar("train/kl_loss", train_metrics["kl_loss"], epoch)
        writer.add_scalar("val/loss", val_metrics["loss"], epoch)
        writer.add_scalar("val/recon_loss", val_metrics["recon_loss"], epoch)
        writer.add_scalar("val/kl_loss", val_metrics["kl_loss"], epoch)
        writer.add_scalar("params/beta", beta, epoch)
        writer.add_scalar("params/lr", lr, epoch)

        elapsed = time.time() - start_time
        print(
            f"Epoch {epoch:3d}/{tcfg['epochs']} | "
            f"Train: {train_metrics['loss']:.4f} (r={train_metrics['recon_loss']:.4f} k={train_metrics['kl_loss']:.2f}) | "
            f"Val: {val_metrics['loss']:.4f} (r={val_metrics['recon_loss']:.4f}) | "
            f"β={beta:.1e} lr={lr:.1e} | {elapsed:.0f}s"
        )

        # 保存最优模型
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": best_val_loss,
                    "config": cfg,
                },
                os.path.join(cfg["output"]["checkpoint_dir"], "best_model.pth"),
            )
            print(f"  → 最优模型已保存 (val_loss={best_val_loss:.4f})")
        else:
            patience_counter += 1

        # 定期保存 checkpoint
        if epoch % tcfg["save_interval"] == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "val_loss": val_metrics["loss"],
                    "config": cfg,
                },
                os.path.join(cfg["output"]["checkpoint_dir"], f"checkpoint_epoch{epoch:04d}.pth"),
            )

        # 可视化重建
        if epoch % tcfg["vis_interval"] == 0:
            path = visualize_reconstruction(
                model, dataloaders["train"].dataset, device, epoch,
                cfg["output"]["figure_dir"],
            )
            print(f"  → 可视化已保存: {path}")

        # 早停
        if patience_counter >= tcfg["patience"]:
            print(f"\n早停触发: 验证集 loss 已 {patience_counter} 个 epoch 未改善")
            break

    # =========== 训练完成 ===========
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"训练完成! 总耗时: {total_time/60:.1f} 分钟")
    print(f"最优验证 loss: {best_val_loss:.4f}")
    print(f"模型保存在: {cfg['output']['checkpoint_dir']}/best_model.pth")
    print("=" * 60)

    writer.close()


if __name__ == "__main__":
    main()
