"""
评估脚本

在各测试集上评估训练好的 CVAE 模型，计算 MSE、Relative L2 等指标，
生成可视化对比图。

用法:
    python evaluate.py [--checkpoint outputs/checkpoints/best_model.pth]
"""

import os
import argparse
import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from data.split import split_cases, parse_case_name
from data.dataset import NormStats, HVIGridDataset, normalize_condition
from models import CVAE3D


@torch.no_grad()
def evaluate_dataset(model, dataset, device):
    """
    评估模型在单个数据集上的表现

    Returns:
        dict with per-sample and aggregate metrics
    """
    model.eval()
    results = []

    for idx in range(len(dataset)):
        field, condition = dataset[idx]
        field = field.unsqueeze(0).to(device)
        condition = condition.unsqueeze(0).to(device)

        recon, mu, logvar = model(field, condition)

        gt = field[0].cpu().numpy()
        pred = recon[0].cpu().numpy()

        # 全场指标
        mse = np.mean((gt - pred) ** 2)
        gt_norm = np.sqrt(np.mean(gt ** 2))
        rel_l2 = np.sqrt(mse) / max(gt_norm, 1e-10)

        # 材料区域指标
        material_mask = np.abs(gt).sum(axis=0) > 1e-6
        if material_mask.sum() > 0:
            gt_mat = gt[:, material_mask]
            pred_mat = pred[:, material_mask]
            mse_material = np.mean((gt_mat - pred_mat) ** 2)
            rel_l2_material = np.sqrt(mse_material) / max(np.sqrt(np.mean(gt_mat ** 2)), 1e-10)
        else:
            mse_material = 0.0
            rel_l2_material = 0.0

        # 每通道指标
        per_channel = {}
        for ch, name in enumerate(["Effstr", "density"]):
            ch_mse = np.mean((gt[ch] - pred[ch]) ** 2)
            ch_norm = np.sqrt(np.mean(gt[ch] ** 2))
            per_channel[name] = {
                "mse": ch_mse,
                "rel_l2": np.sqrt(ch_mse) / max(ch_norm, 1e-10),
            }

        t, a = parse_case_name(dataset.case_names[idx])
        results.append({
            "case": dataset.case_names[idx],
            "thickness": t,
            "angle": a,
            "mse": mse,
            "rel_l2": rel_l2,
            "mse_material": mse_material,
            "rel_l2_material": rel_l2_material,
            "per_channel": per_channel,
        })

    # 汇总统计
    mse_avg = np.mean([r["mse"] for r in results])
    rel_l2_avg = np.mean([r["rel_l2"] for r in results])
    mse_mat_avg = np.mean([r["mse_material"] for r in results])
    rel_l2_mat_avg = np.mean([r["rel_l2_material"] for r in results])

    return {
        "samples": results,
        "mse_avg": mse_avg,
        "rel_l2_avg": rel_l2_avg,
        "mse_material_avg": mse_mat_avg,
        "rel_l2_material_avg": rel_l2_mat_avg,
    }


def visualize_comparison(
    model, dataset, device, save_dir, split_name, num_samples=4
):
    """可视化真实场 vs 预测场的中心截面对比"""
    model.eval()
    indices = np.linspace(0, len(dataset) - 1, min(num_samples, len(dataset)), dtype=int)

    fig, axes = plt.subplots(len(indices), 6, figsize=(24, 4 * len(indices)))
    if len(indices) == 1:
        axes = axes[np.newaxis, :]

    for row, idx in enumerate(indices):
        field, condition = dataset[idx]
        field_dev = field.unsqueeze(0).to(device)
        condition_dev = condition.unsqueeze(0).to(device)

        with torch.no_grad():
            recon, _, _ = model(field_dev, condition_dev)

        gt = field.numpy()
        pred = recon[0].cpu().numpy()
        z_slice = gt.shape[-1] // 2

        t, a = parse_case_name(dataset.case_names[idx])

        for ch, ch_name in enumerate(["Effstr", "density"]):
            col = ch * 3
            gt_slice = gt[ch, :, :, z_slice]
            pred_slice = pred[ch, :, :, z_slice]
            err_slice = np.abs(gt_slice - pred_slice)

            vmax = max(gt_slice.max(), 1e-6)

            axes[row, col].imshow(gt_slice, cmap="hot", vmin=0, vmax=vmax)
            axes[row, col].set_title(f"GT {ch_name}\nt={t}, a={a}")
            axes[row, col].axis("off")

            axes[row, col + 1].imshow(pred_slice, cmap="hot", vmin=0, vmax=vmax)
            axes[row, col + 1].set_title(f"Pred {ch_name}")
            axes[row, col + 1].axis("off")

            im = axes[row, col + 2].imshow(err_slice, cmap="viridis", vmin=0, vmax=vmax * 0.2)
            axes[row, col + 2].set_title(f"|Error|")
            axes[row, col + 2].axis("off")

    plt.suptitle(f"Reconstruction Comparison — {split_name}", fontsize=14, y=1.02)
    plt.tight_layout()
    save_path = os.path.join(save_dir, f"comparison_{split_name}.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/best_model.pth")
    parser.add_argument("--output_dir", type=str, default="outputs/figures")
    args = parser.parse_args()

    # 加载 checkpoint
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]

    # 设备
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # 模型
    model = CVAE3D(**cfg["model"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    print(f"模型加载自: {args.checkpoint} (epoch {ckpt['epoch']})")

    # 数据
    norm_stats = NormStats.load(os.path.join(cfg["output"]["dir"], "norm_stats.npz"))
    splits = split_cases()

    os.makedirs(args.output_dir, exist_ok=True)

    # 评估各测试集
    import csv
    test_splits = ["test_thickness", "test_angle", "test_both", "val"]

    all_rows = []  # for CSV

    for split_name in test_splits:
        if split_name not in splits or not splits[split_name]:
            continue

        dataset = HVIGridDataset(
            h5_path=cfg["data"]["h5_path"],
            case_names=splits[split_name],
            norm_stats=norm_stats,
            resolution=cfg["data"]["resolution"],
        )

        results = evaluate_dataset(model, dataset, device)

        # --- 汇总：分通道 ---
        effstr_rel = np.mean([r["per_channel"]["Effstr"]["rel_l2"] for r in results["samples"]])
        density_rel = np.mean([r["per_channel"]["density"]["rel_l2"] for r in results["samples"]])
        effstr_mse = np.mean([r["per_channel"]["Effstr"]["mse"] for r in results["samples"]])
        density_mse = np.mean([r["per_channel"]["density"]["mse"] for r in results["samples"]])

        print(f"\n{'='*80}")
        print(f"  {split_name}  ({len(results['samples'])} 个工况)")
        print(f"{'='*80}")
        print(f"  {'指标':12s} | {'整体':>10s} | {'Effstr':>10s} | {'density':>10s} | {'材料区域':>10s}")
        print(f"  {'-'*60}")
        print(f"  {'MSE':12s} | {results['mse_avg']:10.6f} | {effstr_mse:10.6f} | {density_mse:10.6f} | {results['mse_material_avg']:10.6f}")
        print(f"  {'Rel L2':12s} | {results['rel_l2_avg']*100:9.2f}% | {effstr_rel*100:9.2f}% | {density_rel*100:9.2f}% | {results['rel_l2_material_avg']*100:9.2f}%")

        # --- 每个工况的详细结果 ---
        print(f"\n  逐工况明细:")
        print(f"  {'工况':25s} | {'t':>5s} | {'a':>5s} | {'Rel L2':>8s} | {'Effstr':>8s} | {'density':>8s} | {'材料区域':>8s}")
        print(f"  {'-'*78}")
        for r in sorted(results["samples"], key=lambda x: (x["thickness"], x["angle"])):
            print(
                f"  {r['case']:25s} | {r['thickness']:5.1f} | {r['angle']:5.0f} | "
                f"{r['rel_l2']*100:7.2f}% | "
                f"{r['per_channel']['Effstr']['rel_l2']*100:7.2f}% | "
                f"{r['per_channel']['density']['rel_l2']*100:7.2f}% | "
                f"{r['rel_l2_material']*100:7.2f}%"
            )
            all_rows.append({
                "split": split_name,
                "case": r["case"],
                "thickness": r["thickness"],
                "angle": r["angle"],
                "mse": r["mse"],
                "rel_l2": r["rel_l2"],
                "effstr_mse": r["per_channel"]["Effstr"]["mse"],
                "effstr_rel_l2": r["per_channel"]["Effstr"]["rel_l2"],
                "density_mse": r["per_channel"]["density"]["mse"],
                "density_rel_l2": r["per_channel"]["density"]["rel_l2"],
                "mse_material": r["mse_material"],
                "rel_l2_material": r["rel_l2_material"],
            })

        # 可视化
        path = visualize_comparison(model, dataset, device, args.output_dir, split_name)
        print(f"  可视化: {path}")

    # 保存 CSV
    csv_path = os.path.join(args.output_dir, "evaluation_details.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "split", "case", "thickness", "angle",
            "mse", "rel_l2", "effstr_mse", "effstr_rel_l2",
            "density_mse", "density_rel_l2", "mse_material", "rel_l2_material",
        ])
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\n详细结果已保存: {csv_path}")


if __name__ == "__main__":
    main()
