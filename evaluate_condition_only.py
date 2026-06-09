"""
Condition-only CVAE evaluation.

This script separates three evaluation protocols:
1. reconstruction_upper_bound: x,c -> encoder -> decoder
2. prior_mean_prediction: z=0,c -> decoder
3. prior_sample_mean: mean(decoder(z_i,c)), z_i ~ N(0,I)

The goal is to measure whether the trained CVAE can predict a 3D field from
only the physical condition (thickness, angle), instead of reconstructing a
field that was already passed through the encoder.
"""

import argparse
import csv
import os
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from tqdm import tqdm

from data.dataset import HVIGridDataset, NormStats
from data.split import parse_case_name, split_cases
from models import CVAE3D


CHANNELS = ("Effstr", "density")
METHODS = (
    "reconstruction_upper_bound",
    "prior_mean_prediction",
    "prior_sample_mean",
)


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(np.mean(values)) if values else float("nan")


def compute_metrics(gt: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    """Compute the same normalized-space metrics used by evaluate.py."""
    mse = float(np.mean((gt - pred) ** 2))
    gt_norm = float(np.sqrt(np.mean(gt ** 2)))
    rel_l2 = float(np.sqrt(mse) / max(gt_norm, 1e-10))

    material_mask = np.abs(gt).sum(axis=0) > 1e-6
    if material_mask.sum() > 0:
        gt_mat = gt[:, material_mask]
        pred_mat = pred[:, material_mask]
        mse_material = float(np.mean((gt_mat - pred_mat) ** 2))
        rel_l2_material = float(
            np.sqrt(mse_material) / max(float(np.sqrt(np.mean(gt_mat ** 2))), 1e-10)
        )
    else:
        mse_material = 0.0
        rel_l2_material = 0.0

    metrics = {
        "mse": mse,
        "rel_l2": rel_l2,
        "mse_material": mse_material,
        "rel_l2_material": rel_l2_material,
    }

    for ch_idx, ch_name in enumerate(CHANNELS):
        ch_mse = float(np.mean((gt[ch_idx] - pred[ch_idx]) ** 2))
        ch_norm = float(np.sqrt(np.mean(gt[ch_idx] ** 2)))
        metrics[f"{ch_name.lower()}_mse"] = ch_mse
        metrics[f"{ch_name.lower()}_rel_l2"] = float(
            np.sqrt(ch_mse) / max(ch_norm, 1e-10)
        )

    return metrics


@torch.no_grad()
def predict_protocols(
    model: CVAE3D,
    field: torch.Tensor,
    condition: torch.Tensor,
    num_samples: int,
    generator: torch.Generator,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """
    Return predictions for all protocols plus prior-sampling uncertainty.

    Args:
        field: (1, 2, D, H, W)
        condition: (1, 2)
    """
    recon, _, _ = model(field, condition)

    z0 = torch.zeros(1, model.latent_dim, device=condition.device)
    prior_mean = model.decoder(z0, condition)

    sample_condition = condition.expand(num_samples, -1)
    z = torch.randn(
        num_samples,
        model.latent_dim,
        generator=generator,
        device=condition.device,
    )
    prior_samples = model.decoder(z, sample_condition)
    prior_sample_mean = prior_samples.mean(dim=0, keepdim=True)

    sample_np = prior_samples.detach().cpu().numpy()
    sample_mean_np = sample_np.mean(axis=0)
    uncertainty = {
        "sample_voxel_variance_mean": float(np.var(sample_np, axis=0).mean()),
        "sample_voxel_variance_max": float(np.var(sample_np, axis=0).max()),
        "sample_rel_l2_std": float(
            np.std(
                [
                    compute_metrics(field[0].detach().cpu().numpy(), sample_np[i])[
                        "rel_l2"
                    ]
                    for i in range(num_samples)
                ]
            )
        ),
        "sample_rel_l2_mean": float(
            np.mean(
                [
                    compute_metrics(field[0].detach().cpu().numpy(), sample_np[i])[
                        "rel_l2"
                    ]
                    for i in range(num_samples)
                ]
            )
        ),
    }

    predictions = {
        "reconstruction_upper_bound": recon[0].detach().cpu().numpy(),
        "prior_mean_prediction": prior_mean[0].detach().cpu().numpy(),
        "prior_sample_mean": sample_mean_np,
    }
    return predictions, uncertainty


def aggregate(rows: List[Dict[str, object]], group_keys: List[str]) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[object, ...], List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in group_keys)].append(row)

    out = []
    metric_keys = [
        "mse",
        "rel_l2",
        "effstr_mse",
        "effstr_rel_l2",
        "density_mse",
        "density_rel_l2",
        "mse_material",
        "rel_l2_material",
    ]
    for key, group in sorted(grouped.items(), key=lambda item: item[0]):
        record = {name: value for name, value in zip(group_keys, key)}
        record["num_cases"] = len(group)
        for metric in metric_keys:
            record[f"{metric}_avg"] = _mean(float(r[metric]) for r in group)
        out.append(record)
    return out


def write_csv(path: str, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_split_comparison(summary_rows: List[Dict[str, object]], output_dir: str) -> str:
    splits = ["val", "test_angle", "test_thickness", "test_both"]
    methods = list(METHODS)
    values = {
        (row["method"], row["split"]): float(row["rel_l2_avg"]) * 100
        for row in summary_rows
    }

    x = np.arange(len(splits))
    width = 0.24
    colors = {
        "reconstruction_upper_bound": "#4C78A8",
        "prior_mean_prediction": "#F58518",
        "prior_sample_mean": "#54A24B",
    }

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i, method in enumerate(methods):
        ys = [values.get((method, split), np.nan) for split in splits]
        ax.bar(x + (i - 1) * width, ys, width, label=method, color=colors[method])

    ax.set_ylabel("Relative L2 (%)")
    ax.set_title("CVAE Reconstruction vs Condition-only Prediction")
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    path = os.path.join(output_dir, "fig_split_rel_l2_comparison.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_thickness_focus(group_rows: List[Dict[str, object]], output_dir: str) -> str:
    focus_split = "test_thickness"
    focus_method = "prior_sample_mean"
    rows = [
        r
        for r in group_rows
        if r["split"] == focus_split and r["method"] == focus_method
    ]
    rows = sorted(rows, key=lambda r: float(r["thickness"]))

    x_labels = [str(r["thickness"]) for r in rows]
    rel = [float(r["rel_l2_avg"]) * 100 for r in rows]
    eff = [float(r["effstr_rel_l2_avg"]) * 100 for r in rows]
    den = [float(r["density_rel_l2_avg"]) * 100 for r in rows]

    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, rel, marker="o", linewidth=2, label="overall")
    ax.plot(x, eff, marker="s", linewidth=2, label="Effstr")
    ax.plot(x, den, marker="^", linewidth=2, label="density")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Hold-out thickness")
    ax.set_ylabel("Relative L2 (%)")
    ax.set_title("Condition-only Error by Thickness")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()

    path = os.path.join(output_dir, "fig_condition_only_by_thickness.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def write_markdown_report(
    path: str,
    summary_rows: List[Dict[str, object]],
    thickness_rows: List[Dict[str, object]],
    uncertainty_rows: List[Dict[str, object]],
    num_samples: int,
) -> None:
    by_key = {(r["method"], r["split"]): r for r in summary_rows}
    splits = ["val", "test_angle", "test_thickness", "test_both"]

    lines = [
        "# CVAE condition-only prediction evaluation",
        "",
        "## 核心结论",
        "",
        (
            "本轮新增评估把 CVAE 的“输入真实场后的重建能力”和"
            "“只给 thickness/angle 的真实预测能力”分开统计。"
            f"`prior_sample_mean` 使用 {num_samples} 次先验采样的均值作为主结果。"
        ),
        "",
        "## Split-level Relative L2",
        "",
        "| split | reconstruction upper bound | prior z=0 | prior sample mean |",
        "|---|---:|---:|---:|",
    ]
    for split in splits:
        rec = by_key.get(("reconstruction_upper_bound", split))
        z0 = by_key.get(("prior_mean_prediction", split))
        sm = by_key.get(("prior_sample_mean", split))
        if not (rec and z0 and sm):
            continue
        lines.append(
            "| {split} | {rec:.2f}% | {z0:.2f}% | {sm:.2f}% |".format(
                split=split,
                rec=float(rec["rel_l2_avg"]) * 100,
                z0=float(z0["rel_l2_avg"]) * 100,
                sm=float(sm["rel_l2_avg"]) * 100,
            )
        )

    lines.extend(
        [
            "",
            "## Thickness focus",
            "",
            "| split | method | thickness | cases | overall Rel L2 | Effstr Rel L2 | density Rel L2 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in thickness_rows:
        if row["method"] != "prior_sample_mean":
            continue
        if row["split"] not in {"test_thickness", "test_both"}:
            continue
        lines.append(
            "| {split} | {method} | {thickness} | {n} | {rel:.2f}% | {eff:.2f}% | {den:.2f}% |".format(
                split=row["split"],
                method=row["method"],
                thickness=row["thickness"],
                n=row["num_cases"],
                rel=float(row["rel_l2_avg"]) * 100,
                eff=float(row["effstr_rel_l2_avg"]) * 100,
                den=float(row["density_rel_l2_avg"]) * 100,
            )
        )

    uncertainty_splits = sorted({row["split"] for row in uncertainty_rows})
    lines.extend(
        [
            "",
            "## Uncertainty summary",
            "",
            "| split | cases | sample Rel L2 mean | sample Rel L2 std | mean voxel variance |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for split in uncertainty_splits:
        group = [r for r in uncertainty_rows if r["split"] == split]
        lines.append(
            "| {split} | {n} | {mean:.2f}% | {std:.2f}% | {var:.6f} |".format(
                split=split,
                n=len(group),
                mean=_mean(float(r["sample_rel_l2_mean"]) for r in group) * 100,
                std=_mean(float(r["sample_rel_l2_std"]) for r in group) * 100,
                var=_mean(float(r["sample_voxel_variance_mean"]) for r in group),
            )
        )

    lines.extend(
        [
            "",
            "## 组会表述建议",
            "",
            (
                "当前 checkpoint 的重建上界仍然说明编码器/解码器学到了有效的三维场表示；"
                "condition-only 结果则用于判断它是否已经能作为严格的快速预测模型。"
                "如果 condition-only 与重建上界差距明显，下一步应学习条件先验 "
                "`p(z|thickness, angle)`，让推理阶段不依赖真实物理场编码。"
            ),
        ]
    )

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def select_cases(case_names: List[str], max_cases: int) -> List[str]:
    if max_cases <= 0 or len(case_names) <= max_cases:
        return case_names
    indices = np.linspace(0, len(case_names) - 1, max_cases, dtype=int)
    return [case_names[i] for i in indices]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="outputs/checkpoints/best_model.pth")
    parser.add_argument("--output_dir", default="outputs/condition_only")
    parser.add_argument("--splits", nargs="+", default=["val", "test_angle", "test_thickness", "test_both"])
    parser.add_argument("--num_samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max_cases_per_split",
        type=int,
        default=0,
        help="Use a small deterministic subset for smoke tests. 0 means all cases.",
    )
    args = parser.parse_args()

    _ensure_dir(args.output_dir)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    model = CVAE3D(**cfg["model"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    generator = torch.Generator(device=device.type)
    generator.manual_seed(args.seed)

    norm_stats = NormStats.load(os.path.join(cfg["output"]["dir"], "norm_stats.npz"))
    splits = split_cases()

    detail_rows: List[Dict[str, object]] = []
    uncertainty_rows: List[Dict[str, object]] = []

    print(f"Loaded checkpoint: {args.checkpoint} (epoch {ckpt.get('epoch')})")
    print(f"Device: {device}")
    print(f"Output: {args.output_dir}")

    for split_name in args.splits:
        case_names = splits[split_name]
        case_names = select_cases(case_names, args.max_cases_per_split)
        dataset = HVIGridDataset(
            h5_path=cfg["data"]["h5_path"],
            case_names=case_names,
            norm_stats=norm_stats,
            resolution=cfg["data"]["resolution"],
        )

        for idx in tqdm(range(len(dataset)), desc=f"Evaluating {split_name}"):
            field, condition = dataset[idx]
            field = field.unsqueeze(0).to(device)
            condition = condition.unsqueeze(0).to(device)
            gt = field[0].detach().cpu().numpy()

            predictions, uncertainty = predict_protocols(
                model=model,
                field=field,
                condition=condition,
                num_samples=args.num_samples,
                generator=generator,
            )

            case = dataset.case_names[idx]
            thickness, angle = parse_case_name(case)

            uncertainty_rows.append(
                {
                    "split": split_name,
                    "case": case,
                    "thickness": thickness,
                    "angle": angle,
                    **uncertainty,
                }
            )

            for method, pred in predictions.items():
                metrics = compute_metrics(gt, pred)
                detail_rows.append(
                    {
                        "method": method,
                        "split": split_name,
                        "case": case,
                        "thickness": thickness,
                        "angle": angle,
                        **metrics,
                    }
                )

    metric_fieldnames = [
        "method",
        "split",
        "case",
        "thickness",
        "angle",
        "mse",
        "rel_l2",
        "effstr_mse",
        "effstr_rel_l2",
        "density_mse",
        "density_rel_l2",
        "mse_material",
        "rel_l2_material",
    ]
    uncertainty_fieldnames = [
        "split",
        "case",
        "thickness",
        "angle",
        "sample_voxel_variance_mean",
        "sample_voxel_variance_max",
        "sample_rel_l2_mean",
        "sample_rel_l2_std",
    ]

    summary_by_split = aggregate(detail_rows, ["method", "split"])
    by_thickness = aggregate(detail_rows, ["method", "split", "thickness"])
    by_angle = aggregate(detail_rows, ["method", "split", "angle"])

    write_csv(
        os.path.join(args.output_dir, "condition_only_details.csv"),
        detail_rows,
        metric_fieldnames,
    )
    write_csv(
        os.path.join(args.output_dir, "condition_only_summary_by_split.csv"),
        summary_by_split,
        ["method", "split", "num_cases"] + [k for k in summary_by_split[0] if k.endswith("_avg")],
    )
    write_csv(
        os.path.join(args.output_dir, "condition_only_by_thickness.csv"),
        by_thickness,
        ["method", "split", "thickness", "num_cases"] + [k for k in by_thickness[0] if k.endswith("_avg")],
    )
    write_csv(
        os.path.join(args.output_dir, "condition_only_by_angle.csv"),
        by_angle,
        ["method", "split", "angle", "num_cases"] + [k for k in by_angle[0] if k.endswith("_avg")],
    )
    write_csv(
        os.path.join(args.output_dir, "condition_only_uncertainty_by_case.csv"),
        uncertainty_rows,
        uncertainty_fieldnames,
    )

    split_fig = plot_split_comparison(summary_by_split, args.output_dir)
    thickness_fig = plot_thickness_focus(by_thickness, args.output_dir)
    report_path = os.path.join(args.output_dir, "group_meeting_condition_only_summary.md")
    write_markdown_report(
        report_path,
        summary_by_split,
        by_thickness,
        uncertainty_rows,
        args.num_samples,
    )

    print("\nSaved outputs:")
    print(f"  detail CSV: {os.path.join(args.output_dir, 'condition_only_details.csv')}")
    print(f"  split summary: {os.path.join(args.output_dir, 'condition_only_summary_by_split.csv')}")
    print(f"  thickness summary: {os.path.join(args.output_dir, 'condition_only_by_thickness.csv')}")
    print(f"  angle summary: {os.path.join(args.output_dir, 'condition_only_by_angle.csv')}")
    print(f"  uncertainty: {os.path.join(args.output_dir, 'condition_only_uncertainty_by_case.csv')}")
    print(f"  split figure: {split_fig}")
    print(f"  thickness figure: {thickness_fig}")
    print(f"  markdown report: {report_path}")


if __name__ == "__main__":
    main()
