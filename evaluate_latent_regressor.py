"""
Condition-aware latent regressor for the trained CVAE.

This is a lightweight next step after condition-only prior evaluation:
instead of sampling z from N(0,I), encode training fields to latent means
mu = Encoder(x,c), fit a small regressor c -> mu, and decode the predicted
latent vector with the existing CVAE decoder.

The experiment is intentionally post-hoc: it reuses the trained CVAE checkpoint
and does not retrain the 3D encoder/decoder.
"""

import argparse
import csv
import os
import warnings
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.kernel_ridge import KernelRidge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from tqdm import tqdm

from data.dataset import HVIGridDataset, NormStats
from data.split import parse_case_name, split_cases
from evaluate_condition_only import aggregate, compute_metrics, write_csv
from models import CVAE3D


warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")

SPLITS = ["val", "test_angle", "test_thickness", "test_both"]
METRIC_COLUMNS = [
    "mse",
    "rel_l2",
    "effstr_mse",
    "effstr_rel_l2",
    "density_mse",
    "density_rel_l2",
    "mse_material",
    "rel_l2_material",
]


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(np.mean(values)) if values else float("nan")


def _pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def select_cases(case_names: List[str], max_cases: int) -> List[str]:
    if max_cases <= 0 or len(case_names) <= max_cases:
        return case_names
    indices = np.linspace(0, len(case_names) - 1, max_cases, dtype=int)
    return [case_names[i] for i in indices]


@torch.no_grad()
def encode_latents(
    model: CVAE3D,
    dataset: HVIGridDataset,
    device: torch.device,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Return normalized conditions X and encoder means Y for the dataset."""
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []

    for start in tqdm(range(0, len(dataset), batch_size), desc="Encoding train latents"):
        fields = []
        conditions = []
        end = min(start + batch_size, len(dataset))
        for idx in range(start, end):
            field, condition = dataset[idx]
            fields.append(field)
            conditions.append(condition)

        field_batch = torch.stack(fields, dim=0).to(device)
        condition_batch = torch.stack(conditions, dim=0).to(device)
        mu, _ = model.encoder(field_batch, condition_batch)

        xs.append(condition_batch.detach().cpu().numpy())
        ys.append(mu.detach().cpu().numpy())

    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), dataset.case_names


def build_candidates() -> Dict[str, object]:
    return {
        "poly2_ridge": make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False),
            StandardScaler(),
            Ridge(alpha=1.0),
        ),
        "poly3_ridge": make_pipeline(
            PolynomialFeatures(degree=3, include_bias=False),
            StandardScaler(),
            Ridge(alpha=1.0),
        ),
        "poly5_ridge": make_pipeline(
            PolynomialFeatures(degree=5, include_bias=False),
            StandardScaler(),
            Ridge(alpha=1.0),
        ),
        "knn4_distance": KNeighborsRegressor(n_neighbors=4, weights="distance"),
        "knn8_distance": KNeighborsRegressor(n_neighbors=8, weights="distance"),
        "knn16_distance": KNeighborsRegressor(n_neighbors=16, weights="distance"),
        "kernel_ridge_rbf": KernelRidge(alpha=1e-2, kernel="rbf", gamma=8.0),
    }


def condition_array(thickness: float, angle: float) -> np.ndarray:
    return np.array([(thickness - 1.0) / 2.0, angle / 30.0], dtype=np.float32)


@torch.no_grad()
def decode_latent(
    model: CVAE3D,
    z: np.ndarray,
    condition: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    z_tensor = torch.from_numpy(z.astype(np.float32)).unsqueeze(0).to(device)
    condition_tensor = condition.unsqueeze(0).to(device)
    pred = model.decoder(z_tensor, condition_tensor)
    return pred[0].detach().cpu().numpy()


@torch.no_grad()
def evaluate_regressor(
    model: CVAE3D,
    regressor,
    dataset: HVIGridDataset,
    split_name: str,
    method_name: str,
    device: torch.device,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for idx in tqdm(range(len(dataset)), desc=f"Evaluating {method_name} on {split_name}"):
        field, condition = dataset[idx]
        case = dataset.case_names[idx]
        thickness, angle = parse_case_name(case)
        x = condition_array(thickness, angle).reshape(1, -1)
        z_pred = regressor.predict(x)[0]
        pred = decode_latent(model, z_pred, condition, device)
        gt = field.numpy()
        metrics = compute_metrics(gt, pred)
        rows.append(
            {
                "method": method_name,
                "split": split_name,
                "case": case,
                "thickness": thickness,
                "angle": angle,
                **metrics,
            }
        )
    return rows


def load_condition_only_summary(path: str) -> Dict[Tuple[str, str], Dict[str, str]]:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {(r["method"], r["split"]): r for r in rows}


def plot_split_comparison(
    latent_summary: List[Dict[str, object]],
    condition_only_summary: Dict[Tuple[str, str], Dict[str, str]],
    output_dir: str,
) -> str:
    latent_by_split = {
        row["split"]: float(row["rel_l2_avg"]) * 100
        for row in latent_summary
        if row["method"] == "latent_regressor"
    }
    rec = {
        split: float(condition_only_summary[("reconstruction_upper_bound", split)]["rel_l2_avg"]) * 100
        for split in SPLITS
        if ("reconstruction_upper_bound", split) in condition_only_summary
    }
    prior = {
        split: float(condition_only_summary[("prior_sample_mean", split)]["rel_l2_avg"]) * 100
        for split in SPLITS
        if ("prior_sample_mean", split) in condition_only_summary
    }

    x = np.arange(len(SPLITS))
    width = 0.26
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(x - width, [rec.get(s, np.nan) for s in SPLITS], width, label="reconstruction upper bound", color="#4C78A8")
    ax.bar(x, [prior.get(s, np.nan) for s in SPLITS], width, label="prior sample mean", color="#F58518")
    ax.bar(x + width, [latent_by_split.get(s, np.nan) for s in SPLITS], width, label="latent regressor", color="#54A24B")
    ax.set_title("Condition-aware Latent Regressor vs Prior Sampling")
    ax.set_ylabel("Relative L2 (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(SPLITS)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path = os.path.join(output_dir, "fig_latent_regressor_vs_prior.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_thickness_comparison(
    latent_by_thickness: List[Dict[str, object]],
    condition_only_by_thickness_path: str,
    output_dir: str,
) -> str:
    prior_rows = []
    if os.path.exists(condition_only_by_thickness_path):
        with open(condition_only_by_thickness_path) as f:
            prior_rows = list(csv.DictReader(f))

    split = "test_thickness"
    thicknesses = [1.5, 2.0, 2.5]
    latent = {
        float(r["thickness"]): float(r["rel_l2_avg"]) * 100
        for r in latent_by_thickness
        if r["method"] == "latent_regressor" and r["split"] == split
    }
    prior = {
        float(r["thickness"]): float(r["rel_l2_avg"]) * 100
        for r in prior_rows
        if r["method"] == "prior_sample_mean" and r["split"] == split
    }

    x = np.arange(len(thicknesses))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, [prior.get(t, np.nan) for t in thicknesses], width, label="prior sample mean", color="#F58518")
    ax.bar(x + width / 2, [latent.get(t, np.nan) for t in thicknesses], width, label="latent regressor", color="#54A24B")
    ax.set_title("test_thickness Error by Hold-out Thickness")
    ax.set_xlabel("Hold-out thickness")
    ax.set_ylabel("Relative L2 (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in thicknesses])
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path = os.path.join(output_dir, "fig_latent_regressor_by_thickness.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def write_report(
    output_dir: str,
    best_name: str,
    candidate_rows: List[Dict[str, object]],
    latent_summary: List[Dict[str, object]],
    latent_by_thickness: List[Dict[str, object]],
    condition_only_summary: Dict[Tuple[str, str], Dict[str, str]],
) -> str:
    by_split = {
        row["split"]: row
        for row in latent_summary
        if row["method"] == "latent_regressor"
    }
    report = [
        "# Condition-aware latent regressor",
        "",
        "## 核心结论",
        "",
        (
            "本轮实验不重训 3D CVAE，而是复用已有 encoder/decoder："
            "先用 encoder 将训练集物理场编码为 latent mean，再训练轻量回归器学习 "
            "`(thickness, angle) -> z`，最后用 decoder 做 condition-only prediction。"
        ),
        "",
        f"验证集选择的最佳回归器是 `{best_name}`。",
        "",
        "## Candidate validation",
        "",
        "| regressor | val Rel L2 | val Effstr | val density |",
        "|---|---:|---:|---:|",
    ]
    for row in sorted(candidate_rows, key=lambda r: float(r["rel_l2_avg"])):
        report.append(
            "| {name} | {rel} | {eff} | {den} |".format(
                name=row["candidate"],
                rel=_pct(float(row["rel_l2_avg"])),
                eff=_pct(float(row["effstr_rel_l2_avg"])),
                den=_pct(float(row["density_rel_l2_avg"])),
            )
        )

    report.extend(
        [
            "",
            "## Split-level comparison",
            "",
            "| split | reconstruction upper bound | prior sample mean | latent regressor |",
            "|---|---:|---:|---:|",
        ]
    )
    for split in SPLITS:
        rec = condition_only_summary.get(("reconstruction_upper_bound", split))
        prior = condition_only_summary.get(("prior_sample_mean", split))
        lat = by_split.get(split)
        if not lat:
            continue
        report.append(
            "| {split} | {rec} | {prior} | {latent} |".format(
                split=split,
                rec=_pct(float(rec["rel_l2_avg"])) if rec else "n/a",
                prior=_pct(float(prior["rel_l2_avg"])) if prior else "n/a",
                latent=_pct(float(lat["rel_l2_avg"])),
            )
        )

    report.extend(
        [
            "",
            "## Thickness focus",
            "",
            "| split | thickness | cases | latent Rel L2 | Effstr | density |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in latent_by_thickness:
        if row["method"] != "latent_regressor":
            continue
        if row["split"] not in {"test_thickness", "test_both"}:
            continue
        report.append(
            "| {split} | {thickness} | {n} | {rel} | {eff} | {den} |".format(
                split=row["split"],
                thickness=row["thickness"],
                n=row["num_cases"],
                rel=_pct(float(row["rel_l2_avg"])),
                eff=_pct(float(row["effstr_rel_l2_avg"])),
                den=_pct(float(row["density_rel_l2_avg"])),
            )
        )

    report.extend(
        [
            "",
            "## 组会表述建议",
            "",
            (
                "这一步可以表述为：我们针对标准正态 prior 导致 condition-only 误差升高的问题，"
                "做了一个无需重训大模型的 condition-aware latent bridge。"
                "如果 latent regressor 明显优于 prior sampling，就说明优化方向成立；"
                "下一步可把这个后处理桥接升级为端到端 Conditional Prior CVAE。"
            ),
        ]
    )
    path = os.path.join(output_dir, "group_meeting_latent_regressor_summary.md")
    with open(path, "w") as f:
        f.write("\n".join(report) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="outputs/checkpoints/best_model.pth")
    parser.add_argument("--output_dir", default="outputs/latent_regressor")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_cases_per_split", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    _ensure_dir(args.output_dir)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    model = CVAE3D(**cfg["model"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    norm_stats = NormStats.load(os.path.join(cfg["output"]["dir"], "norm_stats.npz"))
    splits = split_cases()

    print(f"Loaded checkpoint: {args.checkpoint} (epoch {ckpt.get('epoch')})")
    print(f"Device: {device}")
    print(f"Output: {args.output_dir}")

    train_cases = select_cases(splits["train"], args.max_cases_per_split)
    train_dataset = HVIGridDataset(
        h5_path=cfg["data"]["h5_path"],
        case_names=train_cases,
        norm_stats=norm_stats,
        resolution=cfg["data"]["resolution"],
    )
    x_train, z_train, _ = encode_latents(model, train_dataset, device, args.batch_size)
    del train_dataset

    candidates = build_candidates()
    fitted = {}
    candidate_rows: List[Dict[str, object]] = []

    val_cases = select_cases(splits["val"], args.max_cases_per_split)
    val_dataset = HVIGridDataset(
        h5_path=cfg["data"]["h5_path"],
        case_names=val_cases,
        norm_stats=norm_stats,
        resolution=cfg["data"]["resolution"],
    )

    for name, regressor in candidates.items():
        print(f"\nFitting candidate: {name}")
        regressor.fit(x_train, z_train)
        rows = evaluate_regressor(model, regressor, val_dataset, "val", name, device)
        summary = aggregate(rows, ["method", "split"])[0]
        summary["candidate"] = name
        candidate_rows.append(summary)
        fitted[name] = regressor
        print(f"  val Rel L2: {float(summary['rel_l2_avg']) * 100:.2f}%")

    best_row = min(candidate_rows, key=lambda r: float(r["rel_l2_avg"]))
    best_name = best_row["candidate"]
    best_regressor = fitted[best_name]
    print(f"\nBest candidate: {best_name} (val Rel L2={float(best_row['rel_l2_avg']) * 100:.2f}%)")

    detail_rows: List[Dict[str, object]] = []
    for split_name in SPLITS:
        case_names = select_cases(splits[split_name], args.max_cases_per_split)
        dataset = HVIGridDataset(
            h5_path=cfg["data"]["h5_path"],
            case_names=case_names,
            norm_stats=norm_stats,
            resolution=cfg["data"]["resolution"],
        )
        detail_rows.extend(
            evaluate_regressor(model, best_regressor, dataset, split_name, "latent_regressor", device)
        )

    fieldnames = [
        "method",
        "split",
        "case",
        "thickness",
        "angle",
        *METRIC_COLUMNS,
    ]
    summary_rows = aggregate(detail_rows, ["method", "split"])
    by_thickness = aggregate(detail_rows, ["method", "split", "thickness"])
    by_angle = aggregate(detail_rows, ["method", "split", "angle"])

    write_csv(os.path.join(args.output_dir, "latent_regressor_details.csv"), detail_rows, fieldnames)
    write_csv(
        os.path.join(args.output_dir, "latent_regressor_summary_by_split.csv"),
        summary_rows,
        ["method", "split", "num_cases"] + [k for k in summary_rows[0] if k.endswith("_avg")],
    )
    write_csv(
        os.path.join(args.output_dir, "latent_regressor_by_thickness.csv"),
        by_thickness,
        ["method", "split", "thickness", "num_cases"] + [k for k in by_thickness[0] if k.endswith("_avg")],
    )
    write_csv(
        os.path.join(args.output_dir, "latent_regressor_by_angle.csv"),
        by_angle,
        ["method", "split", "angle", "num_cases"] + [k for k in by_angle[0] if k.endswith("_avg")],
    )
    write_csv(
        os.path.join(args.output_dir, "latent_regressor_candidate_validation.csv"),
        candidate_rows,
        [
            "candidate",
            "method",
            "split",
            "num_cases",
            *[k for k in candidate_rows[0] if k.endswith("_avg")],
        ],
    )

    condition_only_summary = load_condition_only_summary(
        os.path.join("outputs", "condition_only", "condition_only_summary_by_split.csv")
    )
    plot_split_comparison(summary_rows, condition_only_summary, args.output_dir)
    plot_thickness_comparison(
        by_thickness,
        os.path.join("outputs", "condition_only", "condition_only_by_thickness.csv"),
        args.output_dir,
    )
    report_path = write_report(
        args.output_dir,
        best_name,
        candidate_rows,
        summary_rows,
        by_thickness,
        condition_only_summary,
    )

    print("\nSaved outputs:")
    print(f"  candidate validation: {os.path.join(args.output_dir, 'latent_regressor_candidate_validation.csv')}")
    print(f"  split summary: {os.path.join(args.output_dir, 'latent_regressor_summary_by_split.csv')}")
    print(f"  thickness summary: {os.path.join(args.output_dir, 'latent_regressor_by_thickness.csv')}")
    print(f"  report: {report_path}")


if __name__ == "__main__":
    main()
