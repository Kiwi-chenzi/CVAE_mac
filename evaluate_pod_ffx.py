"""
Evaluate the POD/PCA + FFX baseline against the existing CVAE split protocol.

This script keeps the comparison fair with the current CVAE evaluation:
- same grid_data.h5 source
- same split_cases() structured hold-out split
- same 64^3 cached, normalized fields from HVIGridDataset
- same normalized-space metrics as evaluate.py

Examples:
    python evaluate_pod_ffx.py --smoke
    python evaluate_pod_ffx.py --n_components 10
    python evaluate_pod_ffx.py --n_components 10 20 50 --skip_figures
"""

import argparse
import contextlib
import csv
import io
import os
import time
import warnings
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.decomposition import PCA

from data.dataset import HVIGridDataset, NormStats
from data.split import parse_case_name, split_cases
from FFX import model_process, predict as ffx_predict
from models import CVAE3D


CHANNELS = ("Effstr", "density")
TEST_SPLITS = ("test_thickness", "test_angle", "test_both", "val")


def select_cases(cases: List[str], max_cases: Optional[int]) -> List[str]:
    if max_cases is None or max_cases <= 0:
        return cases
    return cases[:max_cases]


def metrics_for_sample(gt: np.ndarray, pred: np.ndarray) -> Dict[str, object]:
    if not np.isfinite(gt).all():
        raise ValueError("Ground-truth field contains NaN or inf values.")
    if not np.isfinite(pred).all():
        raise ValueError("Predicted field contains NaN or inf values.")

    mse = float(np.mean((gt - pred) ** 2))
    gt_norm = float(np.sqrt(np.mean(gt ** 2)))
    rel_l2 = float(np.sqrt(mse) / max(gt_norm, 1e-10))

    material_mask = np.abs(gt).sum(axis=0) > 1e-6
    if material_mask.sum() > 0:
        gt_mat = gt[:, material_mask]
        pred_mat = pred[:, material_mask]
        mse_material = float(np.mean((gt_mat - pred_mat) ** 2))
        rel_l2_material = float(
            np.sqrt(mse_material) / max(np.sqrt(np.mean(gt_mat ** 2)), 1e-10)
        )
    else:
        mse_material = 0.0
        rel_l2_material = 0.0

    per_channel = {}
    for ch, name in enumerate(CHANNELS):
        ch_mse = float(np.mean((gt[ch] - pred[ch]) ** 2))
        ch_norm = float(np.sqrt(np.mean(gt[ch] ** 2)))
        per_channel[name] = {
            "mse": ch_mse,
            "rel_l2": float(np.sqrt(ch_mse) / max(ch_norm, 1e-10)),
        }

    return {
        "mse": mse,
        "rel_l2": rel_l2,
        "mse_material": mse_material,
        "rel_l2_material": rel_l2_material,
        "per_channel": per_channel,
    }


def fit_channel_pod_ffx(
    train_fields: np.ndarray,
    train_conditions: np.ndarray,
    n_components: int,
    channel_idx: int,
    l1_ratio: float,
    quiet: bool,
) -> Dict[str, object]:
    channel_name = CHANNELS[channel_idx]
    x_train = train_fields[:, channel_idx].reshape(train_fields.shape[0], -1)

    pca_start = time.time()
    pca = PCA(n_components=n_components, svd_solver="auto", random_state=42)
    scores = pca.fit_transform(x_train)
    pca_time = time.time() - pca_start

    models = []
    ffx_fit_time = 0.0
    for comp_idx in range(scores.shape[1]):
        print(f"    {channel_name}: fitting FFX component {comp_idx + 1}/{scores.shape[1]}")
        fit_start = time.time()
        if quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                coef, mapping = model_process(train_conditions, scores[:, comp_idx], l1_ratio)
        else:
            coef, mapping = model_process(train_conditions, scores[:, comp_idx], l1_ratio)
        ffx_fit_time += time.time() - fit_start
        models.append((coef, mapping))

    explained_ratio = pca.explained_variance_ratio_
    return {
        "channel": channel_name,
        "pca": pca,
        "models": models,
        "explained_variance_ratio": explained_ratio,
        "cumulative_explained_variance": float(np.sum(explained_ratio)),
        "pca_fit_time_sec": pca_time,
        "ffx_fit_time_sec": ffx_fit_time,
    }


def predict_channel(model_bundle: Dict[str, object], conditions: np.ndarray) -> Tuple[np.ndarray, float]:
    predict_start = time.time()
    component_preds = np.zeros((len(conditions), len(model_bundle["models"])), dtype=np.float32)
    for comp_idx, (coef, mapping) in enumerate(model_bundle["models"]):
        component_preds[:, comp_idx] = ffx_predict(coef, mapping, conditions)
    field_flat = model_bundle["pca"].inverse_transform(component_preds)
    return field_flat, time.time() - predict_start


def predict_pod_ffx(
    channel_models: List[Dict[str, object]],
    conditions: np.ndarray,
    resolution: int,
) -> Tuple[np.ndarray, float]:
    pred = np.zeros((len(conditions), len(CHANNELS), resolution, resolution, resolution), dtype=np.float32)
    total_predict_time = 0.0
    for ch, model_bundle in enumerate(channel_models):
        flat, elapsed = predict_channel(model_bundle, conditions)
        pred[:, ch] = flat.reshape(len(conditions), resolution, resolution, resolution)
        total_predict_time += elapsed
    return pred, total_predict_time


def evaluate_predictions(
    split_name: str,
    case_names: List[str],
    gt_fields: np.ndarray,
    pred_fields: np.ndarray,
    n_components: int,
    fit_time_sec: float,
    predict_time_sec: float,
) -> List[Dict[str, object]]:
    rows = []
    per_sample_predict_time = predict_time_sec / max(len(case_names), 1)
    for idx, case_name in enumerate(case_names):
        t, a = parse_case_name(case_name)
        metrics = metrics_for_sample(gt_fields[idx], pred_fields[idx])
        rows.append({
            "model": "POD+FFX",
            "n_components": n_components,
            "split": split_name,
            "case": case_name,
            "thickness": t,
            "angle": a,
            "mse": metrics["mse"],
            "rel_l2": metrics["rel_l2"],
            "effstr_mse": metrics["per_channel"]["Effstr"]["mse"],
            "effstr_rel_l2": metrics["per_channel"]["Effstr"]["rel_l2"],
            "density_mse": metrics["per_channel"]["density"]["mse"],
            "density_rel_l2": metrics["per_channel"]["density"]["rel_l2"],
            "mse_material": metrics["mse_material"],
            "rel_l2_material": metrics["rel_l2_material"],
            "fit_time_sec": fit_time_sec,
            "predict_time_sec": predict_time_sec,
            "predict_time_per_case_sec": per_sample_predict_time,
        })
    return rows


def aggregate_rows(rows: Iterable[Dict[str, object]], metric_prefix: str = "") -> List[Dict[str, object]]:
    grouped: Dict[Tuple[object, str, str], List[Dict[str, object]]] = {}
    for row in rows:
        key = (row.get("n_components", ""), row["split"], row.get("model", ""))
        grouped.setdefault(key, []).append(row)

    summary = []
    metrics = [
        "mse", "rel_l2", "effstr_mse", "effstr_rel_l2",
        "density_mse", "density_rel_l2", "mse_material", "rel_l2_material",
    ]
    for (n_components, split_name, model), items in sorted(grouped.items(), key=lambda x: (str(x[0][0]), x[0][1], x[0][2])):
        out = {
            "model": model,
            "n_components": n_components,
            "split": split_name,
            "num_cases": len(items),
        }
        for metric in metrics:
            out[f"{metric_prefix}{metric}_avg"] = float(np.mean([float(item[metric]) for item in items]))
        for optional in ("fit_time_sec", "predict_time_sec", "predict_time_per_case_sec"):
            if optional in items[0]:
                out[optional] = float(np.mean([float(item[optional]) for item in items]))
        summary.append(out)
    return summary


def write_csv(path: str, rows: List[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        return
    fieldnames = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_cvae_model(checkpoint_path: str) -> Tuple[Optional[CVAE3D], Optional[Dict[str, object]]]:
    if not os.path.exists(checkpoint_path):
        print(f"CVAE checkpoint not found, skipping CVAE figure overlays: {checkpoint_path}")
        return None, None
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = CVAE3D(**cfg["model"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg


@torch.no_grad()
def cvae_reconstruct(model: CVAE3D, fields: np.ndarray, conditions: np.ndarray) -> np.ndarray:
    device = torch.device("cpu")
    model.to(device)
    preds = []
    for idx in range(len(fields)):
        field = torch.from_numpy(fields[idx]).unsqueeze(0).to(device)
        condition = torch.from_numpy(conditions[idx]).unsqueeze(0).to(device)
        recon, _, _ = model(field, condition)
        preds.append(recon[0].cpu().numpy())
    return np.stack(preds).astype(np.float32)


def visual_indices(num_cases: int, num_samples: int = 4) -> np.ndarray:
    return np.linspace(0, num_cases - 1, min(num_samples, num_cases), dtype=int)


def visualize_split_comparison(
    split_name: str,
    case_names: List[str],
    gt_fields: np.ndarray,
    pod_fields: np.ndarray,
    cvae_fields: Optional[np.ndarray],
    output_dir: str,
    n_components: int,
    num_samples: int = 4,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    indices = visual_indices(len(case_names), num_samples)
    model_cols = 5 if cvae_fields is not None else 4
    fig, axes = plt.subplots(len(indices) * len(CHANNELS), model_cols, figsize=(4 * model_cols, 3.2 * len(indices) * len(CHANNELS)))
    if axes.ndim == 1:
        axes = axes[np.newaxis, :]

    row = 0
    for visual_pos, idx in enumerate(indices):
        gt = gt_fields[idx]
        pod = pod_fields[idx]
        cvae = None
        if cvae_fields is not None:
            cvae = cvae_fields[visual_pos] if len(cvae_fields) == len(indices) else cvae_fields[idx]
        z_slice = gt.shape[-1] // 2
        t, a = parse_case_name(case_names[idx])

        for ch, ch_name in enumerate(CHANNELS):
            gt_slice = gt[ch, :, :, z_slice]
            pod_slice = pod[ch, :, :, z_slice]
            cvae_slice = cvae[ch, :, :, z_slice] if cvae is not None else None
            vmax = max(float(gt_slice.max()), float(pod_slice.max()), 1e-6)
            if cvae_slice is not None:
                vmax = max(vmax, float(cvae_slice.max()))

            pod_err = np.abs(gt_slice - pod_slice)
            err_vmax = max(float(pod_err.max()), 1e-6)
            if cvae_slice is not None:
                err_vmax = max(err_vmax, float(np.abs(gt_slice - cvae_slice).max()))

            col = 0
            axes[row, col].imshow(gt_slice, cmap="hot", vmin=0, vmax=vmax)
            axes[row, col].set_title(f"GT {ch_name}\nt={t}, a={a}")
            axes[row, col].axis("off")
            col += 1

            if cvae_slice is not None:
                axes[row, col].imshow(cvae_slice, cmap="hot", vmin=0, vmax=vmax)
                axes[row, col].set_title("CVAE")
                axes[row, col].axis("off")
                col += 1

            axes[row, col].imshow(pod_slice, cmap="hot", vmin=0, vmax=vmax)
            axes[row, col].set_title("POD+FFX")
            axes[row, col].axis("off")
            col += 1

            if cvae_slice is not None:
                axes[row, col].imshow(np.abs(gt_slice - cvae_slice), cmap="viridis", vmin=0, vmax=err_vmax)
                axes[row, col].set_title("|GT-CVAE|")
                axes[row, col].axis("off")
                col += 1

            axes[row, col].imshow(pod_err, cmap="viridis", vmin=0, vmax=err_vmax)
            axes[row, col].set_title("|GT-POD+FFX|")
            axes[row, col].axis("off")
            row += 1

    plt.suptitle(f"{split_name} comparison (POD components={n_components})", fontsize=14, y=1.0)
    plt.tight_layout()
    path = os.path.join(output_dir, f"comparison_{split_name}_n{n_components}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def write_component_report(path: str, component_rows: List[Dict[str, object]]) -> None:
    write_csv(path, component_rows)
    for row in component_rows:
        print(
            f"  n={row['n_components']:>2} {row['channel']:7s}: "
            f"cumulative explained variance={row['cumulative_explained_variance']:.6f}"
        )


def build_model_comparison(
    pod_rows: List[Dict[str, object]],
    cvae_csv_path: str,
    output_path: str,
) -> None:
    pod_summary = aggregate_rows(pod_rows)
    if not os.path.exists(cvae_csv_path):
        print(f"CVAE CSV not found, wrote POD-only summary: {cvae_csv_path}")
        write_csv(output_path, pod_summary)
        return

    cvae_rows_raw = read_csv(cvae_csv_path)
    cvae_rows = []
    for row in cvae_rows_raw:
        out = {"model": "CVAE", "n_components": "", **row}
        for key in [
            "mse", "rel_l2", "effstr_mse", "effstr_rel_l2",
            "density_mse", "density_rel_l2", "mse_material", "rel_l2_material",
        ]:
            out[key] = float(out[key])
        cvae_rows.append(out)

    combined = aggregate_rows(cvae_rows) + pod_summary
    write_csv(output_path, combined)

    pod_keys = {(r["split"], r["case"]) for r in pod_rows}
    cvae_keys = {(r["split"], r["case"]) for r in cvae_rows}
    missing_in_cvae = sorted(pod_keys - cvae_keys)
    missing_in_pod = sorted(cvae_keys - pod_keys)
    if missing_in_cvae or missing_in_pod:
        print("WARNING: CVAE/POD rows are not perfectly aligned.")
        print(f"  Missing in CVAE: {len(missing_in_cvae)}")
        print(f"  Missing in POD+FFX: {len(missing_in_pod)}")
    else:
        print("CVAE and POD+FFX rows align exactly by split + case.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate POD/PCA + FFX baseline fairly against CVAE outputs.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--n_components", type=int, nargs="+", default=[10])
    parser.add_argument("--l1_ratio", type=float, default=0.2)
    parser.add_argument("--output_dir", type=str, default="outputs/pod_ffx")
    parser.add_argument("--comparison_dir", type=str, default="outputs/comparison")
    parser.add_argument("--cvae_csv", type=str, default="outputs/figures/evaluation_details.csv")
    parser.add_argument("--cvae_checkpoint", type=str, default="outputs/checkpoints/best_model.pth")
    parser.add_argument("--smoke", action="store_true", help="Use only two train cases and two cases per eval split.")
    parser.add_argument("--max_train_cases", type=int, default=None)
    parser.add_argument("--max_eval_cases", type=int, default=None)
    parser.add_argument("--skip_figures", action="store_true")
    parser.add_argument("--quiet_ffx", action="store_true", default=True)
    parser.add_argument("--show_warnings", action="store_true")
    args = parser.parse_args()

    if not args.show_warnings:
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        warnings.filterwarnings("ignore", category=UserWarning)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    h5_path = cfg["data"]["h5_path"]
    resolution = int(cfg["data"]["resolution"])
    norm_stats = NormStats.load(os.path.join(cfg["output"]["dir"], "norm_stats.npz"))
    splits = split_cases()

    if args.smoke:
        train_cases = select_cases(splits["train"], 8)
        eval_max = 2
        n_components_values = [min(n, 2) for n in args.n_components]
        print("Smoke mode: using 8 train cases, 2 eval cases per split, and max 2 components.")
    else:
        train_cases = select_cases(splits["train"], args.max_train_cases)
        eval_max = args.max_eval_cases
        n_components_values = args.n_components

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.comparison_dir, exist_ok=True)

    print("Loading training data...")
    train_dataset = HVIGridDataset(
        h5_path=h5_path,
        case_names=train_cases,
        norm_stats=norm_stats,
        resolution=resolution,
    )
    train_fields = train_dataset.fields
    train_conditions = train_dataset.conditions

    cvae_model = None
    if not args.skip_figures:
        cvae_model, _ = load_cvae_model(args.cvae_checkpoint)

    all_detail_rows: List[Dict[str, object]] = []
    all_component_rows: List[Dict[str, object]] = []

    for n_components in n_components_values:
        if n_components > len(train_cases):
            raise ValueError(f"n_components={n_components} exceeds train case count={len(train_cases)}")

        print(f"\n=== Training POD+FFX baseline with n_components={n_components} ===")
        fit_start = time.time()
        channel_models = []
        for ch in range(len(CHANNELS)):
            bundle = fit_channel_pod_ffx(
                train_fields=train_fields,
                train_conditions=train_conditions,
                n_components=n_components,
                channel_idx=ch,
                l1_ratio=args.l1_ratio,
                quiet=args.quiet_ffx,
            )
            channel_models.append(bundle)
            all_component_rows.append({
                "n_components": n_components,
                "channel": bundle["channel"],
                "cumulative_explained_variance": bundle["cumulative_explained_variance"],
                "pca_fit_time_sec": bundle["pca_fit_time_sec"],
                "ffx_fit_time_sec": bundle["ffx_fit_time_sec"],
            })
        fit_time_sec = time.time() - fit_start

        for split_name in TEST_SPLITS:
            case_names = select_cases(splits[split_name], eval_max)
            if not case_names:
                continue

            print(f"\nEvaluating {split_name} ({len(case_names)} cases)...")
            dataset = HVIGridDataset(
                h5_path=h5_path,
                case_names=case_names,
                norm_stats=norm_stats,
                resolution=resolution,
            )
            pod_pred, predict_time_sec = predict_pod_ffx(channel_models, dataset.conditions, resolution)
            rows = evaluate_predictions(
                split_name=split_name,
                case_names=case_names,
                gt_fields=dataset.fields,
                pred_fields=pod_pred,
                n_components=n_components,
                fit_time_sec=fit_time_sec,
                predict_time_sec=predict_time_sec,
            )
            all_detail_rows.extend(rows)

            rel_l2 = np.mean([row["rel_l2"] for row in rows])
            eff_rel = np.mean([row["effstr_rel_l2"] for row in rows])
            den_rel = np.mean([row["density_rel_l2"] for row in rows])
            print(f"  POD+FFX Rel L2: all={rel_l2*100:.2f}% Effstr={eff_rel*100:.2f}% density={den_rel*100:.2f}%")

            if not args.skip_figures:
                cvae_pred = None
                if cvae_model is not None:
                    fig_indices = visual_indices(len(case_names))
                    cvae_pred = cvae_reconstruct(cvae_model, dataset.fields[fig_indices], dataset.conditions[fig_indices])
                fig_path = visualize_split_comparison(
                    split_name=split_name,
                    case_names=case_names,
                    gt_fields=dataset.fields,
                    pod_fields=pod_pred,
                    cvae_fields=cvae_pred,
                    output_dir=args.comparison_dir,
                    n_components=n_components,
                )
                print(f"  Figure: {fig_path}")

    detail_path = os.path.join(args.output_dir, "evaluation_details.csv")
    component_path = os.path.join(args.output_dir, "component_energy.csv")
    summary_path = os.path.join(args.output_dir, "evaluation_summary.csv")
    comparison_path = os.path.join(args.comparison_dir, "model_comparison_summary.csv")

    write_csv(detail_path, all_detail_rows)
    write_component_report(component_path, all_component_rows)
    write_csv(summary_path, aggregate_rows(all_detail_rows))
    build_model_comparison(all_detail_rows, args.cvae_csv, comparison_path)

    print("\nDone.")
    print(f"  POD+FFX details: {detail_path}")
    print(f"  POD+FFX summary: {summary_path}")
    print(f"  Component energy: {component_path}")
    print(f"  Model comparison summary: {comparison_path}")


if __name__ == "__main__":
    main()
