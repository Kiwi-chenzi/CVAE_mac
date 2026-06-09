"""
HVI 网格数据加载与预处理

从 grid_data.h5 读取 3D 物理场数据，降采样到目标分辨率，
执行归一化，构建 PyTorch Dataset。
"""

import os
import numpy as np
import h5py
import torch
from torch.utils.data import Dataset
from scipy.ndimage import zoom
from typing import List, Dict, Optional, Tuple
from tqdm import tqdm

from data.split import parse_case_name


class NormStats:
    """归一化统计量，用于训练时归一化和推理时反归一化"""

    def __init__(self, effstr_log_max: float = 1.0, density_max: float = 1.0):
        self.effstr_log_max = effstr_log_max
        self.density_max = density_max

    def normalize_effstr(self, x: np.ndarray) -> np.ndarray:
        """Effstr: log10(x+1) / max"""
        return np.log10(x + 1.0) / self.effstr_log_max

    def normalize_density(self, x: np.ndarray) -> np.ndarray:
        """density: x / max"""
        return x / self.density_max

    def denormalize_effstr(self, x: np.ndarray) -> np.ndarray:
        """反归一化 Effstr"""
        return 10.0 ** (x * self.effstr_log_max) - 1.0

    def denormalize_density(self, x: np.ndarray) -> np.ndarray:
        """反归一化 density"""
        return x * self.density_max

    def save(self, path: str):
        np.savez(path, effstr_log_max=self.effstr_log_max, density_max=self.density_max)

    @classmethod
    def load(cls, path: str) -> "NormStats":
        data = np.load(path)
        return cls(
            effstr_log_max=float(data["effstr_log_max"]),
            density_max=float(data["density_max"]),
        )


def normalize_condition(thickness: float, angle: float) -> np.ndarray:
    """条件参数归一化到 [0, 1]"""
    t_norm = (thickness - 1.0) / 2.0  # [1.0, 3.0] -> [0, 1]
    a_norm = angle / 30.0              # [0, 30] -> [0, 1]
    return np.array([t_norm, a_norm], dtype=np.float32)


def compute_norm_stats(
    h5_path: str,
    case_names: List[str],
    num_samples: int = 50,
    seed: int = 42,
) -> NormStats:
    """
    从训练集样本中计算归一化统计量

    只采样部分 case 来估计全局 max，避免全部读取太慢
    """
    rng = np.random.RandomState(seed)
    sample_names = rng.choice(case_names, size=min(num_samples, len(case_names)), replace=False)

    effstr_log_max = 0.0
    density_max = 0.0

    with h5py.File(h5_path, "r") as f:
        for name in tqdm(sample_names, desc="计算归一化统计"):
            effstr = f[name]["Effstr"][:]
            density = f[name]["density"][:]

            effstr_log = np.log10(effstr + 1.0)
            effstr_log_max = max(effstr_log_max, effstr_log.max())
            density_max = max(density_max, density.max())

    print(f"归一化统计: Effstr log10 max = {effstr_log_max:.4f}, density max = {density_max:.4f}")
    return NormStats(effstr_log_max=effstr_log_max, density_max=density_max)


def downsample_3d(volume: np.ndarray, target_size: int) -> np.ndarray:
    """将 3D 体数据降采样到目标分辨率"""
    original_size = volume.shape[0]
    if original_size == target_size:
        return volume
    factor = target_size / original_size
    return zoom(volume, factor, order=1)  # 双线性插值


class HVIGridDataset(Dataset):
    """
    HVI 网格数据 Dataset

    首次加载时从 HDF5 读取、降采样、归一化，并缓存为 .npy 文件。
    后续加载直接从缓存读取。
    """

    def __init__(
        self,
        h5_path: str,
        case_names: List[str],
        norm_stats: NormStats,
        resolution: int = 64,
        cache_dir: Optional[str] = None,
    ):
        self.h5_path = h5_path
        self.case_names = case_names
        self.norm_stats = norm_stats
        self.resolution = resolution

        # 缓存目录
        if cache_dir is None:
            cache_dir = os.path.join(os.path.dirname(h5_path), "cache", f"res{resolution}")
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

        # 解析条件参数
        self.conditions = []
        for name in case_names:
            t, a = parse_case_name(name)
            self.conditions.append(normalize_condition(t, float(a)))
        self.conditions = np.stack(self.conditions)  # (N, 2)

        # 预加载所有数据到内存
        self.fields = self._load_all()

    def _load_all(self) -> np.ndarray:
        """加载所有数据，优先从缓存读取"""
        n = len(self.case_names)
        r = self.resolution
        fields = np.zeros((n, 2, r, r, r), dtype=np.float32)

        # 检查哪些需要从 HDF5 读取
        to_load = []
        for i, name in enumerate(self.case_names):
            cache_file = os.path.join(self.cache_dir, f"{name}.npy")
            if os.path.exists(cache_file):
                fields[i] = np.load(cache_file)
            else:
                to_load.append((i, name))

        # 从 HDF5 读取未缓存的
        if to_load:
            print(f"从 HDF5 读取 {len(to_load)} 个工况 (已缓存 {n - len(to_load)} 个)...")
            with h5py.File(self.h5_path, "r") as f:
                for i, name in tqdm(to_load, desc="加载数据"):
                    effstr = f[name]["Effstr"][:]
                    density = f[name]["density"][:]

                    # 降采样
                    effstr = downsample_3d(effstr, r)
                    density = downsample_3d(density, r)

                    # 归一化
                    effstr = self.norm_stats.normalize_effstr(effstr)
                    density = self.norm_stats.normalize_density(density)

                    fields[i, 0] = effstr
                    fields[i, 1] = density

                    # 缓存
                    cache_file = os.path.join(self.cache_dir, f"{name}.npy")
                    np.save(cache_file, fields[i])

        print(f"数据加载完成: {n} 个工况, shape = {fields.shape}, 内存占用 ≈ {fields.nbytes / 1e9:.2f} GB")
        return fields

    def __len__(self) -> int:
        return len(self.case_names)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        field = torch.from_numpy(self.fields[idx])        # (2, R, R, R)
        condition = torch.from_numpy(self.conditions[idx]) # (2,)
        return field, condition


def create_dataloaders(
    h5_path: str,
    splits: Dict[str, List[str]],
    norm_stats: NormStats,
    resolution: int = 64,
    batch_size: int = 4,
    num_workers: int = 0,
    cache_dir: Optional[str] = None,
) -> Dict[str, torch.utils.data.DataLoader]:
    """创建所有数据集的 DataLoader"""

    dataloaders = {}

    for split_name, case_names in splits.items():
        if not case_names:
            continue

        dataset = HVIGridDataset(
            h5_path=h5_path,
            case_names=case_names,
            norm_stats=norm_stats,
            resolution=resolution,
            cache_dir=cache_dir,
        )

        shuffle = (split_name == "train")

        dataloaders[split_name] = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(split_name == "train"),
        )

    return dataloaders


if __name__ == "__main__":
    """测试数据加载管线"""
    from data.split import split_cases, print_split_summary

    H5_PATH = "grid_data.h5"

    # 1. 划分数据集
    splits = split_cases()
    print_split_summary(splits)

    # 2. 计算归一化统计量（仅用训练集）
    norm_stats = compute_norm_stats(H5_PATH, splits["train"])
    norm_stats.save("outputs/norm_stats.npz")

    # 3. 加载一个小 batch 验证
    print("\n加载训练集前 5 个样本进行验证...")
    test_dataset = HVIGridDataset(
        h5_path=H5_PATH,
        case_names=splits["train"][:5],
        norm_stats=norm_stats,
        resolution=64,
    )

    field, condition = test_dataset[0]
    print(f"Field shape: {field.shape}")        # (2, 64, 64, 64)
    print(f"Condition shape: {condition.shape}") # (2,)
    print(f"Effstr range: [{field[0].min():.4f}, {field[0].max():.4f}]")
    print(f"Density range: [{field[1].min():.4f}, {field[1].max():.4f}]")
    print(f"Condition: {condition}")
