"""
结构化训练/测试集划分

将 651 个 HVI 工况按 thickness 和 angle 进行结构化 hold-out 划分，
测试模型在未见参数组合上的插值能力。
"""

import numpy as np
from typing import Dict, List, Tuple


# 参数范围
THICKNESS_VALUES = [round(1.0 + i * 0.1, 1) for i in range(21)]  # 1.0 ~ 3.0
ANGLE_VALUES = list(range(0, 31))  # 0 ~ 30

# Hold-out 参数值（选在中间，测试插值能力）
HOLDOUT_THICKNESS = {1.5, 2.0, 2.5}
HOLDOUT_ANGLE = {8, 15, 22}


def parse_case_name(case_name: str) -> Tuple[float, int]:
    """从 case name 解析 thickness 和 angle

    例: 'HVIthickness1.0degree00' -> (1.0, 0)
    """
    # 提取 thickness
    t_start = case_name.index("thickness") + len("thickness")
    t_end = case_name.index("degree")
    thickness = float(case_name[t_start:t_end])

    # 提取 angle
    angle = int(case_name[t_end + len("degree"):])

    return thickness, angle


def generate_all_case_names() -> List[str]:
    """生成所有 651 个 case name"""
    cases = []
    for t in THICKNESS_VALUES:
        for a in ANGLE_VALUES:
            case_name = f"HVIthickness{t}degree{a:02d}"
            cases.append(case_name)
    return cases


def split_cases(
    case_names: List[str] = None,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """
    结构化划分数据集

    Returns:
        Dict with keys: 'train', 'val', 'test_thickness', 'test_angle', 'test_both'
    """
    if case_names is None:
        case_names = generate_all_case_names()

    rng = np.random.RandomState(seed)

    test_thickness = []  # thickness in holdout, angle NOT in holdout
    test_angle = []      # angle in holdout, thickness NOT in holdout
    test_both = []       # both in holdout (最难)
    train_pool = []      # 其余

    for name in case_names:
        t, a = parse_case_name(name)
        t_held = t in HOLDOUT_THICKNESS
        a_held = a in HOLDOUT_ANGLE

        if t_held and a_held:
            test_both.append(name)
        elif t_held:
            test_thickness.append(name)
        elif a_held:
            test_angle.append(name)
        else:
            train_pool.append(name)

    # 从 train_pool 中抽取验证集
    rng.shuffle(train_pool)
    n_val = max(1, int(len(train_pool) * val_ratio))
    val = train_pool[:n_val]
    train = train_pool[n_val:]

    splits = {
        "train": sorted(train),
        "val": sorted(val),
        "test_thickness": sorted(test_thickness),
        "test_angle": sorted(test_angle),
        "test_both": sorted(test_both),
    }

    return splits


def print_split_summary(splits: Dict[str, List[str]]) -> None:
    """打印划分统计"""
    print("=" * 60)
    print("数据集划分统计")
    print("=" * 60)
    total = sum(len(v) for v in splits.values())

    for name, cases in splits.items():
        print(f"  {name:20s}: {len(cases):4d} 工况 ({len(cases)/total*100:.1f}%)")

        if cases:
            thicknesses = set()
            angles = set()
            for c in cases:
                t, a = parse_case_name(c)
                thicknesses.add(t)
                angles.add(a)
            print(f"    thickness 覆盖: {sorted(thicknesses)[:5]}{'...' if len(thicknesses)>5 else ''} ({len(thicknesses)} 个)")
            print(f"    angle 覆盖:     {sorted(angles)[:5]}{'...' if len(angles)>5 else ''} ({len(angles)} 个)")

    print(f"\n  总计: {total} 工况")
    print("=" * 60)


if __name__ == "__main__":
    splits = split_cases()
    print_split_summary(splits)
