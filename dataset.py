"""数据集加载与统一预处理模块。

支持的数据组织方式（传入 --data_dir）：
1. 目录内包含配对的 scans.npy, goals.npy, cmds.npy
2. 目录内包含一个或多个 .npz 文件（每个包含 scans, goals, cmds 键）
3. 目录内包含 .csv 文件（列：scan_0..scan_{L-1}, goal_0, goal_1, vx, vy, wz）
"""

import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def _load_csv_file(csv_path: Path, num_beams: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows: List[List[float]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        # 若首行可转为 float，则说明无表头
        if header is not None:
            try:
                rows.append([float(x) for x in header])
            except ValueError:
                pass
        for row in reader:
            if row:
                rows.append([float(x) for x in row])

    arr = np.asarray(rows, dtype=np.float32)
    expected_cols = num_beams + 2 + 3
    if arr.ndim != 2 or arr.shape[1] != expected_cols:
        raise ValueError(
            f"{csv_path} 列数不匹配：期望 {expected_cols} 列 (scan[{num_beams}] + goal[2] + cmd[3])，实际 {arr.shape}"
        )
    scans = arr[:, :num_beams]
    goals = arr[:, num_beams : num_beams + 2]
    cmds = arr[:, num_beams + 2 :]
    return scans, goals, cmds


def load_raw_arrays(data_dir: Path, num_beams: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not data_dir.exists():
        raise FileNotFoundError(f"数据目录不存在: {data_dir}")

    # 方式 1：目录下直接存在 scans.npy / goals.npy / cmds.npy
    scans_p, goals_p, cmds_p = data_dir / "scans.npy", data_dir / "goals.npy", data_dir / "cmds.npy"
    if scans_p.exists() and goals_p.exists() and cmds_p.exists():
        return (
            np.load(scans_p).astype(np.float32),
            np.load(goals_p).astype(np.float32),
            np.load(cmds_p).astype(np.float32),
        )

    all_scans, all_goals, all_cmds = [], [], []

    # 方式 2：递归查找 .npz 文件
    for npz_path in sorted(data_dir.rglob("*.npz")):
        with np.load(npz_path) as data:
            all_scans.append(data["scans"].astype(np.float32))
            all_goals.append(data["goals"].astype(np.float32))
            all_cmds.append(data["cmds"].astype(np.float32))

    # 方式 3：递归查找 .csv 文件
    if not all_scans:
        for csv_path in sorted(data_dir.rglob("*.csv")):
            s, g, c = _load_csv_file(csv_path, num_beams)
            all_scans.append(s)
            all_goals.append(g)
            all_cmds.append(c)

    if not all_scans:
        raise FileNotFoundError(
            f"在 {data_dir} 中未找到 scans.npy/goals.npy/cmds.npy、.npz 或 .csv 数据文件"
        )

    return (
        np.concatenate(all_scans, axis=0),
        np.concatenate(all_goals, axis=0),
        np.concatenate(all_cmds, axis=0),
    )


def preprocess_arrays(
    scans: np.ndarray,
    goals: np.ndarray,
    cmds: np.ndarray,
    cfg: Dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    sensor_cfg = cfg["sensor"]
    goal_cfg = cfg["goal"]
    num_beams = int(sensor_cfg["num_beams"])
    min_range = float(sensor_cfg["min_range"])
    max_range = float(sensor_cfg["max_range"])
    max_goal_dist = float(goal_cfg["max_dist"])
    goal_format = str(goal_cfg.get("format", "dx_dy"))

    if scans.ndim != 2 or scans.shape[1] != num_beams:
        raise ValueError(f"scans 形状应为 (N, {num_beams})，实际为 {scans.shape}")
    if goals.ndim != 2 or goals.shape[1] != 2:
        raise ValueError(f"goals 形状应为 (N, 2)，实际为 {goals.shape}")
    if cmds.ndim != 2 or cmds.shape[1] != 3:
        raise ValueError(f"cmds 形状应为 (N, 3)，实际为 {cmds.shape}")

    # 1. 清洗并归一化激光雷达距离：NaN/Inf/<=0 视为无回波 (max_range)
    clean_scans = scans.copy()
    invalid_mask = (~np.isfinite(clean_scans)) | (clean_scans <= 0.0)
    clean_scans[invalid_mask] = max_range
    clean_scans = np.clip(clean_scans, min_range, max_range) / max_range

    # 2. 统一子目标点格式为 (dx, dy) 并按 max_dist 归一化
    clean_goals = goals.copy()
    if goal_format == "dist_yaw":
        dist = clean_goals[:, 0]
        yaw = clean_goals[:, 1]
        clean_goals = np.stack([dist * np.cos(yaw), dist * np.sin(yaw)], axis=1)
    elif goal_format != "dx_dy":
        raise ValueError(f"不支持的 goal.format: {goal_format}")

    clean_goals = np.clip(clean_goals / max_goal_dist, -1.5, 1.5)

    # 3. 速度标签裁剪到物理限幅内（可选保护）
    limits = np.asarray(cfg["cmd"]["limits"], dtype=np.float32)
    clean_cmds = np.clip(cmds, -limits, limits).astype(np.float32)

    return clean_scans.astype(np.float32), clean_goals.astype(np.float32), clean_cmds


class LidarNavDataset(Dataset):
    def __init__(self, scans: np.ndarray, goals: np.ndarray, cmds: np.ndarray) -> None:
        self.scans = torch.from_numpy(scans).unsqueeze(1)  # (N, 1, L)
        self.goals = torch.from_numpy(goals)               # (N, 2)
        self.cmds = torch.from_numpy(cmds)                 # (N, 3)

    def __len__(self) -> int:
        return len(self.cmds)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.scans[idx], self.goals[idx], self.cmds[idx]


def build_dataloaders(data_dir: Path, cfg: Dict) -> Tuple[DataLoader, DataLoader, Dict[str, int]]:
    num_beams = int(cfg["sensor"]["num_beams"])
    raw_scans, raw_goals, raw_cmds = load_raw_arrays(data_dir, num_beams)
    scans, goals, cmds = preprocess_arrays(raw_scans, raw_goals, raw_cmds, cfg)

    n_total = len(cmds)
    rng = np.random.default_rng(int(cfg["train"]["seed"]))
    indices = rng.permutation(n_total)

    val_size = max(1, int(n_total * float(cfg["train"]["val_ratio"])))
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]

    train_ds = LidarNavDataset(scans[train_idx], goals[train_idx], cmds[train_idx])
    val_ds = LidarNavDataset(scans[val_idx], goals[val_idx], cmds[val_idx])

    batch_size = int(cfg["train"]["batch_size"])
    num_workers = int(cfg["train"].get("num_workers", 0))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    stats = {"total": n_total, "train": len(train_ds), "val": len(val_ds)}
    return train_loader, val_loader, stats
