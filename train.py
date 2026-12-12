"""模仿学习训练主脚本。

功能：
- 接收 --data_dir 与 --out_dir，解耦代码仓库与 Google Drive 数据盘
- 支持 --resume 从 out_dir/last.pt 断点续训
- 每个 epoch 实时写入结构化 metrics.json、保存 last.pt / best.pt
- 训练结束后自动加载 best.pt 导出并验证 model.onnx (opset 12)
"""

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import yaml

from dataset import build_dataloaders
from export_onnx import export_and_verify
from model import LidarNavNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_weighted_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    criterion: nn.Module,
) -> torch.Tensor:
    per_elem = criterion(pred, target)  # (B, 3)
    return (per_elem * weights).mean()


def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    weights: torch.Tensor,
    criterion: nn.Module,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    abs_err_sum = torch.zeros(3, dtype=torch.float64)
    sq_err_sum = 0.0

    with torch.no_grad():
        for scan, goal, cmd in loader:
            scan = scan.to(device)
            goal = goal.to(device)
            cmd = cmd.to(device)

            pred = model(scan, goal)
            loss = compute_weighted_loss(pred, cmd, weights, criterion)

            bs = cmd.size(0)
            total_loss += float(loss.item()) * bs
            total_samples += bs

            diff = (pred - cmd).detach().cpu()
            abs_err_sum += diff.abs().sum(dim=0).double()
            sq_err_sum += float((diff ** 2).sum().item())

    mae = (abs_err_sum / max(1, total_samples)).tolist()
    rmse = float(np.sqrt(sq_err_sum / max(1, total_samples * 3)))
    return {
        "val_loss": total_loss / max(1, total_samples),
        "mae_vx": mae[0],
        "mae_vy": mae[1],
        "mae_wz": mae[2],
        "rmse": rmse,
    }


def save_metrics(out_dir: Path, payload: Dict) -> None:
    metrics_path = out_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Lidar-nav-train 模仿学习训练脚本")
    parser.add_argument("--data_dir", type=Path, required=True, help="数据集目录路径")
    parser.add_argument("--out_dir", type=Path, required=True, help="实验输出目录路径")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "configs" / "default.yaml",
        help="YAML 配置文件路径",
    )
    parser.add_argument("--epochs", type=int, default=None, help="覆盖配置中的训练轮数")
    parser.add_argument("--resume", action="store_true", help="若 out_dir/last.pt 存在则断点续训")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.epochs is not None:
        cfg["train"]["epochs"] = int(args.epochs)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    set_seed(int(cfg["train"]["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] 使用设备: {device}")

    train_loader, val_loader, data_stats = build_dataloaders(args.data_dir, cfg)
    print(f"[Data] 样本统计: {data_stats}")

    num_beams = int(cfg["sensor"]["num_beams"])
    model_cfg = cfg["model"]
    model = LidarNavNet(
        num_beams=num_beams,
        lidar_channels=model_cfg["lidar_channels"],
        lidar_feat_dim=model_cfg["lidar_feat_dim"],
        goal_feat_dim=model_cfg["goal_feat_dim"],
        hidden_dim=model_cfg["hidden_dim"],
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] LidarNavNet 参数量: {total_params:,}")

    epochs = int(cfg["train"]["epochs"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.SmoothL1Loss(reduction="none")
    loss_weights = torch.tensor(cfg["cmd"]["loss_weights"], dtype=torch.float32, device=device).view(1, 3)

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    history: List[Dict] = []

    last_ckpt_path = args.out_dir / "last.pt"
    best_ckpt_path = args.out_dir / "best.pt"
    metrics_path = args.out_dir / "metrics.json"

    if args.resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        best_epoch = int(ckpt.get("best_epoch", 0))
        if metrics_path.exists():
            with metrics_path.open("r", encoding="utf-8") as f:
                history = json.load(f).get("history", [])
        print(f"[Resume] 从 epoch {start_epoch} 恢复训练 (best_val_loss={best_val_loss:.6f})")

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        model.train()
        train_loss_sum = 0.0
        train_samples = 0

        for scan, goal, cmd in train_loader:
            scan = scan.to(device)
            goal = goal.to(device)
            cmd = cmd.to(device)

            optimizer.zero_grad(set_to_none=True)
            pred = model(scan, goal)
            loss = compute_weighted_loss(pred, cmd, loss_weights, criterion)
            loss.backward()
            optimizer.step()

            bs = cmd.size(0)
            train_loss_sum += float(loss.item()) * bs
            train_samples += bs

        scheduler.step()
        train_loss = train_loss_sum / max(1, train_samples)
        val_metrics = evaluate(model, val_loader, device, loss_weights, criterion)
        lr_now = float(optimizer.param_groups[0]["lr"])

        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_loss": best_val_loss,
                    "best_epoch": best_epoch,
                    "config": cfg,
                },
                best_ckpt_path,
            )

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch,
                "config": cfg,
            },
            last_ckpt_path,
        )

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_metrics["val_loss"], 6),
            "mae_vx": round(val_metrics["mae_vx"], 5),
            "mae_vy": round(val_metrics["mae_vy"], 5),
            "mae_wz": round(val_metrics["mae_wz"], 5),
            "rmse": round(val_metrics["rmse"], 5),
            "lr": round(lr_now, 7),
            "elapsed_s": round(time.time() - t0, 2),
        }
        history.append(record)

        save_metrics(
            args.out_dir,
            {
                "data_stats": data_stats,
                "num_params": total_params,
                "best_epoch": best_epoch,
                "best_val_loss": round(best_val_loss, 6),
                "history": history,
            },
        )
        print(
            f"Epoch {epoch:03d}/{epochs:03d} | "
            f"train={record['train_loss']:.5f} val={record['val_loss']:.5f} | "
            f"MAE(vx,vy,wz)=({record['mae_vx']:.3f},{record['mae_vy']:.3f},{record['mae_wz']:.3f})"
        )

    # 加载最佳权重并导出 ONNX
    if best_ckpt_path.exists():
        best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])

    onnx_report = export_and_verify(model, num_beams, args.out_dir / "model.onnx", opset_version=12)
    print(
        f"[ONNX] 导出成功: {onnx_report['onnx_path']} | "
        f"max_abs_diff={onnx_report['max_abs_diff']:.3e} | ops={onnx_report['op_types']}"
    )

    save_metrics(
        args.out_dir,
        {
            "data_stats": data_stats,
            "num_params": total_params,
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 6),
            "onnx_export": onnx_report,
            "history": history,
        },
    )


if __name__ == "__main__":
    main()
