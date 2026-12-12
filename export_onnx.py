"""ONNX (opset 12) 导出与 PyTorch / ONNXRuntime 数值一致性校验脚本。"""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch

from model import LidarNavNet


def export_and_verify(
    model: LidarNavNet,
    num_beams: int,
    out_onnx_path: Path,
    opset_version: int = 12,
    atol: float = 1e-4,
) -> Dict:
    model_cpu = model.to("cpu").eval()
    out_onnx_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_scan = torch.rand(1, 1, num_beams, dtype=torch.float32)
    dummy_goal = torch.rand(1, 2, dtype=torch.float32)

    with torch.no_grad():
        torch_out = model_cpu(dummy_scan, dummy_goal).numpy()

    import inspect

    export_kwargs = {
        "export_params": True,
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": ["scan", "goal"],
        "output_names": ["cmd_vel"],
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(
        model_cpu,
        (dummy_scan, dummy_goal),
        str(out_onnx_path),
        **export_kwargs,
    )

    onnx_model = onnx.load(str(out_onnx_path))
    onnx.checker.check_model(onnx_model)
    op_types: List[str] = sorted({node.op_type for node in onnx_model.graph.node})

    sess = ort.InferenceSession(str(out_onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(
        ["cmd_vel"],
        {"scan": dummy_scan.numpy(), "goal": dummy_goal.numpy()},
    )[0]

    max_abs_diff = float(np.max(np.abs(torch_out - ort_out)))
    if max_abs_diff > atol:
        raise RuntimeError(
            f"ONNX 校验误差过大: max_abs_diff={max_abs_diff:.6e} > {atol:.6e}"
        )

    return {
        "onnx_path": str(out_onnx_path),
        "opset_version": opset_version,
        "max_abs_diff": max_abs_diff,
        "op_types": op_types,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="导出并验证 RKNN 友好 ONNX 模型")
    parser.add_argument("--ckpt", type=Path, required=True, help="PyTorch checkpoint 路径 (best.pt)")
    parser.add_argument("--out", type=Path, required=True, help="输出 ONNX 路径")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset 版本")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    num_beams = int(cfg["sensor"]["num_beams"])
    model_cfg = cfg["model"]

    model = LidarNavNet(
        num_beams=num_beams,
        lidar_channels=model_cfg["lidar_channels"],
        lidar_feat_dim=model_cfg["lidar_feat_dim"],
        goal_feat_dim=model_cfg["goal_feat_dim"],
        hidden_dim=model_cfg["hidden_dim"],
    )
    model.load_state_dict(ckpt["model_state_dict"])

    report = export_and_verify(model, num_beams, args.out, opset_version=args.opset)
    print(f"[ONNX] 导出并校验成功: {report['onnx_path']}")
    print(f"[ONNX] opset={report['opset_version']}, max_abs_diff={report['max_abs_diff']:.3e}")
    print(f"[ONNX] 算子列表: {report['op_types']}")


if __name__ == "__main__":
    main()
