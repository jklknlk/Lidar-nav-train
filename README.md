# Lidar-nav-train

四足机器人混合导航框架中的**轻量级端到端近距离避障模块**（第一阶段：模仿学习 + RK3588 NPU 部署导出）。

## 目录结构

- `configs/default.yaml`：统一传感器契约（`num_beams=180`、`fov_deg=360`、`[min_range, max_range]`）、模型与训练超参数。
- `model.py`：RKNN 友好网络 `LidarNavNet`（使用 `Conv2d` 替代 `Conv1d`、固定 `AvgPool2d`、`ReLU`、`Linear`、`Concat`）。
- `dataset.py`：支持 `.npy`（`scans.npy` / `goals.npy` / `cmds.npy`）、`.npz` 与 `.csv`，统一清洗 `NaN/Inf/<=0` 并归一化。
- `train.py`：支持 `--data_dir` / `--out_dir` / `--resume`，实时输出 `metrics.json`、`last.pt`、`best.pt` 与 `model.onnx`。
- `export_onnx.py`：导出静态输入 **ONNX opset 12** 并使用 `onnxruntime` 验证数值误差。
- `generate_dummy_data.py`：生成模拟平地避障数据集，用于本地/云端闭环联调。
- `colab_runner.ipynb`：Colab 无状态 GPU 训练启动脚本。

## 快速本地闭环验证

```bash
pip install -r requirements.txt
python generate_dummy_data.py --out_dir datasets/dummy --num_samples 2000
python train.py --data_dir datasets/dummy --out_dir runs/exp_dummy --epochs 5
```

训练完成后，`runs/exp_dummy/` 下会生成 `config.yaml`、`metrics.json`、`last.pt`、`best.pt` 与 `model.onnx`。