"""RK3588 NPU (RKNN) 友好的轻量级端到端避障网络定义。

设计原则：
1. 使用 Conv2d(kernel=(1, k)) 替代 Conv1d，避免 RKNN 对部分 1D 算子的兼容性问题。
2. 仅使用基础算子：Conv、BatchNorm、ReLU、AvgPool2d（固定核）、Flatten、Concat、Linear。
3. 不使用 AdaptiveAvgPool、LayerNorm、Attention 或动态 Reshape。
"""

from typing import Sequence
import torch
import torch.nn as nn


class LidarNavNet(nn.Module):
    def __init__(
        self,
        num_beams: int = 180,
        lidar_channels: Sequence[int] = (16, 32, 64, 64),
        lidar_feat_dim: int = 64,
        goal_feat_dim: int = 32,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.num_beams = int(num_beams)

        layers = []
        in_ch = 1
        width = self.num_beams
        for i, out_ch in enumerate(lidar_channels):
            k = 5 if i == 0 else 3
            pad = k // 2
            layers.extend(
                [
                    nn.Conv2d(
                        in_ch,
                        out_ch,
                        kernel_size=(1, k),
                        stride=(1, 2),
                        padding=(0, pad),
                        bias=False,
                    ),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                ]
            )
            in_ch = out_ch
            width = (width + 2 * pad - k) // 2 + 1

        self.lidar_conv = nn.Sequential(*layers)
        # 使用固定 kernel 的 AvgPool2d 替代 AdaptiveAvgPool2d，保证 RKNN 静态图兼容
        self.lidar_pool = nn.AvgPool2d(kernel_size=(1, width), stride=(1, 1))
        self.lidar_fc = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(in_ch, lidar_feat_dim),
            nn.ReLU(inplace=True),
        )

        self.goal_fc = nn.Sequential(
            nn.Linear(2, goal_feat_dim),
            nn.ReLU(inplace=True),
        )

        self.head = nn.Sequential(
            nn.Linear(lidar_feat_dim + goal_feat_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, scan: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """
        Args:
            scan: (B, 1, num_beams) 归一化后的 2D 激光距离 [0, 1]
            goal: (B, 2) 归一化后的局部子目标点 (dx, dy)
        Returns:
            cmd_vel: (B, 3) 预测速度指令 (vx, vy, wz)
        """
        # (B, 1, L) -> (B, 1, 1, L) 以适配 Conv2d
        x = scan.unsqueeze(2)
        x = self.lidar_conv(x)
        x = self.lidar_pool(x)
        lidar_feat = self.lidar_fc(x)

        goal_feat = self.goal_fc(goal)
        fused = torch.cat([lidar_feat, goal_feat], dim=1)
        return self.head(fused)
