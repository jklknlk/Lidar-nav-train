"""生成符合项目数据规范的模拟数据，用于闭环测试训练与 ONNX 导出流程。

模拟逻辑：
- 在机器人局部坐标系下随机生成 1~4 个圆形障碍物和 1 个局部子目标点 (dx, dy)
- 计算标准 360° 180 线 LaserScan（带轻微噪声与偶发 inf）
- 使用简化的人工势场（目标吸引 + 障碍物排斥）生成合理的四足全向控制指令 (vx, vy, wz)
"""

import argparse
from pathlib import Path

import numpy as np


def generate_samples(
    num_samples: int = 2000,
    num_beams: int = 180,
    min_range: float = 0.1,
    max_range: float = 10.0,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    angles = np.linspace(-np.pi, np.pi, num_beams, endpoint=False, dtype=np.float32)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    scans = np.full((num_samples, num_beams), max_range, dtype=np.float32)
    goals = np.zeros((num_samples, 2), dtype=np.float32)
    cmds = np.zeros((num_samples, 3), dtype=np.float32)

    for i in range(num_samples):
        # 随机局部子目标点 (dx, dy)
        g_dist = rng.uniform(0.5, 4.0)
        g_yaw = rng.uniform(-np.pi * 0.75, np.pi * 0.75)
        gx, gy = g_dist * np.cos(g_yaw), g_dist * np.sin(g_yaw)
        goals[i] = [gx, gy]

        # 生成 1~4 个圆形障碍物 (ox, oy, r)
        ranges = np.full(num_beams, max_range, dtype=np.float32)
        n_obs = int(rng.integers(1, 5))
        rep_x, rep_y = 0.0, 0.0

        for _ in range(n_obs):
            od = rng.uniform(0.6, 5.0)
            oa = rng.uniform(-np.pi, np.pi)
            ox, oy = od * np.cos(oa), od * np.sin(oa)
            rad = rng.uniform(0.15, 0.45)

            # 光线与圆求交 (t^2 - 2*(ox*cos + oy*sin)*t + (ox^2 + oy^2 - rad^2) = 0)
            proj = ox * cos_a + oy * sin_a
            disc = proj ** 2 - (ox ** 2 + oy ** 2 - rad ** 2)
            hit = (disc >= 0.0) & (proj > 0.0)
            if np.any(hit):
                t = proj[hit] - np.sqrt(disc[hit])
                valid_hit = t > min_range
                hit_idx = np.where(hit)[0][valid_hit]
                ranges[hit_idx] = np.minimum(ranges[hit_idx], t[valid_hit])

            # 势场排斥力（近距离障碍物）
            clear_d = max(0.15, od - rad)
            if clear_d < 1.5:
                strength = (1.5 - clear_d) / clear_d
                rep_x -= strength * np.cos(oa) * 0.35
                rep_y -= strength * np.sin(oa) * 0.35

        # 添加测距噪声和偶发无回波 inf
        ranges += rng.normal(0.0, 0.015, size=num_beams).astype(np.float32)
        ranges = np.clip(ranges, min_range, max_range)
        inf_mask = rng.random(num_beams) < 0.02
        ranges[inf_mask] = np.inf
        scans[i] = ranges

        # 吸引力 + 排斥力合成为专家 (vx, vy, wz)
        att_x = np.clip(gx / max(g_dist, 1e-3) * min(g_dist, 1.0), -1.0, 1.0)
        att_y = np.clip(gy / max(g_dist, 1e-3) * min(g_dist, 1.0), -1.0, 1.0)
        vx = float(np.clip(0.75 * att_x + rep_x, -0.5, 1.0))
        vy = float(np.clip(0.45 * att_y + rep_y, -0.5, 0.5))
        wz = float(np.clip(1.2 * g_yaw + 0.5 * rep_y, -1.5, 1.5))
        cmds[i] = [vx, vy, wz]

    return scans, goals, cmds


def main() -> None:
    parser = argparse.ArgumentParser(description="生成模拟训练数据")
    parser.add_argument("--out_dir", type=Path, default=Path("datasets/dummy"), help="输出目录")
    parser.add_argument("--num_samples", type=int, default=2000, help="样本数量")
    parser.add_argument("--num_beams", type=int, default=180, help="雷达扇区数")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    scans, goals, cmds = generate_samples(num_samples=args.num_samples, num_beams=args.num_beams)

    np.save(args.out_dir / "scans.npy", scans)
    np.save(args.out_dir / "goals.npy", goals)
    np.save(args.out_dir / "cmds.npy", cmds)
    print(f"[DummyData] 已生成 {args.num_samples} 条样本到 {args.out_dir.resolve()}")
    print(f"  scans: {scans.shape}, goals: {goals.shape}, cmds: {cmds.shape}")


if __name__ == "__main__":
    main()
