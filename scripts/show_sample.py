"""作业 4.1 第 1 条：展示训练样本的图像、指令与动作格式。输出一张图 + 一段文字说明。

用法：python show_sample.py --out /root/autodl-tmp/vla/figs
取一条茄子轨迹，画 4 个关键帧（开始 / 夹爪闭合 / 首次成功 / 截断点），
并打印其中一帧作为训练样本时的完整字段（proprio 归一化前后、4 步动作 chunk）。
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ft_dataset import cut_index

p = argparse.ArgumentParser()
p.add_argument("--data_dir", default="/root/autodl-tmp/vla/data/selfcollect_v1")
p.add_argument("--stats", default="/root/autodl-tmp/vla/open-pi-zero/config/bridge_statistics.json")
p.add_argument("--file", default="widowx_put_eggplant_in_basket_ep15_model1000.npz")
p.add_argument("--out", default="/root/autodl-tmp/vla/figs")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

d = np.load(os.path.join(args.data_dir, "trajs", args.file))
meta = json.loads(str(d["meta"]))
st = json.load(open(args.stats))
a = d["action_model"]
grip_open = a[:, 6] > 0.5
close = int(np.argmax(~grip_open))
fs = int(np.argmax(d["success"]))
cut = cut_index(d["success"], grip_open, 5)
keys = [(0, "t=0 start"), (close, f"t={close} gripper closes"), (fs, f"t={fs} first success"),
        (cut - 1, f"t={cut - 1} last kept (scheme B)")]

fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
for ax, (t, title) in zip(axes, keys):
    ax.imshow(d["image"][t]); ax.set_title(title, fontsize=10); ax.axis("off")
fig.suptitle(f'"{meta["instruction"]}"  ({meta["task"]}, episode_id={meta["episode_id"]}, '
             f'model seed={meta["model_seed"]}, T={len(a)})', fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(args.out, "sample_frames.png"), dpi=150)

t = close
p01, p99 = np.array(st["proprio"]["p01"]), np.array(st["proprio"]["p99"])
prop = np.clip(2 * (d["proprio_raw"][t] - p01) / (p99 - p01 + 1e-8) - 1, -1, 1)
chunk = a[t:t + 4].copy(); chunk[:, 6] = (chunk[:, 6] > 0.5)
np.set_printoptions(precision=3, suppress=True, linewidth=120)
print(f"样本 = 第 {t} 帧")
print("image  :", d["image"][t].shape, d["image"][t].dtype, "（已 resize 到 224×224，模型输入前再按 ImageNet 均值方差归一化）")
print("text   :", repr(meta["instruction"]))
print("proprio raw  [x y z (m), roll pitch yaw (rad, top-down 坐标系), gripper opening]:\n ", d["proprio_raw"][t])
print("proprio norm [bound 归一化到 [-1,1]，p01/p99 来自 bridge_statistics.json]:\n ", prop)
print("action chunk [4 步 × 7 维：Δxyz, Δrpy 归一化到 [-1,1]；gripper 二值化 1=张开 0=闭合]:\n", chunk)
print("同一帧实际执行的环境动作 action_env [Δxyz (m), 轴角 (rad), gripper ±1]:\n ", d["action_env"][t])
print("action p01:", np.array(st["action"]["p01"])); print("action p99:", np.array(st["action"]["p99"]))
