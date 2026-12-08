"""自采轨迹（selfcollect_v1/trajs/*.npz）→ 训练样本。设计依据见 docs/05-微调实验设计.md 第 2 节。

每个样本 = 第 t 帧：
  image   [3, 224, 224] uint8（与推理时 adapter 一样：已 resize 到 224，不做增强）
  proprio [1, 7]  proprio_raw 用 bridge_statistics 的 p01/p99 做 bound 归一化并裁剪到 [-1,1]
          （与 BridgeSimplerAdapter.preprocess 一致）
  action  [4, 7]  第 t..t+3 步的 action_model（前 6 维已在归一化空间；夹爪默认二值化为 0/1）
  text    语言指令
只使用 t + 3 <= T - 1 的帧（chunk 完整）。

截断方案（scheme）：
  A  全部保留
  B  保留 t < cut，cut = "首次成功之后第一次张开夹爪"的下标 + 1 + k
  C  全部保留，但 t >= cut 的帧采样权重为 c_weight（通过 sample_weights 交给 WeightedRandomSampler）
训练/验证：按轨迹划分，每个 (任务, episode_id) 中文件名排序第一条作验证。
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset


def cut_index(success, grip_open, k):
    """返回 B 方案的截断点（不含）。success/grip_open: [T] bool。"""
    T = len(success)
    fs = int(np.argmax(success)) if success.any() else T
    opens = np.where(grip_open[fs:])[0]
    if len(opens) == 0:
        return T
    return min(T, fs + int(opens[0]) + 1 + k)


class SelfCollectDataset(Dataset):
    def __init__(self, data_dir, stats_path, split="train", scheme="B", k=5, c_weight=0.2,
                 binarize_gripper=True, horizon=4):
        assert scheme in "ABC" and split in ("train", "val")
        with open(stats_path) as f:
            st = json.load(f)["proprio"]
        p01, p99 = np.array(st["p01"]), np.array(st["p99"])

        files = sorted(glob.glob(os.path.join(data_dir, "trajs", "*.npz")))
        groups = defaultdict(list)
        for f in files:
            meta = json.loads(str(np.load(f)["meta"]))
            groups[(meta["task"], meta["episode_id"])].append(f)
        chosen = []
        for key in sorted(groups):
            fs = sorted(groups[key])
            chosen += fs[:1] if split == "val" else fs[1:]

        imgs, props, acts, texts, weights, index = [], [], [], [], [], []
        self.n_traj, self.n_frames_total = len(chosen), 0
        for ti, f in enumerate(chosen):
            d = np.load(f)
            meta = json.loads(str(d["meta"]))
            T = len(d["success"])
            a = d["action_model"].astype(np.float32).copy()
            grip_open = a[:, 6] > 0.5
            if binarize_gripper:
                a[:, 6] = grip_open.astype(np.float32)
            prop = 2 * (d["proprio_raw"] - p01) / (p99 - p01 + 1e-8) - 1
            prop = np.clip(prop, -1, 1).astype(np.float32)
            cut = cut_index(d["success"], grip_open, k)
            last = T - horizon  # 最后一个 chunk 完整的帧下标
            keep_until = min(cut, last + 1) if scheme == "B" else last + 1
            imgs.append(d["image"][:keep_until])
            props.append(prop[:keep_until])
            acts.append(np.stack([a[t:t + horizon] for t in range(keep_until)]))
            texts.append(meta["instruction"])
            for t in range(keep_until):
                index.append((ti, t))
                weights.append(c_weight if (scheme == "C" and t >= cut) else 1.0)
            self.n_frames_total += T

        self.imgs, self.props, self.acts, self.texts = imgs, props, acts, texts
        self.index = index
        self.sample_weights = torch.tensor(weights, dtype=torch.double)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ti, t = self.index[i]
        return {
            "image": torch.from_numpy(self.imgs[ti][t]).permute(2, 0, 1),  # [3, H, W] uint8
            "proprio": torch.from_numpy(self.props[ti][t])[None],          # [1, 7]
            "action": torch.from_numpy(self.acts[ti][t]),                  # [4, 7]
            "text": self.texts[ti],
        }

    def summary(self):
        w = self.sample_weights
        return (f"{self.n_traj} 条轨迹, 原始 {self.n_frames_total} 帧 → 样本 {len(self)} 个"
                f"（权重<1 的 {int((w < 1).sum())} 个，有效样本 {w.sum().item():.0f}）")


if __name__ == "__main__":  # 自检：python ft_dataset.py
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="/root/autodl-tmp/vla/data/selfcollect_v1")
    p.add_argument("--stats", default="/root/autodl-tmp/vla/open-pi-zero/config/bridge_statistics.json")
    args = p.parse_args()
    for scheme in "ABC":
        for split in ("train", "val"):
            ds = SelfCollectDataset(args.data_dir, args.stats, split=split, scheme=scheme)
            print(f"[{scheme}/{split}] {ds.summary()}")
    s = ds[0]
    print({k: (v.shape, v.dtype) if torch.is_tensor(v) else v for k, v in s.items()})
    print("proprio", s["proprio"].numpy().round(3), "\naction\n", s["action"].numpy().round(3))
