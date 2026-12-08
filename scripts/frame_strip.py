"""案例分析用：把同一初始状态下 Base / Final 两个视频按相同步数抽帧，拼成两行对比图。
用法：python frame_strip.py --videos base.mp4 final.mp4 --labels Base Final --steps 0 10 20 ... --out case.png
视频第 0 帧是 reset 后的初始画面，第 k 帧是执行完第 k 步之后（evaluate.py 录制，5fps）。
"""
import argparse
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--videos", nargs="+", required=True)
p.add_argument("--labels", nargs="+", required=True)
p.add_argument("--steps", nargs="+", type=int, required=True)
p.add_argument("--title", default="")
p.add_argument("--out", required=True)
a = p.parse_args()
vids = [imageio.mimread(v, memtest=False) for v in a.videos]
fig, axes = plt.subplots(len(vids), len(a.steps), figsize=(1.9 * len(a.steps), 1.75 * len(vids) + 0.3))
for r, (frames, lab) in enumerate(zip(vids, a.labels)):
    for c, s in enumerate(a.steps):
        ax = axes[r][c]
        ax.imshow(frames[min(s, len(frames) - 1)]); ax.set_xticks([]); ax.set_yticks([])
        if r == 0: ax.set_title(f"step {s}", fontsize=8)
        if c == 0: ax.set_ylabel(lab, fontsize=9)
if a.title: fig.suptitle(a.title, fontsize=9)
fig.tight_layout()
fig.savefig(a.out, dpi=130)
print("saved", a.out, "frames per video:", [len(v) for v in vids])
