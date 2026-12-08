"""报告图 2：各训练变体的验证 loss 曲线（验证集统一按方案 B 截断，固定样本和随机数）。
用法：python plot_val_loss.py --ft_root /root/autodl-tmp/vla/ft --out /root/autodl-tmp/vla/figs/val_loss.png
"""
import argparse, csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--ft_root", default="/root/autodl-tmp/vla/ft")
p.add_argument("--out", default="/root/autodl-tmp/vla/figs/val_loss.png")
a = p.parse_args()
# 固定顺序的分类色（dataviz 参考色板 slot 1–4，已校验）；颜色跟随变体，不跟随排名
series = [("E1B", "E1B: truncate at release+5 (Final)", "#257de0"),
          ("E1A", "E1A: keep all frames", "#f47230"),
          ("E1C", "E1C: post-cut frames sampled x0.2", "#00b894"),
          ("E3", "E3: frozen VLM, action expert only", "#f2a600")]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for key, label, color in series:
    rows = [r for r in csv.DictReader(open(os.path.join(a.ft_root, key, "train_log.csv"))) if r["val_loss"]]
    xs = [int(r["step"]) for r in rows]; ys = [float(r["val_loss"]) for r in rows]
    ax.plot(xs, ys, color=color, lw=2, marker="o", ms=4, label=label)
    ax.annotate(f"{key} {ys[-1]:.4f}", (xs[-1], ys[-1]), xytext=(6, {"E1B": -9, "E1A": 2, "E1C": 6, "E3": 0}[key]),
                textcoords="offset points", fontsize=8, color="#191919", va="center")
ax.set_xlabel("training step (batch 32)", color="#666666")
ax.set_ylabel("validation flow-matching loss", color="#666666")
ax.set_xlim(-50, 2350)
ax.grid(axis="y", color="#e5e5e5", lw=0.8)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color("#bbbbbb")
ax.tick_params(colors="#666666", labelsize=8)
ax.legend(fontsize=8, frameon=False, loc="upper right")
ax.set_title("Step 0 = Base (0.1522). Validation set: 20 held-out trajectories, same for all variants", fontsize=8.5, color="#666666", loc="left")
fig.tight_layout()
os.makedirs(os.path.dirname(a.out), exist_ok=True)
fig.savefig(a.out, dpi=170)
print("saved", a.out)
