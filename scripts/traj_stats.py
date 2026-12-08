"""统计自采轨迹的三个时刻，用来决定成功后的静止帧怎么处理（第 5 关数据预处理）。

每条轨迹算：
  first_success  首次 info["success"]=True 的步（1 起计，和 attempts.csv 一致）
  close_step     夹爪第一次闭合（模型输出夹爪 < 0.5）
  release_step   闭合之后第一次重新张开（> 0.5）——"松手"
  n_toggles      夹爪开/合切换次数（>2 说明有重抓）
  still_step     从这一步起直到结束，末端每步位移都 < --still_mm（"停住"）
只读 npz，不需要 GPU / 仿真器，无卡模式即可运行。

用法：python traj_stats.py --data_dir /root/autodl-tmp/vla/data/selfcollect_v1
"""
import argparse
import csv
import glob
import json
import os

import numpy as np


def first_true(mask, start=0):
    idx = np.where(mask[start:])[0]
    return int(idx[0]) + start if len(idx) else None


def analyze(path, still_mm):
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    T = len(d["success"])
    succ = d["success"]
    grip_open = d["action_model"][:, 6] > 0.5        # 模型夹爪输出：1=张开，0=闭合
    pos = d["proprio_raw"][:, :3]                     # 末端 xyz（米），执行该步动作之前的观测
    disp_mm = np.linalg.norm(np.diff(pos, axis=0), axis=1) * 1000  # [T-1]

    fs = first_true(succ)
    close = first_true(~grip_open)
    release = first_true(grip_open, close + 1) if close is not None else None
    toggles = int(np.sum(grip_open[1:] != grip_open[:-1]))

    # still：最后一段连续"小位移"的起点
    moving = disp_mm >= still_mm
    last_move = np.where(moving)[0]
    still = int(last_move[-1]) + 2 if len(last_move) else 1  # +1 转成步号，+1 指向静止段第一步
    still = still if still <= T else None

    to_step = lambda i: None if i is None else i + 1  # 0 起 → 1 起
    return dict(
        task=meta["task"].replace("widowx_", ""),
        episode_id=meta["episode_id"],
        model_seed=meta["model_seed"],
        T=T,
        final_success=bool(succ[-1]),
        first_success=to_step(fs),
        close_step=to_step(close),
        release_step=to_step(release),
        n_toggles=toggles,
        still_step=still,
        success_frac_after_first=round((T - fs) / T, 3) if fs is not None else None,
        file=os.path.basename(path),
    ), disp_mm


def fmt_dist(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "n=0"
    q = np.percentile(xs, [0, 25, 50, 75, 100])
    return f"n={len(xs)}  min/25/中位/75/max = " + "/".join(f"{v:.0f}" for v in q)


def main(args):
    files = sorted(glob.glob(os.path.join(args.data_dir, "trajs", "*.npz")))
    rows, disps = [], {}
    for f in files:
        r, disp = analyze(f, args.still_mm)
        rows.append(r)
        disps.setdefault(r["task"], []).append(disp)

    out = os.path.join(args.data_dir, "traj_stats.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    for task in sorted({r["task"] for r in rows}):
        rs = [r for r in rows if r["task"] == task]
        n = len(rs)
        print(f"\n===== {task}  （{n} 条，每条 {rs[0]['T']} 步）=====")
        alld = np.concatenate(disps[task])
        print("每步末端位移(mm) 分位数 10/25/50/75/90:",
              "/".join(f"{v:.1f}" for v in np.percentile(alld, [10, 25, 50, 75, 90])))
        print("首次成功步  ", fmt_dist([r["first_success"] for r in rs]))
        print("夹爪闭合步  ", fmt_dist([r["close_step"] for r in rs]))
        print("松手步      ", fmt_dist([r["release_step"] for r in rs]))
        print(f"停住步(<{args.still_mm}mm)", fmt_dist([r["still_step"] for r in rs]))

        no_release = sum(r["release_step"] is None for r in rs)
        rel_after = sum(r["release_step"] is not None and r["first_success"] is not None
                        and r["release_step"] > r["first_success"] for r in rs)
        regrasp = sum(r["n_toggles"] > 2 for r in rs)
        not_final = sum(not r["final_success"] for r in rs)
        print(f"从未松手                 {no_release}/{n}")
        print(f"松手晚于首次成功         {rel_after}/{n}   ← 截在首次成功会丢掉松手")
        print(f"夹爪切换>2次(有重抓)     {regrasp}/{n}")
        print(f"最后一步不成功(应为0)    {not_final}/{n}")
        print("首次成功后帧占比         ", fmt_dist([100 * r["success_frac_after_first"] for r in rs]), "(%)")
    print(f"\n逐条结果已写入 {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="/root/autodl-tmp/vla/data/selfcollect_v1")
    p.add_argument("--still_mm", type=float, default=2.0, help="每步末端位移小于它算'没动'")
    main(p.parse_args())
