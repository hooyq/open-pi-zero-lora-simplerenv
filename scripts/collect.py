"""第 4 关：用 Base 在 TRAIN 组初始状态上自采成功轨迹（按配额采集，见 docs/04-数据采集.md）。

规则：每个 (任务, TRAIN episode_id) 采满 --target_success 条最后一步成功的轨迹就停，最多尝试 --max_attempts 次。
- 每次尝试（成功或失败）都写进 attempts.csv；只有成功的轨迹保存成 npz。
- 模型 seed = --seed_start + 尝试序号，与 DEV/TEST 用的 seed（0–2）错开。
- 可断点续跑：重新运行同一命令，会读取已有的 attempts.csv，从中断处继续。

用法（服务器，pizero 环境）：
    python collect.py
"""

import argparse
import csv
import json
import os
import time
import traceback
from collections import defaultdict

import evaluate as ev  # 复用同一套模型加载和闭环逻辑（会 chdir 到 open-pi-zero）
import hydra
import numpy as np
import simpler_env
import torch

FIELDS = [
    "task", "split", "episode_id", "env_seed", "model_seed", "attempt",
    "success", "ever_success", "first_success_step", "steps", "kept", "file", "error", "wall_time_s",
]


def save_traj(path, record, meta):
    np.savez_compressed(
        path,
        image=np.stack([r["image"] for r in record]),              # [T, 224, 224, 3] uint8，模型看到的图像
        proprio_raw=np.stack([r["proprio_raw"] for r in record]),  # [T, 7] xyz + rpy(top-down 坐标系) + 夹爪开度，未归一化
        action_model=np.stack([r["action_model"] for r in record]),  # [T, 7] 模型原始输出：前 6 维归一化到 [-1,1]，夹爪 [0,1]
        action_env=np.stack([r["action_env"] for r in record]),    # [T, 7] 实际执行：米 + 轴角 + 夹爪 ±1
        success=np.array([r["success"] for r in record]),          # [T] 每步执行后的 info["success"]
        meta=json.dumps(meta),
    )


def main(args):
    with open(os.path.join(ev.HERE, "..", "configs", "splits.json")) as f:
        splits = json.load(f)
    out_dir = args.out_dir
    traj_dir = os.path.join(out_dir, "trajs")
    os.makedirs(traj_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "attempts.csv")

    # 断点续跑：统计已有记录
    done = defaultdict(lambda: {"attempts": 0, "kept": 0})
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                key = (row["task"], int(row["episode_id"]))
                done[key]["attempts"] += 1
                done[key]["kept"] += int(row["kept"])
    else:
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
        with open(os.path.join(out_dir, "collect_config.json"), "w") as f:
            json.dump({**vars(args), "start_time": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)

    device, dtype = torch.device("cuda:0"), torch.bfloat16
    model, cfg = ev.load_model(args.checkpoint_path, device, dtype)
    adapter = hydra.utils.instantiate(cfg.env.adapter)

    for task in args.tasks:
        env = simpler_env.make(task)
        for episode_id in splits[task]["train"]:
            state = done[(task, episode_id)]
            while state["kept"] < args.target_success and state["attempts"] < args.max_attempts:
                attempt = state["attempts"]
                model_seed = args.seed_start + attempt
                tag = f"{task}_ep{episode_id}_model{model_seed}"
                row = dict(task=task, split="train", episode_id=episode_id, env_seed=args.env_seed,
                           model_seed=model_seed, attempt=attempt, kept=0, file="", error="")
                record, t0 = [], time.time()
                try:
                    success, first, steps = ev.run_episode(
                        model, cfg, env, adapter, task, episode_id, args.env_seed, model_seed,
                        dtype, device, video_path="", record=record,
                    )
                    row.update(success=int(success), ever_success=int(first is not None),
                               first_success_step=first if first is not None else "", steps=steps)
                    if success:
                        path = os.path.join(traj_dir, f"{tag}.npz")
                        save_traj(path, record, dict(
                            task=task, episode_id=episode_id, env_seed=args.env_seed, model_seed=model_seed,
                            instruction=env.get_language_instruction(), first_success_step=first,
                            checkpoint=os.path.basename(args.checkpoint_path),
                        ))
                        row.update(kept=1, file=os.path.relpath(path, out_dir))
                except Exception as e:  # 记为失败，不中断
                    row.update(success=0, ever_success=0, first_success_step="", steps="",
                               error=f"{type(e).__name__}: {e}")
                    traceback.print_exc()
                row["wall_time_s"] = round(time.time() - t0, 1)
                with open(csv_path, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
                state["attempts"] += 1
                state["kept"] += row["kept"]
                print(f"[{tag}] success={row['success']} kept {state['kept']}/{args.target_success} "
                      f"after {state['attempts']} attempts {row['error']}", flush=True)
        env.close()

    print("\n============ Summary ============")
    for task in args.tasks:
        ids = splits[task]["train"]
        a = sum(done[(task, i)]["attempts"] for i in ids)
        k = sum(done[(task, i)]["kept"] for i in ids)
        print(f"{task}: kept {k} / attempts {a} ({k / max(a, 1):.1%})")
        print("  per id (kept/attempts): " + ", ".join(
            f"{i}:{done[(task, i)]['kept']}/{done[(task, i)]['attempts']}" for i in ids))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_path", default=ev.DEFAULT_CKPT)
    parser.add_argument("--tasks", nargs="+", default=ev.TASKS, choices=ev.TASKS)
    parser.add_argument("--target_success", type=int, default=15)
    parser.add_argument("--max_attempts", type=int, default=40)
    parser.add_argument("--seed_start", type=int, default=1000)
    parser.add_argument("--env_seed", type=int, default=0)
    parser.add_argument("--out_dir", default=os.path.join(os.environ["VLA_DATA_DIR"], "selfcollect_v1"))
    main(parser.parse_args())
