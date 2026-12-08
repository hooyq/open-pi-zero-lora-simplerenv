"""批量闭环评测：一个进程加载一个模型，按 configs/splits.json 跑指定组的 episode，逐条写 episodes.csv。

DEV 调试 / 接口体检（第 3 关）和 TEST 正式评测（第 6 关）共用这个脚本，保证两者流程一致。
- 成功判定：最后一步的 info["success"]（见 CLAUDE.md）；另记"中途成功过"和首次成功步数。
- 每个 episode 开始前用 model_seed 重新设种子，单个 episode 可以单独复现。
- 异常不中断：记为失败，异常信息写进 error 列。
- TEST 组必须加 --formal，且不允许 --ablation。

用法（服务器，pizero 环境）：
    python evaluate.py --split dev --model_name base --model_seeds 0 1 2
    python evaluate.py --split dev --model_name base --ablation flip_gripper --model_seeds 0
"""

import argparse
import csv
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
OPEN_PI_ZERO = os.path.join(os.environ["VLA_ROOT"], "open-pi-zero")
os.chdir(OPEN_PI_ZERO)  # config/eval/bridge.yaml 和 config/bridge_statistics.json 用相对路径
sys.path.insert(0, OPEN_PI_ZERO)

import cv2
import hydra
import imageio
import numpy as np
import random
import simpler_env
import torch
from omegaconf import OmegaConf
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict

from src.model.vla.pizero import PiZeroInference

TASKS = ["widowx_spoon_on_towel", "widowx_put_eggplant_in_basket"]
DEFAULT_CKPT = os.path.join(os.environ["VLA_CKPT_DIR"], "bridge_beta_step19296_2024-12-26_22-30_42.pt")
FIELDS = [
    "model", "task", "split", "episode_id", "env_seed", "model_seed", "ablation",
    "success", "ever_success", "first_success_step", "steps", "max_steps",
    "final_gripper_open", "gripper_toggles",
    "error", "video", "wall_time_s",
]


def apply_ablation(adapter, name):
    """故意改错接口，用来观察"接口错了是什么样子"（第 3 关）。"""
    if name == "none":
        return
    if name == "flip_gripper":  # 夹爪开合反过来
        orig = adapter.postprocess_gripper
        adapter.postprocess_gripper = lambda a: -orig(a)
    elif name == "no_denorm":  # 不做反归一化：把 [-1,1] 的归一化值直接当作米/弧度
        adapter.denormalize_bound = lambda x, *args, **kwargs: x
    elif name == "euler_as_axangle":  # 不做欧拉角 → 轴角转换
        import src.agent.env_adapter.simpler as simpler_mod
        simpler_mod.euler2axangle = lambda r, p, y: (np.array([r, p, y]), 1.0)
    else:
        raise ValueError(name)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model(checkpoint_path, device, dtype, delta_path=None):
    """delta_path：第 5 关微调得到的增量 checkpoint（ft_ckpt.py 格式）。
    给了 delta 时建带 LoRA 的模型、LoRA 不合并（原因见 ft_ckpt.py 文件头：合并进 bf16 会舍入掉 LoRA 的改动）。"""
    cfg = OmegaConf.load("config/eval/bridge.yaml")
    data = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    sd = {k.replace("_orig_mod.", ""): v for k, v in data["model"].items()}
    del data
    if delta_path:
        sys.path.insert(0, HERE)
        from ft_ckpt import load_with_delta, lora_cfg
        delta = torch.load(delta_path, weights_only=False, map_location="cpu")
        model = PiZeroInference(lora_cfg(cfg, delta["args"]["lora_r"]), use_ddp=False)
        n = load_with_delta(model, sd, delta["delta"])
        print(f"Loaded delta {delta_path} (step {delta['step']}), {n} LoRA layers kept unmerged")
    else:
        model = PiZeroInference(cfg, use_ddp=False)
        model.load_state_dict(sd, strict=True)
    del sd
    model.freeze_all_weights()
    model.to(dtype).to(device).eval()
    print(f"Loaded {checkpoint_path}")
    return model, cfg


# run_episode 的附加输出（不改返回值，collect.py 也在用）：最后一步夹爪指令是否张开、夹爪开合切换次数。
# 用来识别"夹着物体悬停在目标上方也被判成功"的情况（success 不检查夹爪，见 docs/05 第 1 节）。
LAST_EPISODE = {}


def run_episode(model, cfg, env, adapter, task, episode_id, env_seed, model_seed, dtype, device, video_path,
                record=None):
    """record 不为 None 时（第 4 关采集），每一步追加一条：执行动作前的观测 + 模型原始动作 + 实际执行的动作。"""
    seed_everything(model_seed)
    LAST_EPISODE.clear()
    grip_cmds = []
    adapter.reset()
    obs, _ = env.reset(seed=env_seed, options={"obj_init_options": {"episode_id": episode_id}})
    instruction = env.get_language_instruction()
    frames = [adapter.get_video_frame(env, obs)] if video_path else None
    steps, first_success, info, truncated = 0, None, {"success": False}, False
    while not truncated:
        inputs = adapter.preprocess(env, obs, instruction)
        causal_mask, vlm_pos, proprio_pos, action_pos = model.build_causal_mask_and_position_ids(
            inputs["attention_mask"], dtype=dtype
        )
        itp_mask, action_mask = model.split_full_mask_into_submasks(causal_mask)
        model_inputs = {
            "input_ids": inputs["input_ids"],
            "pixel_values": inputs["pixel_values"].to(dtype),
            "image_text_proprio_mask": itp_mask,
            "action_mask": action_mask,
            "vlm_position_ids": vlm_pos,
            "proprio_position_ids": proprio_pos,
            "action_position_ids": action_pos,
            "proprios": inputs["proprios"].to(dtype),
        }
        model_inputs = {k: v.to(device) for k, v in model_inputs.items()}
        with torch.inference_mode():
            actions = model(**model_inputs)
        model_actions = actions[0].float().cpu().numpy()  # [horizon, 7]，归一化空间，夹爪 [0,1]
        env_actions = adapter.postprocess(model_actions)
        for i, env_action in enumerate(env_actions[: cfg.act_steps]):
            if record is not None:
                image = get_image_from_maniskill2_obs_dict(env, obs)
                record.append(dict(
                    image=cv2.resize(image, adapter.image_size, interpolation=cv2.INTER_LANCZOS4),
                    proprio_raw=adapter.preprocess_proprio(obs).astype(np.float32),
                    action_model=model_actions[i].astype(np.float32),
                    action_env=env_action.astype(np.float32),
                ))
            obs, _, _, truncated, info = env.step(env_action)
            grip_cmds.append(bool(env_action[-1] > 0))  # Bridge adapter：+1 张开，-1 闭合
            steps += 1
            if record is not None:
                record[-1]["success"] = bool(info["success"])
            if frames is not None:
                frames.append(adapter.get_video_frame(env, obs))
            if info["success"] and first_success is None:
                first_success = steps
            if truncated:
                break
    LAST_EPISODE.update(final_gripper_open=int(grip_cmds[-1]) if grip_cmds else "",
                        gripper_toggles=int(sum(a != b for a, b in zip(grip_cmds, grip_cmds[1:]))))
    if frames is not None:
        imageio.mimsave(video_path, frames, fps=5)
    return bool(info["success"]), first_success, steps


def main(args):
    if args.split == "test":
        assert args.formal, "TEST 组只用于正式评测：确认后加 --formal"
        assert args.ablation == "none", "TEST 组不允许 ablation"
    with open(os.path.join(HERE, "..", "configs", "splits.json")) as f:
        splits = json.load(f)

    out_dir = os.path.join(os.environ["VLA_ROOT"], "eval", f"{args.model_name}_{args.split}_{args.ablation}")
    video_dir = os.path.join(out_dir, "videos")
    os.makedirs(video_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "episodes.csv")
    with open(os.path.join(out_dir, "run_config.json"), "w") as f:
        json.dump({**vars(args), "start_time": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)

    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    model, cfg = load_model(args.checkpoint_path, device, dtype, args.delta_path)

    adapter = hydra.utils.instantiate(cfg.env.adapter)
    apply_ablation(adapter, args.ablation)

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for task in args.tasks:
            env = simpler_env.make(task)
            max_steps = env.spec.max_episode_steps
            for episode_id in splits[task][args.split]:
                for model_seed in args.model_seeds:
                    tag = f"{task}_ep{episode_id}_env{args.env_seed}_model{model_seed}"
                    video_path = os.path.join(video_dir, f"{tag}.mp4") if not args.no_video else ""
                    row = dict(
                        model=args.model_name, task=task, split=args.split, episode_id=episode_id,
                        env_seed=args.env_seed, model_seed=model_seed, ablation=args.ablation,
                        max_steps=max_steps, video=video_path, error="",
                    )
                    t0 = time.time()
                    try:
                        success, first, steps = run_episode(
                            model, cfg, env, adapter, task, episode_id, args.env_seed, model_seed,
                            dtype, device, video_path,
                        )
                        row.update(success=int(success), ever_success=int(first is not None),
                                   first_success_step=first if first is not None else "", steps=steps,
                                   **LAST_EPISODE)
                    except Exception as e:  # 记为失败，不中断
                        row.update(success=0, ever_success=0, first_success_step="", steps="",
                                   final_gripper_open="", gripper_toggles="",
                                   error=f"{type(e).__name__}: {e}")
                        traceback.print_exc()
                    row["wall_time_s"] = round(time.time() - t0, 1)
                    writer.writerow(row)
                    f.flush()
                    print(f"[{tag}] success={row['success']} ever={row['ever_success']} "
                          f"first={row['first_success_step']} steps={row['steps']} {row['error']}")
            env.close()

    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    print("\n============ Summary ============")
    for task in args.tasks:
        r = [x for x in rows if x["task"] == task]
        s = sum(int(x["success"]) for x in r)
        e = sum(int(x["ever_success"]) for x in r)
        print(f"{task}: success {s}/{len(r)} | ever succeeded {e}/{len(r)}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=["dev", "test", "train"])
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--checkpoint_path", default=DEFAULT_CKPT)
    parser.add_argument("--delta_path", default=None, help="微调增量 checkpoint（合并进 --checkpoint_path）")
    parser.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    parser.add_argument("--model_seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--env_seed", type=int, default=0)
    parser.add_argument("--ablation", default="none",
                        choices=["none", "flip_gripper", "no_denorm", "euler_as_axangle"])
    parser.add_argument("--no_video", action="store_true")
    parser.add_argument("--formal", action="store_true")
    main(parser.parse_args())
