"""第 2 关：在 DEV 的 episode 上跑一次 Base，看它能不能完成任务。

改自 open-pi-zero/scripts/try_checkpoint_in_simpler.py（commit c3df7fb），改动：
1. episode_id 必须指定，且只允许 DEV 组（读 configs/splits.json），防止误碰 TEST；
2. env.reset 传入 env seed，模型 seed 和 env seed 分开记录；
3. 每一步记录 info["success"]，同时报告"最后一步成功"和"中途是否成功过"；
4. 视频存到 $VLA_ROOT/videos/try/。

用法（服务器，pizero 环境）：
    python try_base.py --task widowx_spoon_on_towel --episode_id 0
"""

import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OPEN_PI_ZERO = os.path.join(os.environ["VLA_ROOT"], "open-pi-zero")
os.chdir(OPEN_PI_ZERO)  # config/eval/bridge.yaml 和 config/bridge_statistics.json 用相对路径
sys.path.insert(0, OPEN_PI_ZERO)

import hydra
import imageio
import numpy as np
import simpler_env
import torch
from omegaconf import OmegaConf

from src.model.vla.pizero import PiZeroInference

DEFAULT_CKPT = os.path.join(os.environ["VLA_CKPT_DIR"], "bridge_beta_step19296_2024-12-26_22-30_42.pt")


def load_checkpoint(model, path):
    data = torch.load(path, weights_only=True, map_location="cpu")
    data["model"] = {k.replace("_orig_mod.", ""): v for k, v in data["model"].items()}
    model.load_state_dict(data["model"], strict=True)
    print(f"Loaded model from {path}")


def main(args):
    with open(os.path.join(HERE, "..", "configs", "splits.json")) as f:
        dev_ids = json.load(f)[args.task]["dev"]
    assert args.episode_id in dev_ids, f"episode_id {args.episode_id} 不在 DEV 组 {dev_ids}，拒绝运行"

    random.seed(args.model_seed)
    np.random.seed(args.model_seed)
    torch.manual_seed(args.model_seed)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if args.use_bf16 else torch.float32

    cfg = OmegaConf.load("config/eval/bridge.yaml")
    model = PiZeroInference(cfg, use_ddp=False)
    load_checkpoint(model, args.checkpoint_path)
    model.freeze_all_weights()
    model.to(dtype)
    model.to(device)
    model.eval()

    env = simpler_env.make(args.task)
    env_adapter = hydra.utils.instantiate(cfg.env.adapter)
    env_adapter.reset()
    obs, reset_info = env.reset(
        seed=args.env_seed, options={"obj_init_options": {"episode_id": args.episode_id}}
    )
    instruction = env.get_language_instruction()
    print(f"Instruction: {instruction} | max steps: {env.spec.max_episode_steps}")

    out_dir = os.path.join(os.environ["VLA_ROOT"], "videos", "try")
    os.makedirs(out_dir, exist_ok=True)
    video_path = os.path.join(
        out_dir, f"base_{args.task}_ep{args.episode_id}_env{args.env_seed}_model{args.model_seed}.mp4"
    )
    video_writer = imageio.get_writer(video_path, fps=5)
    video_writer.append_data(env_adapter.get_video_frame(env, obs))

    cnt_step, success_steps, inference_times = 0, [], []
    truncated = False
    while not truncated:
        inputs = env_adapter.preprocess(env, obs, instruction)
        causal_mask, vlm_position_ids, proprio_position_ids, action_position_ids = (
            model.build_causal_mask_and_position_ids(inputs["attention_mask"], dtype=dtype)
        )
        image_text_proprio_mask, action_mask = model.split_full_mask_into_submasks(causal_mask)
        inputs = {
            "input_ids": inputs["input_ids"],
            "pixel_values": inputs["pixel_values"].to(dtype),
            "image_text_proprio_mask": image_text_proprio_mask,
            "action_mask": action_mask,
            "vlm_position_ids": vlm_position_ids,
            "proprio_position_ids": proprio_position_ids,
            "action_position_ids": action_position_ids,
            "proprios": inputs["proprios"].to(dtype),
        }
        inputs = {k: v.to(device) for k, v in inputs.items()}
        start = time.time()
        with torch.inference_mode():
            actions = model(**inputs)
        inference_times.append(time.time() - start)
        env_actions = env_adapter.postprocess(actions[0].float().cpu().numpy())

        for env_action in env_actions[: cfg.act_steps]:
            obs, reward, terminated, truncated, info = env.step(env_action)
            cnt_step += 1
            video_writer.append_data(env_adapter.get_video_frame(env, obs))
            if info["success"]:
                success_steps.append(cnt_step)
            if truncated:
                break
    video_writer.close()

    print("\n============ Summary ============")
    print(f"Task / episode_id   : {args.task} / {args.episode_id}")
    print(f"env seed / model seed: {args.env_seed} / {args.model_seed}")
    print(f"Total env steps     : {cnt_step}")
    print(f"Success at last step: {bool(info['success'])}")
    print(f"Ever succeeded      : {len(success_steps) > 0} (first at step {success_steps[0] if success_steps else '-'})")
    print(f"Avg inference time  : {np.mean(inference_times[1:]):.3f}s (first call {inference_times[0]:.2f}s)")
    print(f"Peak VRAM           : {torch.cuda.max_memory_reserved() / 1024**3:.2f} GB")
    print(f"Video               : {video_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["widowx_spoon_on_towel", "widowx_put_eggplant_in_basket"])
    parser.add_argument("--episode_id", type=int, required=True)
    parser.add_argument("--env_seed", type=int, default=0)
    parser.add_argument("--model_seed", type=int, default=42)
    parser.add_argument("--checkpoint_path", default=DEFAULT_CKPT)
    parser.add_argument("--use_bf16", action="store_true", default=True)
    main(parser.parse_args())
