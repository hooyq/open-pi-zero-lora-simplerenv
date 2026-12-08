"""第 1 关：不加载模型，用随机动作在 SimplerEnv 里跑一段，验证渲染、step、success 字段都正常，并录视频。

用法（在服务器上，pizero 环境）：
    python smoke_random.py --task widowx_spoon_on_towel --episode_id 0 --steps 30
    python smoke_random.py --task widowx_spoon_on_towel --check_seed   # 验证 env seed 是否改变初始摆放
"""

import argparse
import os

import imageio
import numpy as np
import simpler_env
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict


def reset(env, episode_id, seed):
    obs, info = env.reset(seed=seed, options={"obj_init_options": {"episode_id": episode_id}})
    return obs, info


def run_random(args):
    env = simpler_env.make(args.task)
    obs, info = reset(env, args.episode_id, args.seed)
    print("instruction :", env.get_language_instruction())
    print("max steps   :", env.spec.max_episode_steps)
    print("action space:", env.action_space)
    print("reset info  :", info)

    rng = np.random.default_rng(args.seed)
    frames = [get_image_from_maniskill2_obs_dict(env, obs)]
    print("image shape :", frames[0].shape, frames[0].dtype)
    for t in range(args.steps):
        low, high = env.action_space.low, env.action_space.high
        action = rng.uniform(low, high).astype(np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        frames.append(get_image_from_maniskill2_obs_dict(env, obs))
        if t == 0:
            print("step info keys:", sorted(info.keys()))
        if truncated:
            break
    print(f"steps={t + 1} terminated={terminated} truncated={truncated} success={info.get('success')}")

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"random_{args.task}_ep{args.episode_id}_seed{args.seed}.mp4")
    imageio.mimsave(path, frames, fps=5)
    print("video saved :", path)
    env.close()


def check_seed(args):
    """同一 episode_id、不同 env seed，比较 reset 后的第一帧；全部 diff=0 说明 seed 不改变初始摆放。"""
    env = simpler_env.make(args.task)
    first = {}
    for ep in (0, 1):
        for seed in (0, 1, 12345):
            obs, _ = reset(env, ep, seed)
            first[(ep, seed)] = get_image_from_maniskill2_obs_dict(env, obs).astype(np.int16)
    for ep in (0, 1):
        for seed in (1, 12345):
            diff = np.abs(first[(ep, seed)] - first[(ep, 0)]).mean()
            print(f"episode_id={ep} seed=0 vs seed={seed}: mean |pixel diff| = {diff:.3f}")
    diff = np.abs(first[(1, 0)] - first[(0, 0)]).mean()
    print(f"seed=0 episode_id=0 vs 1: mean |pixel diff| = {diff:.3f}  (应明显 > 0)")
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="widowx_spoon_on_towel")
    parser.add_argument("--episode_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--out_dir", default=os.path.expandvars("$VLA_ROOT/videos/smoke"))
    parser.add_argument("--check_seed", action="store_true")
    args = parser.parse_args()
    check_seed(args) if args.check_seed else run_random(args)
