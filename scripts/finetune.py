"""第 5 关：在自采数据上微调 open-pi-zero Bridge-Beta。设计见 docs/05-微调实验设计.md。

和作者 src/agent/train.py 的差异（都是有意的）：
- 模型配置从 config/eval/bridge.yaml 出发（time_max_period / action_expert_rope_theta = 10000，
  与 checkpoint 一致；train 配置默认 100 是错的），再打开 LoRA。
- 先建带 LoRA 的模型，再 strict=False 加载 Base，并断言缺的键全是 lora_、没有多余键
  （作者 load_checkpoint 是 strict=True，开 LoRA 会报错；resume 路径还会去加载 optimizer）。
- 数据用 ft_dataset.SelfCollectDataset，不走 RLDS；不做图像增强。
- 保存"增量"checkpoint（ft_ckpt.py）；评测时 LoRA 不合并（bf16 合并会舍入掉改动，见 ft_ckpt.py）。
其余照作者：VLM 挂 LoRA r=32（除最后一层没用到的部分），action expert 全量训练，
AdamW8bit，bf16 + autocast，梯度裁剪 1.0，flow matching 的 t ~ Beta(1.5, 1) 翻转缩放。

用法（服务器）：
  python finetune.py --name E1B --scheme B                  # Final
  python finetune.py --name smoke --scheme B --steps 20 --save_every 0 --val_every 10
"""
import argparse
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OPEN_PI_ZERO = os.path.join(os.environ["VLA_ROOT"], "open-pi-zero")
os.chdir(OPEN_PI_ZERO)
sys.path.insert(0, OPEN_PI_ZERO)
sys.path.insert(0, HERE)

import bitsandbytes as bnb
import numpy as np
import random
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import AutoTokenizer

from src.model.vla.pizero import PiZero
from src.model.vla.processing import VLAProcessor

from ft_ckpt import extract_delta, lora_cfg, strip_compile_prefix
from ft_dataset import SelfCollectDataset

BASE_CKPT = os.path.join(os.environ["VLA_CKPT_DIR"], "bridge_beta_step19296_2024-12-26_22-30_42.pt")


def build_cfg(lora_r):
    cfg = lora_cfg(OmegaConf.load("config/eval/bridge.yaml"), lora_r)
    assert cfg.time_max_period == 10000.0 and cfg.action_expert_rope_theta == 10000.0
    return cfg


def build_model(cfg, freeze_vlm):
    model = PiZero(cfg, use_ddp=False)
    data = torch.load(BASE_CKPT, weights_only=True, map_location="cpu")
    missing, unexpected = model.load_state_dict(strip_compile_prefix(data["model"]), strict=False)
    del data
    assert not unexpected, f"多余的键: {unexpected[:5]}"
    assert missing and all("lora_" in k for k in missing), f"缺的键不全是 LoRA: {[k for k in missing if 'lora_' not in k][:5]}"
    print(f"Base 已加载；新挂的 LoRA 张量 {len(missing)} 个（B 初始化为 0 → 此刻输出与 Base 相同）")
    model.tie_action_proprio_weights()
    model.freeze_unused_weights()
    model.freeze_non_lora_weights_in_vlm()
    if freeze_vlm:  # E3：只训 action expert
        for p in model.lora_trainable_vlm_parameters:
            p.requires_grad = False
    return model


def count(params):
    return sum(p.numel() for p in params) / 1e9


def main(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device, dtype = torch.device("cuda"), torch.bfloat16
    out_dir = os.path.join(args.out_root, args.name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # 数据
    stats = os.path.join(OPEN_PI_ZERO, "config/bridge_statistics.json")
    ds_kw = dict(scheme=args.scheme, k=args.k, c_weight=args.c_weight, binarize_gripper=not args.no_binarize)
    train_ds = SelfCollectDataset(args.data_dir, stats, split="train", **ds_kw)
    val_ds = SelfCollectDataset(args.data_dir, stats, split="val", **{**ds_kw, "scheme": "B"})  # 验证集统一用 B，便于横向比较
    print("train:", train_ds.summary()); print("val:  ", val_ds.summary())
    g = torch.Generator().manual_seed(args.seed)
    n_draw = args.steps * args.batch
    sampler = WeightedRandomSampler(train_ds.sample_weights, num_samples=n_draw, replacement=True, generator=g)
    loader = DataLoader(train_ds, batch_size=args.micro_batch, sampler=sampler, num_workers=4,
                        collate_fn=lambda b: b, drop_last=True)
    val_idx = torch.randperm(len(val_ds), generator=torch.Generator().manual_seed(0))[: args.val_size].tolist()

    # 模型
    cfg = build_cfg(args.lora_r)
    model = build_model(cfg, args.freeze_vlm).to(dtype).to(device)
    model.train()
    action_params = model.action_expert_parameters
    vlm_params = [] if args.freeze_vlm else model.lora_trainable_vlm_parameters
    print(f"可训练参数：action expert {count(action_params):.3f}B，VLM LoRA {count(vlm_params):.3f}B")
    trained = action_params + vlm_params
    opts = [bnb.optim.AdamW8bit(action_params, lr=args.lr, weight_decay=0)]
    if vlm_params:
        opts.append(bnb.optim.AdamW8bit(vlm_params, lr=args.lr, weight_decay=0))
    warm = lambda s: min(1.0, (s + 1) / args.warmup)
    scheds = [torch.optim.lr_scheduler.LambdaLR(o, warm) for o in opts]

    tok = AutoTokenizer.from_pretrained(cfg.env.adapter.pretrained_model_path, padding_side="right")
    processor = VLAProcessor(tok, num_image_tokens=cfg.vision.config.num_image_tokens,
                             max_seq_len=cfg.env.adapter.max_seq_len, tokenizer_padding=cfg.env.adapter.tokenizer_padding)
    beta = torch.distributions.Beta(1.5, 1.0)
    t_max = 1 - 0.001

    def to_inputs(batch, t=None):
        images = torch.stack([b["image"] for b in batch])
        mi = processor(text=[b["text"] for b in batch], images=images)
        causal_mask, vlm_pos, prop_pos, act_pos = model.build_causal_mask_and_position_ids(mi["attention_mask"], dtype)
        if t is None:
            t = t_max * (1 - beta.sample((len(batch),)))
        inp = dict(input_ids=mi["input_ids"], pixel_values=mi["pixel_values"].to(dtype), causal_mask=causal_mask,
                   vlm_position_ids=vlm_pos, proprio_position_ids=prop_pos, action_position_ids=act_pos,
                   proprios=torch.stack([b["proprio"] for b in batch]).to(dtype),
                   actions=torch.stack([b["action"] for b in batch]).to(dtype), t=t.to(dtype))
        return {k: v.to(device) for k, v in inp.items()}

    @torch.no_grad()
    def validate():
        """固定样本 + 固定随机数（t 和噪声）的 flow matching loss，只用于监控。"""
        # 不调用 model.eval()：LoRALinear.eval() 会把 B@A 加进 bf16 权重、train() 再减回去，
        # bf16 下加减不可逆，每验证一次 Base 权重就漂一点。模型里没有 dropout，train 模式前向即可。
        cpu_state, cuda_state = torch.get_rng_state(), torch.cuda.get_rng_state()
        torch.manual_seed(1234)
        losses = []
        for i in range(0, len(val_idx), args.micro_batch):
            batch = [val_ds[j] for j in val_idx[i:i + args.micro_batch]]
            with torch.autocast("cuda", dtype=dtype):
                losses.append(model(**to_inputs(batch)).item() * len(batch))
        torch.set_rng_state(cpu_state); torch.cuda.set_rng_state(cuda_state)
        return sum(losses) / len(val_idx)

    def save(step):
        path = os.path.join(args.ckpt_root, args.name, f"step{step}.pt")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"delta": extract_delta(model.state_dict()), "step": step, "args": vars(args),
                    "base": os.path.basename(BASE_CKPT)}, path)
        print(f"  saved {path} ({os.path.getsize(path) / 1e9:.2f} GB)")

    log_f = open(os.path.join(out_dir, "train_log.csv"), "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["step", "train_loss", "val_loss", "lr", "peak_vram_gb", "elapsed_s"])

    accum = args.batch // args.micro_batch
    assert accum * args.micro_batch == args.batch
    v0 = validate()
    print(f"step 0 | val {v0:.4f}")
    log.writerow([0, "", f"{v0:.5f}", 0, "", 0])
    if args.save_every:
        save(0)

    t0, step, micro, run_loss = time.time(), 0, 0, []
    for batch in loader:
        with torch.autocast("cuda", dtype=dtype):
            loss = model(**to_inputs(batch))
        (loss / accum).backward()
        run_loss.append(loss.item())
        micro += 1
        if micro % accum:
            continue
        torch.nn.utils.clip_grad_norm_(trained, max_norm=1.0)
        for o, s in zip(opts, scheds):
            o.step(); s.step(); o.zero_grad(set_to_none=True)
        step += 1
        val = validate() if (args.val_every and step % args.val_every == 0) or step == args.steps else None
        if step % args.log_every == 0 or val is not None:
            tl = float(np.mean(run_loss)); run_loss = []
            vram = torch.cuda.max_memory_reserved() / 1024 ** 3
            el = time.time() - t0
            lr = opts[0].param_groups[0]["lr"]
            print(f"step {step}/{args.steps} | train {tl:.4f}" + (f" | val {val:.4f}" if val is not None else "")
                  + f" | lr {lr:.2e} | vram {vram:.1f}G | {el / step:.2f}s/step | 剩余 {(args.steps - step) * el / step / 60:.0f}min",
                  flush=True)
            log.writerow([step, f"{tl:.5f}", "" if val is None else f"{val:.5f}", lr, f"{vram:.2f}", f"{el:.0f}"])
            log_f.flush()
        if (args.save_every and step % args.save_every == 0) or step == args.steps:
            save(step)
        if step >= args.steps:
            break
    log_f.close()
    print("done")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--scheme", choices=list("ABC"), default="B")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--c_weight", type=float, default=0.2)
    p.add_argument("--no_binarize", action="store_true")
    p.add_argument("--freeze_vlm", action="store_true", help="E3：VLM 不训练")
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--micro_batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--save_every", type=int, default=500, help="0=只存最后一步")
    p.add_argument("--val_every", type=int, default=250)
    p.add_argument("--val_size", type=int, default=256)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data_dir", default=os.path.join(os.environ["VLA_DATA_DIR"], "selfcollect_v1"))
    p.add_argument("--out_root", default=os.path.join(os.environ["VLA_ROOT"], "ft"))
    p.add_argument("--ckpt_root", default=os.path.join(os.environ["VLA_CKPT_DIR"], "ft"))
    main(p.parse_args())
