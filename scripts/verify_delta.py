"""校验增量 checkpoint 的合并是否正确：同一批输入、同一组随机数下，
  (1) 训练形态：带 LoRA 的模型 + 增量参数（LoRA 未合并）
  (2) 评测形态：evaluate.py 的加载路径（ft_ckpt.load_with_delta + eval()，LoRA 不合并）
  (3) Base
计算 flow matching loss。期望 (1) == (2)，且 (1) 与 (3) 不同（说明增量确实生效）。
另有逐层检验：LoRALinear(x) vs x @ (W + B@A)（合并公式本身；bf16 下合并误差与 LoRA 改动同量级，所以评测不合并）。

用法：python verify_delta.py --delta /root/autodl-tmp/ckpt/ft/smoke/step20.pt
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import finetune as ft  # 会 chdir 到 open-pi-zero
import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from src.model.vla.pizero import PiZero
from src.model.vla.processing import VLAProcessor
from ft_ckpt import apply_delta, strip_compile_prefix
from ft_dataset import SelfCollectDataset


USE_AMP = True


def loss_on(model, batch_inputs, seed):
    torch.manual_seed(seed)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_AMP):
        return model(**batch_inputs).item()


def main(args):
    global USE_AMP
    device, dtype = torch.device("cuda"), (torch.float32 if args.fp32 else torch.bfloat16)
    USE_AMP = not args.fp32
    delta = torch.load(args.delta, weights_only=False, map_location="cpu")["delta"]
    if args.perturb:  # 人为放大 LoRA 的作用，专门检验合并公式（训练步数少时真实增量太小，分辨不出来）
        g = torch.Generator().manual_seed(0)
        for k in delta:
            if k.endswith(".lora_B"):
                delta[k] = (torch.randn(delta[k].shape, generator=g) * args.perturb).to(delta[k].dtype)
        print(f"perturb: lora_B ~ N(0, {args.perturb}^2)")
    stats = os.path.join(ft.OPEN_PI_ZERO, "config/bridge_statistics.json")
    ds = SelfCollectDataset(os.path.join(os.environ["VLA_DATA_DIR"], "selfcollect_v1"), stats, split="val", scheme="B")
    batch = [ds[i] for i in range(0, len(ds), len(ds) // 8)][:8]

    eval_cfg = OmegaConf.load("config/eval/bridge.yaml")
    tok = AutoTokenizer.from_pretrained(eval_cfg.env.adapter.pretrained_model_path, padding_side="right")
    proc = VLAProcessor(tok, num_image_tokens=256, max_seq_len=276, tokenizer_padding="max_length")

    def inputs_for(model):
        images = torch.stack([b["image"] for b in batch])
        mi = proc(text=[b["text"] for b in batch], images=images)
        cm, vp, pp, ap = model.build_causal_mask_and_position_ids(mi["attention_mask"], dtype)
        inp = dict(input_ids=mi["input_ids"], pixel_values=mi["pixel_values"].to(dtype), causal_mask=cm,
                   vlm_position_ids=vp, proprio_position_ids=pp, action_position_ids=ap,
                   proprios=torch.stack([b["proprio"] for b in batch]).to(dtype),
                   actions=torch.stack([b["action"] for b in batch]).to(dtype),
                   t=torch.linspace(0.1, 0.9, len(batch)).to(dtype))
        return {k: v.to(device) for k, v in inp.items()}

    res = {}
    base_sd = strip_compile_prefix(torch.load(ft.BASE_CKPT, weights_only=True, map_location="cpu")["model"])
    merged, n_lora, n_full = apply_delta(base_sd, delta)
    print(f"merged: {n_lora} LoRA layers, {n_full} full tensors")

    # (1) 训练形态
    m = ft.build_model(ft.build_cfg(32), freeze_vlm=False)
    missing, unexpected = m.load_state_dict(delta, strict=False)
    assert not unexpected
    m.to(dtype).to(device)

    # 逐层检验：LoRALinear(x)（未合并）vs x @ 合并权重
    from src.model.lora import LoRALinear
    worst_rel, worst_eff, n = 0.0, float("inf"), 0
    with torch.no_grad():
        for name, mod in m.named_modules():
            if not isinstance(mod, LoRALinear):
                continue
            x = torch.randn(4, mod.in_features, device=device, dtype=dtype)
            y_train = mod(x)
            W = merged[name + ".weight"].to(device, dtype)
            b = merged.get(name + ".bias")
            y_eval = torch.nn.functional.linear(x, W, None if b is None else b.to(device, dtype))
            y_base = torch.nn.functional.linear(x, base_sd[name + ".weight"].to(device, dtype),
                                                None if b is None else b.to(device, dtype))
            err = (y_train - y_eval).norm() / y_train.norm()
            eff = (y_train - y_base).norm() / y_train.norm()  # LoRA 带来的变化有多大
            worst_rel, worst_eff, n = max(worst_rel, err.item()), min(worst_eff, eff.item()), n + 1
    print(f"逐层检验 {n} 层：|训练-合并|/|训练| 最大 {worst_rel:.2e}；LoRA 造成的变化 |训练-Base|/|训练| 最小 {worst_eff:.2e}")

    res["train_form(LoRA未合并)"] = [loss_on(m, inputs_for(m), s) for s in (0, 1, 2)]
    del m; torch.cuda.empty_cache()

    # (2) 评测形态：evaluate.py 的加载路径（load_with_delta + eval()，LoRA 不合并）  (3) Base
    from ft_ckpt import load_with_delta, lora_cfg
    m = PiZero(lora_cfg(OmegaConf.load("config/eval/bridge.yaml"), 32), use_ddp=False)
    load_with_delta(m, base_sd, delta)
    m.to(dtype).to(device).eval()
    assert not any(getattr(x, "merged", False) for x in m.modules()), "eval() 后 LoRA 被合并了"
    res["eval_form(不合并)"] = [loss_on(m, inputs_for(m), s) for s in (0, 1, 2)]
    del m; torch.cuda.empty_cache()
    m = PiZero(eval_cfg, use_ddp=False)
    m.load_state_dict(base_sd, strict=True)
    m.to(dtype).to(device).eval()
    res["base"] = [loss_on(m, inputs_for(m), s) for s in (0, 1, 2)]
    del m; torch.cuda.empty_cache()

    for k, v in res.items():
        print(f"{k:24s}", " ".join(f"{x:.5f}" for x in v))
    a, b, c = (torch.tensor(v) for v in res.values())
    print(f"|训练形态-评测形态| 最大 {float((a - b).abs().max()):.5f}；|训练形态-Base| 最大 {float((a - c).abs().max()):.5f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--delta", required=True)
    p.add_argument("--perturb", type=float, default=0.0)
    p.add_argument("--fp32", action="store_true", help="全程 fp32，排除 bf16 舍入，只检验合并公式")
    main(p.parse_args())
