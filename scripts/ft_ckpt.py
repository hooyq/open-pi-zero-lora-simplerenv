"""微调 checkpoint 的"增量"格式：只存训练过的参数（VLM 的 LoRA A/B + action expert），约 1.4GB
（action 与 proprio 共享权重，两套键名各存一份）。

评测加载（load_with_delta）：建带 LoRA 的模型 → 加载 Base（strict=False，只缺 lora_）→ 加载增量，
并且**不合并** LoRA（关闭 merge_weights），推理时按 W·x + B·(A·x) 计算，与训练时完全一致。

为什么不合并：Base 权重是 bf16（相对精度约 0.4%），W + B@A 存回 bf16 时 LoRA 的改动会被舍入掉一大块。
verify_delta.py 实测：合并造成的逐层误差 1.6e-3，与 LoRA 本身带来的变化 1.6e-3 同量级（2026-12-08）。
apply_delta 只保留给导出 fp32 合并权重（例如上传 HF）用。
"""
import torch

ACTION_EXPERT_PREFIXES = (
    "action_encoder.", "action_decoder.", "proprio_encoder.",
    "joint_model.mixtures.action.", "joint_model.mixtures.proprio.",  # proprio 与 action 共享权重，两套键名都存
)
LORA_SCALING = 1.0  # src/model/lora.py: LoRALinear 默认 lora_scaling=1.0，get_layer 没有改它


def strip_compile_prefix(sd):
    return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}


def extract_delta(model_state_dict):
    """从训练中的模型（挂了 LoRA、未合并）取出要保存的参数，统一转 CPU bf16。"""
    sd = strip_compile_prefix(model_state_dict)
    return {
        k: v.detach().to("cpu", torch.bfloat16).clone()
        for k, v in sd.items()
        if "lora_" in k or k.startswith(ACTION_EXPERT_PREFIXES)
    }


def apply_delta(base_sd, delta):
    """返回合并后的 state_dict（键名与 Base 相同）。不修改 base_sd 里的张量。"""
    base_sd = strip_compile_prefix(base_sd)
    out = dict(base_sd)
    n_lora = n_full = 0
    for k, v in delta.items():
        if k.endswith(".lora_A"):
            prefix = k[: -len(".lora_A")]
            A = v.float()
            B = delta[prefix + ".lora_B"].float()
            W = base_sd[prefix + ".weight"]
            out[prefix + ".weight"] = (W.float() + (B @ A) * LORA_SCALING).to(W.dtype)
            n_lora += 1
        elif k.endswith(".lora_B"):
            continue
        else:
            assert k in base_sd, f"增量里的 {k} 不在 Base 里"
            out[k] = v.to(base_sd[k].dtype)
            n_full += 1
    return out, n_lora, n_full


def lora_cfg(cfg, r=32):
    """在 eval 配置上打开 LoRA（eval 配置里 vision / projector 缺 LoRA 字段）。原地修改并返回。"""
    lora = {"r": r, "dropout": 0.0}
    cfg.lora, cfg.lora_r, cfg.lora_dropout = True, r, 0.0
    for key in ("vision", "vision_projector"):
        cfg[key].use_lora = True
        cfg[key].use_quantize = False
        cfg[key].config.lora = lora
    return cfg


def load_with_delta(model, base_sd, delta):
    """model 必须是按 lora_cfg 建的。加载 Base + 增量，并禁止 LoRA 在 eval() 时合并进权重。"""
    from src.model.lora import LoRALinear
    missing, unexpected = model.load_state_dict(strip_compile_prefix(base_sd), strict=False)
    assert not unexpected, f"多余的键: {unexpected[:5]}"
    assert all("lora_" in k for k in missing), [k for k in missing if "lora_" not in k][:5]
    missing2, unexpected2 = model.load_state_dict(delta, strict=False)
    assert not unexpected2, f"增量里有模型没有的键: {unexpected2[:5]}"
    lora_keys = {k for k in missing}
    assert lora_keys <= set(delta), f"增量缺 LoRA 键: {list(lora_keys - set(delta))[:5]}"
    n = 0
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            mod.merge_weights = False
            n += 1
    return n
