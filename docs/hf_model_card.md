---
license: gemma
base_model: allenzren/open-pi-zero
tags:
  - robotics
  - vla
  - lora
  - simplerenv
  - widowx
---

# open-pi-zero Bridge-Beta + LoRA (WidowX, self-collected data) — course project checkpoint

This repo holds a **lightweight fine-tuning delta**, not a standalone model. It is the "Final" checkpoint of a
machine-learning course project (type B: fine-tune a public VLA, then evaluate it closed-loop in SimplerEnv).
Code, per-episode results and training logs: https://github.com/hooyq/open-pi-zero-lora-simplerenv

## What it depends on

| | |
|---|---|
| Base model | [open-pi-zero](https://github.com/allenzren/open-pi-zero) (a community re-implementation of π0; **not** the official Physical Intelligence weights), checkpoint `bridge_beta_step19296_2024-12-26_22-30_42.pt` from [`allenzren/open-pi-zero`](https://huggingface.co/allenzren/open-pi-zero), SHA256 `3bb2287f6a7592eae70fd219ad12befb6edd06c14dd20ae3e9bdac00b9bbd581`. Trained by its author on BridgeData V2 (WidowX). |
| Code | open-pi-zero commit `c3df7fb`; SimplerEnv (allenzren fork) `59ad9e1`; ManiSkill2_real2sim `91d154b` |
| This file | `E1B_step2000.pt`, SHA256 `6566f5bd4bccef542d31f83079a18aaca0f18fa4628c80a5ff2e15f9740f4720` |

## What is inside `E1B_step2000.pt`

A `torch.save` dict: `{"delta": {param_name: bf16 tensor}, "step": 2000, "args": {...training args...}, "base": "<base ckpt name>"}`.
`delta` contains only the trained parameters:

- LoRA `lora_A` / `lora_B` (r = 32, scaling 1.0, no dropout) on the VLM: SigLIP vision tower, projector, Gemma layers (except the unused parts of the last layer) — 0.055B params;
- the full action expert (action/proprio mixture, action encoder/decoder, proprio encoder) — 0.315B params, trained fully (not LoRA). The action and proprio mixtures share weights, so the same tensors appear under both key names.

## How to load

Build the model with LoRA enabled, load the Base weights (`strict=False`, only `lora_*` keys missing), then load the delta,
and **keep LoRA unmerged**. Base weights are bf16; merging `W + B@A` back into bf16 rounds away most of the LoRA update
(we measured per-layer merge error 1.6e-3–4.3e-3, the same size as the update itself), so do not call the stock
`LoRALinear.eval()` merge path.

The project repository (https://github.com/hooyq/open-pi-zero-lora-simplerenv) provides this as `scripts/ft_ckpt.py: load_with_delta` and:

```bash
python evaluate.py --split test --formal --model_name final --model_seeds 0 \
    --delta_path E1B_step2000.pt          # Base path defaults to the checkpoint above
```

Evaluation config must keep `time_max_period=10000` and `action_expert_rope_theta=10000` (open-pi-zero `config/eval/bridge.yaml`), bf16, action chunk 4 executed fully.

## Training

- Data: 300 successful trajectories collected by the Base model itself in SimplerEnv on 10 training initial states per task (`widowx_spoon_on_towel`, `widowx_put_eggplant_in_basket`), 15 per state; each trajectory truncated at "first gripper opening after first success + 5 steps"; gripper label binarized. 280 trajectories / 10,579 samples for training, 20 / 749 for validation (split by trajectory).
- 2000 steps, batch 32 (8 × 4 accumulation), AdamW8bit, lr 1e-5 with 100 warmup steps, bf16, seed 42, one RTX 4090 (~65 min). Validation flow-matching loss 0.152 → 0.118.
- Checkpoint rule fixed before training: take the last step (2000).

## Results (SimplerEnv WidowX Visual Matching, success = `info["success"]` at the last step)

Held-out TEST initial states (10 per task, env seed 0, model seed 0), Base vs this checkpoint, separate processes:

| Model | spoon on towel | eggplant in basket |
|---|---|---|
| Base | 10/10 | 9/10 |
| **This checkpoint** | 7/10 | 7/10 |

**This fine-tuned checkpoint is worse than the Base on the held-out states** (14/20 vs 19/20; Fisher exact two-sided p = 0.091).
It is published for reproducibility of the course report, not as an improved policy.

## License

The weights are derived from PaliGemma and are subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
open-pi-zero code is MIT licensed.
