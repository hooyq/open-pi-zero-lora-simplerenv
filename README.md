# open-pi-zero LoRA 微调 + SimplerEnv WidowX 闭环评测

机器学习课程大作业（B 类：工程实践型）的代码与实验记录。以 open-pi-zero 的 Bridge-Beta checkpoint 为 Base，让它在 SimplerEnv 中自采成功轨迹，对 VLM 挂 LoRA、对 action expert 全量训练得到 Final，再在事先固定的初始状态上做 Base / Final 闭环对比。

## 主要结果

SimplerEnv WidowX Visual Matching，TEST 初始状态各 10 个，env seed 0，模型 seed 0，成功 = 最后一步的 `info["success"]`（[`results.csv`](results.csv)，逐 episode 见 [`episodes.csv`](episodes.csv)）：

| 模型 | 训练模块 | T1 `widowx_spoon_on_towel` | T2 `widowx_put_eggplant_in_basket` | B-SimplerScore |
|---|---|---:|---:|---:|
| Base | 未进行本次微调 | 10/10 | 9/10 | 95.0% |
| Final | VLM LoRA (r=32) + action expert 全量 | 7/10 | 7/10 | 70.0% |

**Final 比 Base 差 25.0 个百分点**（T1 −30，T2 −20；Fisher 精确检验双侧 p = 0.091）。开发集消融和训练摆放上的诊断见 [`docs/05`](docs/05-微调实验设计.md) 第 8 节和 [`docs/06`](docs/06-正式评测.md) 第 5 节。

## 1. 模型与版本

| | |
|---|---|
| Base 模型 | [open-pi-zero](https://github.com/allenzren/open-pi-zero)（π0 的社区复现，**不是** Physical Intelligence 官方权重），commit `c3df7fb` |
| Base checkpoint | `bridge_beta_step19296_2024-12-26_22-30_42.pt`，来自 [HF allenzren/open-pi-zero](https://huggingface.co/allenzren/open-pi-zero)，SHA256 `3bb2287f6a7592eae70fd219ad12befb6edd06c14dd20ae3e9bdac00b9bbd581`；在 BridgeData V2（WidowX）上训练 |
| 仿真 | [allenzren/SimplerEnv](https://github.com/allenzren/SimplerEnv)（官方版本 + proprio 观测）commit `59ad9e1`，子模块 ManiSkill2_real2sim `91d154b` |
| Final checkpoint | **https://huggingface.co/yqhoo/open-pi-zero-bridge-lora-widowx**（`E1B_step2000.pt`，增量格式：只含 LoRA A/B 和 action expert，1.37GB，SHA256 见 [`checkpoint_link.txt`](checkpoint_link.txt)） |
| 硬件 / 软件 | 1 张 RTX 4090 24GB（驱动 595.71），Python 3.10，依赖版本见 [`results/env_pip_freeze.txt`](results/env_pip_freeze.txt) |
| 许可证 | 本仓库代码 MIT；权重由 PaliGemma 派生，受 Gemma Terms of Use 约束 |

## 2. 环境安装

在 AutoDL（Ubuntu，RTX 4090）上测试过。大文件放在 `/root/autodl-tmp`；脚本默认仓库位于 `/root/autodl-tmp/vla/mlpj`。

```bash
# 1) PaliGemma tokenizer 是 gated 模型：先把有访问权限的 HF token 放到 ~/.cache/huggingface/token
# 2) 一键安装：conda 环境 pizero、open-pi-zero、SimplerEnv（固定上面的 commit）、Vulkan EGL ICD、环境变量
bash scripts/setup_server.sh 2>&1 | tee /root/autodl-tmp/setup.log
# 3) 下载 Base checkpoint（11.8GB）到 $VLA_CKPT_DIR，并核对 SHA256
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download allenzren/open-pi-zero bridge_beta_step19296_2024-12-26_22-30_42.pt --local-dir /root/autodl-tmp/ckpt
# 4) 下载 Final 增量
huggingface-cli download yqhoo/open-pi-zero-bridge-lora-widowx E1B_step2000.pt --local-dir /root/autodl-tmp/ckpt/ft/E1B
# 5) 自检：Vulkan 渲染 + 随机动作出视频
bash scripts/gpu_check.sh
```

关键环境变量在 `$VLA_ROOT/env.sh`（由 `setup_server.sh` 生成）：`VLA_ROOT`、`VLA_DATA_DIR`、`VLA_CKPT_DIR`、`TRANSFORMERS_CACHE`、`VK_ICD_FILENAMES`（容器里必须用 EGL 版本的 ICD，见 `scripts/nvidia_icd.json`）。

## 3. 复现步骤

以下命令都在 `scripts/` 目录下运行。

| 步骤 | 命令 | 输出 |
|---|---|---|
| 初始状态划分（已固定，不要重跑） | `python make_splits.py` | `configs/splits.json` |
| Base 在 DEV 上试跑 | `python evaluate.py --split dev --model_name base --model_seeds 0 1 2` | `$VLA_ROOT/eval/base_dev_none/` |
| 自采训练数据 | `python collect.py`（每个 TRAIN id 成功 15 条 / 最多 40 次，模型 seed 从 1000 起） | `$VLA_DATA_DIR/selfcollect_v1/` |
| 轨迹统计 | `python traj_stats.py` | `traj_stats.csv` |
| 训练 Final | `python finetune.py --name E1B --scheme B` | `$VLA_CKPT_DIR/ft/E1B/step{0,500,...,2000}.pt` |
| 校验增量加载 | `python verify_delta.py --delta <ckpt> --perturb 0.002` | 训练形态与评测形态的 loss 应逐位相等 |
| 消融（只在 DEV 上） | `bash run_queue.sh` | E1A / E1C / E3 的训练和 DEV 评测 |
| **正式评测** | `python evaluate.py --split test --formal --model_name base --model_seeds 0`<br>`python evaluate.py --split test --formal --model_name final --model_seeds 0 --delta_path $VLA_CKPT_DIR/ft/E1B/step2000.pt` | `$VLA_ROOT/eval/{base,final}_test_none/` |

`evaluate.py` 要点：每个 episode 开始前重设模型 seed；跑满最大步数（T1 60，T2 120）；记录最后一步 success、中途成功过、首次成功步、最后一步夹爪是否张开、夹爪开合次数；异常记为失败；TEST 组必须加 `--formal`。

**加载 Final 时 LoRA 不合并**：Base 权重是 bf16，把 `W + BA` 合并回 bf16 会舍入掉大部分 LoRA 改动。`ft_ckpt.load_with_delta` 保留 LoRA 支路计算，详见 [`scripts/ft_ckpt.py`](scripts/ft_ckpt.py)。

## 4. 数据与训练摘要

- 数据：Base 在 TRAIN 初始状态上自采，共 349 次尝试，保留 300 条成功轨迹（勺子 150/177，茄子 150/172），失败轨迹不使用。按轨迹划分，280 条训练、20 条验证。每条轨迹截到"首次成功之后第一次张开夹爪 + 5 步"，得到训练样本 10,579 个。记录见 [`results/collect/`](results/collect/)。
- 样本格式：图像 224×224 uint8 + 语言指令 + 7 维 proprio（bound 归一化）+ 4×7 动作 chunk（夹爪二值化），示例见 [`report/figs/sample_fields.txt`](report/figs/sample_fields.txt)。
- 训练：2000 步，batch 32，AdamW8bit，lr 1e-5，bf16，seed 42，约 65 分钟。日志见 [`train_log.csv`](train_log.csv) 和 [`results/ft/`](results/ft/)。
- Final 选择规则（训练前写下）：方案 B 训练满 2000 步的最后一个 checkpoint。

## 5. 仓库结构

```
├── README.md
├── results.csv / episodes.csv / train_log.csv / checkpoint_link.txt   正式结果、逐 episode 记录、Final 训练日志、权重链接
├── configs/splits.json        初始状态清单（每任务 24 个 id → TRAIN 10 / DEV 4 / TEST 10，2026-10-23 固定）
├── scripts/                   数据采集、训练、评测、分析脚本
├── docs/                      实验记录：01 模型选择、02 初始状态划分、04 数据采集、05 微调实验设计（预注册+结果）、06 正式评测
├── results/eval/              每次评测的 episodes.csv 和 run_config.json（TEST、DEV 消融、TRAIN 诊断）
├── results/ft/                各训练变体的 args.json 和 train_log.csv
├── results/collect/           采集记录（attempts.csv、collect_config.json、traj_stats.csv）
├── report/figs/               报告插图
└── videos/                    代表性视频（见下）
```

## 6. 代表性视频

| 文件 | 任务 | 模型 | 结果 |
|---|---|---|---|
| [`videos/T1_spoon_ep14_base_success.mp4`](videos/T1_spoon_ep14_base_success.mp4) | T1，TEST id 14 | Base | 成功（第一次没抓住，重抓成功） |
| [`videos/T1_spoon_ep14_final_fail.mp4`](videos/T1_spoon_ep14_final_fail.mp4) | T1，TEST id 14 | Final | 失败（重抓也没抓稳） |
| [`videos/T2_eggplant_ep12_final_success.mp4`](videos/T2_eggplant_ep12_final_success.mp4) | T2，TEST id 12 | Final | 成功 |
| [`videos/T2_eggplant_ep4_final_fail.mp4`](videos/T2_eggplant_ep4_final_fail.mp4) | T2，TEST id 4 | Final | 失败 |

## 致谢

模型与推理代码来自 [open-pi-zero](https://github.com/allenzren/open-pi-zero)（Allen Z. Ren），仿真环境来自 [SimplerEnv](https://github.com/simpler-env/SimplerEnv)。
