#!/bin/bash
# 有卡模式开机后第一件事：逐项检查 GPU / 内存 / Vulkan / PyTorch / SAPIEN 渲染。
# 用法：conda activate pizero && bash /root/autodl-tmp/vla/mlpj/scripts/gpu_check.sh
source /root/autodl-tmp/vla/env.sh
HERE=$(cd "$(dirname "$0")" && pwd)

echo "== 1. 显卡"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || { echo "!! 看不到显卡：是不是还在无卡模式？"; exit 1; }

echo "== 2. 容器内存限额（加载 11.8GB checkpoint 至少需要 ~14GB）"
awk '{printf "memory.max = %.1f GB\n", $1/1024^3}' /sys/fs/cgroup/memory.max

echo "== 3. Vulkan（VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-未设置}，应指向 EGL 版 ICD）"
vulkaninfo --summary 2>&1 | grep -E "deviceName|driverName" || echo "!! vulkaninfo 没找到 GPU"
vulkaninfo --summary 2>&1 | grep -q llvmpipe && echo "!! 出现 llvmpipe（CPU 软渲染），NVIDIA ICD 没加载成功"

echo "== 4. PyTorch / bitsandbytes"
python -c "import torch; print('cuda:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0))"
python -c "import bitsandbytes as bnb, torch; p = torch.nn.Parameter(torch.zeros(8, device='cuda')); bnb.optim.AdamW8bit([p]); print('bitsandbytes 8-bit optimizer OK')"

echo "== 5. SAPIEN 渲染 + 随机动作视频"
python "$HERE/smoke_random.py" --task widowx_spoon_on_towel --episode_id 0 --steps 20
