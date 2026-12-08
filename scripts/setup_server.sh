#!/bin/bash
# 新 AutoDL 实例一键配置（2026-10-23 实例被释放后整理）。可重复运行，已完成的步骤会跳过。
# 前提：本地已执行 scp token autodl:.cache/huggingface/token
# 用法：bash setup_server.sh 2>&1 | tee /root/autodl-tmp/setup.log
# 不包含 checkpoint 下载（11.8GB，单独下载，见 README 第 2 节）。
set -eo pipefail   # 不用 -u：conda 的 activate 脚本会引用未定义变量
ROOT=/root/autodl-tmp
VLA=$ROOT/vla
TUNA=https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main

# 坑 2：学术加速访问 GitHub 反而更慢，pip/apt/conda 都用国内镜像，全程不开代理
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
# 坑 7：AutoDL 默认的阿里云 PyPI 镜像在这台机器上只有 ~80KB/s，中科大 ~13MB/s（2026-10-23 实测）
export PIP_INDEX_URL=https://mirrors.ustc.edu.cn/pypi/simple

echo "== 1. conda：初始化，环境和缓存放数据盘"
/root/miniconda3/bin/conda init bash > /dev/null
source /root/miniconda3/etc/profile.d/conda.sh
mkdir -p $ROOT/conda/envs $ROOT/conda/pkgs
conda config --add envs_dirs $ROOT/conda/envs 2> /dev/null
conda config --add pkgs_dirs $ROOT/conda/pkgs 2> /dev/null

echo "== 2. apt：Vulkan loader（坑 3：sapien 需要 libvulkan.so.1）"
apt-get update -qq
apt-get install -y -qq libvulkan1 vulkan-tools > /dev/null

echo "== 3. conda 环境 pizero（坑 1：只用一个频道，避免解析慢）"
if ! conda env list | grep -q "^pizero "; then
    conda create -n pizero python=3.10 -y -q --override-channels -c $TUNA
fi
conda activate pizero

echo "== 4. 代码（固定 commit）"
mkdir -p $VLA && cd $VLA
[ -d open-pi-zero ] || git clone -q https://github.com/allenzren/open-pi-zero
[ -d SimplerEnv ] || git clone -q --recurse-submodules https://github.com/allenzren/SimplerEnv
git -C open-pi-zero checkout -q c3df7fb
git -C SimplerEnv checkout -q 59ad9e1
git -C SimplerEnv submodule update -q --init --recursive
git -C SimplerEnv/ManiSkill2_real2sim checkout -q 91d154b

echo "== 5. pip（坑 4/5：版本钉死，用 constraints 防止被其他包顶掉）"
cat > $VLA/constraints.txt << 'EOF'
numpy==1.26.4
setuptools<81
opencv-python<4.12
EOF
export PIP_CONSTRAINT=$VLA/constraints.txt
pip install -q numpy==1.26.4 "setuptools<81"
pip install -q -e SimplerEnv/ManiSkill2_real2sim -e SimplerEnv -e open-pi-zero
pip check

echo "== 6. 项目环境变量 env.sh"
mkdir -p $VLA/data $VLA/log $ROOT/ckpt $ROOT/hf
cat > $VLA/env.sh << 'EOF'
# 项目环境变量（由 ~/.bashrc 自动 source）。改路径只改这里。
export VLA_ROOT=/root/autodl-tmp/vla
export VLA_DATA_DIR=$VLA_ROOT/data          # 自采训练数据
export VLA_LOG_DIR=$VLA_ROOT/log            # open-pi-zero 的评测/训练输出
export VLA_CKPT_DIR=/root/autodl-tmp/ckpt   # Base / Final checkpoint
export TRANSFORMERS_CACHE=/root/autodl-tmp/hf   # 下面有 paligemma-3b-pt-224（只含 tokenizer/config）
export HF_ENDPOINT=https://hf-mirror.com
export TOKENIZERS_PARALLELISM=false
# 坑 8：系统 ICD 指向 libGLX_nvidia（需要 X11），容器里没有 DISPLAY 会创建失败，
# Vulkan 退回到 CPU 软渲染 llvmpipe → sapien 报 ErrorExtensionNotPresent。改用 EGL 版本的 ICD。
export VK_ICD_FILENAMES=/root/autodl-tmp/vla/mlpj/scripts/nvidia_icd.json
EOF
grep -q "vla/env.sh" ~/.bashrc || echo "[ -f $VLA/env.sh ] && source $VLA/env.sh" >> ~/.bashrc
grep -q "conda activate pizero" ~/.bashrc || echo "conda activate pizero" >> ~/.bashrc

echo "== 7. PaliGemma tokenizer（gated，需要 HF token；不下 11GB 权重）"
D=$ROOT/hf/paligemma-3b-pt-224 && mkdir -p $D
T=$(tr -d '[:space:]' < ~/.cache/huggingface/token)
for f in added_tokens.json config.json generation_config.json preprocessor_config.json \
         special_tokens_map.json tokenizer.json tokenizer.model tokenizer_config.json; do
    [ -s $D/$f ] || curl -sfL --retry 5 --retry-all-errors -H "Authorization: Bearer $T" -o $D/$f \
        https://hf-mirror.com/google/paligemma-3b-pt-224/resolve/main/$f
done

echo "== 8. 自检"
source $VLA/env.sh
cd $VLA/open-pi-zero
python - << 'EOF' 2>&1 | grep -E "^(OK|FAIL|  )"
import os, numpy, cv2, torch, transformers, sapien, simpler_env
from transformers import AutoTokenizer
from src.model.vla.pizero import PiZeroInference
tok = AutoTokenizer.from_pretrained(os.environ["TRANSFORMERS_CACHE"] + "/paligemma-3b-pt-224")
print("OK imports + tokenizer (vocab %d)" % len(tok))
print("  numpy", numpy.__version__, "| opencv", cv2.__version__, "| torch", torch.__version__,
      "| transformers", transformers.__version__, "| sapien", sapien.__version__)
print("  cuda available:", torch.cuda.is_available())
EOF
echo "== setup 完成"
