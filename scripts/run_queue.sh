#!/bin/bash
# 第 5 关任务队列（docs/05 第 3 节）：等 E1B 训练结束 → 依次训练 E1A、E1C、E3 → DEV 评测。
# 训练和评测都要占显存（约 19GB + 7GB > 24GB），只能串行。每一步失败不影响后面的步骤，结果看各自的日志。
# 用法：nohup bash run_queue.sh > $VLA_ROOT/log/queue.log 2>&1 &
source /root/autodl-tmp/vla/env.sh
PY=/root/autodl-tmp/conda/envs/pizero/bin/python
cd /root/autodl-tmp/vla/mlpj/scripts
LOG=$VLA_ROOT/log
CK=$VLA_CKPT_DIR/ft
stamp() { echo "[$(date '+%F %T')] $*"; }

stamp "等待 E1B 训练结束"
while pgrep -f "finetune.py --name E1B" > /dev/null; do sleep 30; done
stamp "E1B 结束：$(tail -1 $LOG/ft_E1B.log)"

# --- DEV 评测：Base（用新版 evaluate.py 重跑，带夹爪列）+ E1B 的步数曲线（E2）---
ev() {  # ev <名字> [delta]
  local name=$1 delta=$2
  stamp "评测 $name"
  $PY evaluate.py --split dev --model_name "$name" ${delta:+--delta_path $delta} --model_seeds 0 1 2 \
      > $LOG/eval_${name}_dev.log 2>&1
  grep -A3 "Summary" $LOG/eval_${name}_dev.log
}
ev base
for s in 500 1000 1500 2000; do ev E1B_step$s $CK/E1B/step$s.pt; done

# --- E1A / E1C / E3 训练，各自训完马上评测最后一步 ---
for v in "E1A --scheme A" "E1C --scheme C" "E3 --scheme B --freeze_vlm"; do
  name=${v%% *}
  stamp "训练 $name"
  $PY finetune.py --name $v --save_every 1000 > $LOG/ft_${name}.log 2>&1
  stamp "$name 结束：$(tail -1 $LOG/ft_${name}.log)"
  ev ${name}_step2000 $CK/$name/step2000.pt
done
stamp "队列完成"
