"""生成初始状态划分 configs/splits.json（固定随机种子，可复现）。

每个任务 24 个 episode_id（见 ManiSkill2_real2sim put_on_in_scene.py）：
- spoon:    episode_id // 2 选 12 种 (勺子角位, 毛巾角位) 组合，episode_id % 2 选勺子朝向（0° / 90°）
- eggplant: episode_id // 3 选 8 个茄子位置（±1cm x ±1.5cm 的小网格），episode_id % 3 选朝向（0° / ±45°）
划分：permutation(24) 前 10 个 = test，接着 4 个 = dev，余下 10 个 = train。三组互不重叠。
"""

import json
import os

import numpy as np

TASKS = ["widowx_spoon_on_towel", "widowx_put_eggplant_in_basket"]
SEED = 2026

rng = np.random.RandomState(SEED)
out = {"status": "proposed", "generator": f"np.random.RandomState({SEED}).permutation(24) per task"}
for task in TASKS:
    p = rng.permutation(24).tolist()
    out[task] = {"test": sorted(p[:10]), "dev": sorted(p[10:14]), "train": sorted(p[14:])}

path = os.path.join(os.path.dirname(__file__), "..", "configs", "splits.json")
with open(path, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=2))
