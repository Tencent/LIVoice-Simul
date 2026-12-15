#!/usr/bin/env python3
"""CLI 入口：流式模型的离线整句推理 / 评测。实现见 `inference/infer_offline.py`
（实现放在 inference/ 而不是本文件内，便于其他模块反向导入 `ThinkerRunner` 等符号）。

用法示例（声码器代码默认用仓库自带的 model/third_party vendor 子集，不需要 --cosyvoice_repo）：
    python scripts/infer_offline.py --model_dir <合并后目录> \
        --input_jsonl eval.jsonl --out_dir out
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.infer_offline import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main())
