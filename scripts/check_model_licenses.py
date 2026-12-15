#!/usr/bin/env python3
"""核对外部模型权重的许可证声明，避免文档里的许可信息与上游实际声明脱节。

THIRD_PARTY_LICENSES.md 里"运行时依赖"的许可证是**外部事实**：上游随时可能
改模型卡的 license 字段。把它写成一句手打的"Apache-2.0"只能保证写的时候是对的，
之后悄悄过期也没人发现。所以这里把这份清单变成唯一的机器可读来源：

    SPECS                     声明值（本仓库的立场）
      ├── 与 THIRD_PARTY_LICENSES.md 比对   —— 离线，进常规测试
      └── 与上游模型卡实际声明比对          —— 需要网络，进发布前检查

用法：
    python scripts/check_model_licenses.py            # 查上游 + 查文档
    python scripts/check_model_licenses.py --offline  # 只查文档一致性
    python scripts/check_model_licenses.py --json     # 机器可读输出

退出码：0 全部一致；1 存在不一致；2 无法完成核对（网络/依赖/上游缺声明）。

注意：本脚本只核对"上游声明了什么"，不判断该许可是否满足商用需求——那是法务
判断，不是脚本能给的结论。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC_PATH = REPO_ROOT / 'THIRD_PARTY_LICENSES.md'

# 运行时需要、但不随本仓库分发的外部权重。
# kind: 'hf'     —— 可从 Hugging Face 模型卡的 card_data.license 自动核对
#       'manual' —— 上游只在 ModelScope/官网声明，需人工附证据链接
SPECS = [
    {
        'name': 'Qwen3-0.6B',
        'doc_name': 'Qwen3-0.6B',
        'kind': 'hf',
        'repo_id': 'Qwen/Qwen3-0.6B',
        'url': 'https://huggingface.co/Qwen/Qwen3-0.6B',
        'license': 'apache-2.0',
        'role': 'Talker 结构基座',
    },
    {
        'name': 'Qwen3.5-4B',
        'doc_name': 'Qwen3.5-4B',
        'kind': 'hf',
        'repo_id': 'Qwen/Qwen3.5-4B',
        'url': 'https://huggingface.co/Qwen/Qwen3.5-4B',
        'license': 'apache-2.0',
        'role': 'Thinker 基座',
    },
    {
        'name': 'Voxtral-Mini-4B-Realtime-2602',
        'doc_name': 'Voxtral-Mini-4B-Realtime-2602',
        'kind': 'hf',
        'repo_id': 'mistralai/Voxtral-Mini-4B-Realtime-2602',
        'url': 'https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602',
        'license': 'apache-2.0',
        'role': '流式音频编码器',
    },
    {
        'name': 'Fun-CosyVoice3-0.5B-2512',
        'doc_name': 'Fun-CosyVoice3-0.5B',
        'kind': 'hf',
        'repo_id': 'FunAudioLLM/Fun-CosyVoice3-0.5B-2512',
        'url': 'https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512',
        'license': 'apache-2.0',
        'role': 'Flow / HiFT 声码器权重',
    },
    {
        'name': 'campplus.onnx',
        'doc_name': 'campplus.onnx',
        'kind': 'manual',
        'repo_id': None,
        'url': 'https://www.modelscope.cn/models/iic/speech_campplus_sv_zh-cn_16k-common',
        'license': 'apache-2.0',
        'role': '说话人 embedding',
    },
]

# 上游模型卡上的 license 写法不统一，归一到 SPDX 短标识再比较。
_LICENSE_ALIASES = {
    'apache-2': 'apache-2.0',
    'apache-2.0': 'apache-2.0',
    'apache-license-2.0': 'apache-2.0',
    'apache-license-2.0-license': 'apache-2.0',
    'apache2.0': 'apache-2.0',
    'mit': 'mit',
    'bsd-3-clause': 'bsd-3-clause',
    'other': 'other',
}


def normalize_license(raw: object) -> str:
    """把模型卡里的 license 字段归一成 SPDX 短标识。

    模型卡可能是字符串，也可能是列表（多许可）；列表按 "a 或 b" 语义取第一个，
    因为对本仓库关心的问题（能否分发/商用）而言宽松许可任一成立即可。
    """
    if raw is None:
        return ''
    if isinstance(raw, (list, tuple)):
        raw = raw[0] if raw else None
    if raw is None:
        return ''
    text = str(raw).strip().lower().replace('_', '-')
    text = re.sub(r'\s+', '-', text)
    return _LICENSE_ALIASES.get(text, text)


def fetch_upstream_license(spec: dict) -> tuple[str, str]:
    """返回 (license, 说明)。license 为空表示无法从上游读到。"""
    try:
        from huggingface_hub import HfApi
    except ImportError:
        return '', '未安装 huggingface_hub'
    try:
        info = HfApi().model_info(spec['repo_id'])
    except (OSError, ValueError, KeyError, RuntimeError) as exc:  # 网络、仓库改名/非法、gated 权限等
        return '', f'查询失败: {type(exc).__name__}: {exc}'
    card = getattr(info, 'card_data', None)
    # card_data 可能是 dict 或 dataclass，两种都取一遍
    license_raw = None
    if isinstance(card, dict):
        license_raw = card.get('license')
    elif card is not None:
        license_raw = getattr(card, 'license', None)
    if license_raw is None:
        return '', '模型卡未声明 license 字段'
    return normalize_license(license_raw), 'ok'


def check_docs(doc_text: str) -> list[str]:
    """文档里每个组件必须出现，且同一行里有它声明的那条许可证。"""
    problems = []
    lines = doc_text.splitlines()
    for spec in SPECS:
        expected = spec['license']
        # 只认表格行，避免在散文里偶然命中
        rows = [ln for ln in lines if ln.lstrip().startswith('|') and spec['doc_name'] in ln]
        if not rows:
            problems.append(f"文档缺少组件行: {spec['doc_name']}")
            continue
        if not any(expected in ln.lower() for ln in rows):
            problems.append(
                f"文档中 {spec['doc_name']} 一行未标注 {expected}；实际行: {rows[0].strip()[:120]}"
            )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='核对运行时模型的许可证声明')
    parser.add_argument('--offline', action='store_true', help='跳过上游查询，只查文档一致性')
    parser.add_argument('--json', action='store_true', help='以 JSON 输出结果')
    args = parser.parse_args(argv)

    doc_text = DOC_PATH.read_text(encoding='utf-8')
    doc_problems = check_docs(doc_text)

    results = []
    upstream_failures = 0
    for spec in SPECS:
        entry = {
            'name': spec['name'],
            'declared': spec['license'],
            'role': spec['role'],
            'url': spec['url'],
        }
        if args.offline:
            entry.update(observed=None, status='skipped')
        elif spec['kind'] == 'manual':
            entry.update(observed=spec['license'], status='manual', note='需人工按 url 复核')
        else:
            observed, note = fetch_upstream_license(spec)
            entry['observed'] = observed or None
            entry['note'] = note
            if not observed:
                entry['status'] = 'unknown'
                upstream_failures += 1
            elif observed != spec['license']:
                entry['status'] = 'mismatch'
            else:
                entry['status'] = 'ok'
        results.append(entry)

    mismatches = [r for r in results if r['status'] == 'mismatch']

    if args.json:
        print(json.dumps({'models': results, 'doc_problems': doc_problems}, ensure_ascii=False, indent=2))
    else:
        width = max(len(r['name']) for r in results)
        for r in results:
            observed = r['observed'] if r['observed'] else '—'
            print(f"{r['name']:<{width}}  声明 {r['declared']:<12} 上游 {observed:<12} {r['status']}")
            if r.get('note') and r['status'] not in ('ok', 'skipped'):
                print(f"{'':<{width}}  └ {r['note']}")
        if doc_problems:
            print('\n文档不一致:')
            for p in doc_problems:
                print(f'  - {p}')

    if mismatches or doc_problems:
        return 1
    if upstream_failures:
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
