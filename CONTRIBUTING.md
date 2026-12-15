# 贡献指南

欢迎提交 Issue 与 Pull Request。本仓库主要面向**流式推理**，训练管线不在本仓库范围内。

## 环境准备

```bash
python3.11 -m venv .venv && source .venv/bin/activate
# 先按本机 CUDA 版本装 torch / torchaudio（见 requirements.txt 顶部注释）
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## 提交前自检

```bash
python -m compileall -q model inference data scripts   # 语法检查
python -m pytest tests -q                              # 合规与单元测试（无需 GPU / 权重）
```

涉及推理数值或流式策略的改动，请在 PR 描述里附上对比方式（同一段音频、同一组参数，改动前后的输出或指标）。

## 代码约定

- 运行时逻辑放在 `inference/` 下按职责拆分的模块中；`model/` 下区分基础设施与同传模型本体，保持现有分层。
- 注释保持与现有代码一致的风格，重点说明设计原因与边界条件。
- 不要提交权重、checkpoint、推理输出、本地配置与演示视频（`.gitignore` 已覆盖）。

## 关于 `transformers` 版本

仓库使用 `transformers==5.26.0`（见 `requirements.txt`），依赖 `model/voxtral_compat.py` 与 `model/qwen3_5_compat.py` 两份实现；它们同时兼容 4.57 与 5.x，其中与 transformers 版本相关的差异集中在 `model/base_model.py` 的 `_TRANSFORMERS_MAJOR` 分支附近。若要升级 `transformers`，需先验证这两处数值与上游官方模块逐位对齐，并在 PR 中说明。
