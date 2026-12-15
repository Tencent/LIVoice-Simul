<div align="center">

[English](README.md) | [简体中文](README_ZH.md)

<img src="assets/livoice-logo.png" alt="LIVoice" width="280" />

<h1>LIVoice-Simul</h1>

<p><strong>边听 · 边译 · 边说</strong></p>
<p>端到端语音到语音同声传译 · Simultaneous Speech-to-Speech Translation</p>

<p>
  <a href="https://huggingface.co/tencent/LIVoice-Simul-4B"><img src="https://img.shields.io/badge/Hugging%20Face-LIVoice--Simul--4B-FFD21E?style=flat-square&amp;logo=huggingface&amp;logoColor=white" alt="Hugging Face: LIVoice-Simul-4B" /></a>
  <a href="https://github.com/Tencent/LIVoice-Simul"><img src="https://img.shields.io/badge/GitHub-LIVoice--Simul-181717?style=flat-square&amp;logo=github&amp;logoColor=white" alt="GitHub: LIVoice-Simul" /></a>
  <img src="https://img.shields.io/badge/Languages-中英日韩_10_方向-16A34A?style=flat-square" alt="中英日韩四语十方向" />
  <img src="https://img.shields.io/badge/Streaming-1920_ms-0891B2?style=flat-square" alt="1920 ms default streaming step" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-475569?style=flat-square" alt="Apache License 2.0" /></a>
</p>

<p align="center">
  <a href="#quick-start"><strong>开始使用</strong></a> ·
  <a href="#demo">观看 Demo</a> ·
  <a href="#architecture">模型架构</a> ·
  <a href="#quick-start">快速开始</a> ·
  <a href="#inference">推理指南</a> ·
  <a href="#live-deployment">实时部署</a> ·
  <a href="#languages">支持语言</a> ·
  <a href="#evaluation">评测结果</a> ·
  <a href="#license">许可证</a>
</p>

</div>

<a id="demo"></a>

<table align="center" width="100%">
  <tr>
    <td align="center" width="33%">
      <video src="https://github.com/user-attachments/assets/f65c7a83-651d-49b4-a30d-f8b10061c53b" width="100%" controls></video>
      <sub><b>演讲 · 中文→英文</b> · <a href="assets/videos/speech-zh-en.mp4">观看 1080p</a></sub>
    </td>
    <td align="center" width="33%">
      <video src="https://github.com/user-attachments/assets/be42680b-cac0-4621-a9a9-2010a2793d7b" width="100%" controls></video>
      <sub><b>演讲 · 中文→日文</b> · <a href="assets/videos/speech-zh-ja.mp4">观看 1080p</a></sub>
    </td>
    <td align="center" width="33%">
      <video src="https://github.com/user-attachments/assets/1d0324f6-6d95-468e-9b04-bb165b4dcdca" width="100%" controls></video>
      <sub><b>演讲 · 中文→韩文</b> · <a href="assets/videos/speech-zh-ko.mp4">观看 1080p</a></sub>
    </td>
  </tr>
</table>

以上三段演示视频覆盖中文→英文、中文→日文、中文→韩文三个方向，取自演讲场景。

## 项目亮点

**LIVoice-Simul** 面向跨语言实时语音交流场景，旨在让不同语言的用户实现自然、低延迟的语音交流。项目实现了**4B 多语言端到端语音同传**：覆盖**中、英、日、韩四种语言、十个翻译方向**，并围绕翻译质量、延迟、译音流畅度和原声保留做了联合优化。

在技术上，项目将**流式音频编码器（Voxtral）、Thinker、Talker 与 CosyVoice3 声码器**连接成一条端到端的流式同传链路。模型按音频块接收输入，自主决策「等待 / 翻译」，逐步输出目标语言文本与语音；理解端 Thinker 采用 **Qwen3.5-4B**，语音生成端 Talker 采用 **0.6B 架构规格**。

| 流式决策 | 文本与语音双输出 | 源说话人音色迁移 | 四语十方向 |
| :--- | :--- | :--- | :--- |
| 默认以 **1920 ms** 步进输入（可读写阈值调节质量/延迟取舍），边听边决定何时翻译 | 同步生成译文与 **24 kHz** 译音，并记录逐步事件 | 在线提取 speaker embedding，为译音提供源音色条件 | 中↔英/日/韩、英↔日/韩，覆盖 5 组语言对 / 10 个翻译方向 |

> **范围说明**：本仓库提供音频文件的流式推理代码、实时 WebSocket 服务、Docker 部署与演示素材，模型权重需单独准备（见下文「快速开始」）。"4B" 指 Thinker 基座规模，不代表完整系统参数量；1920ms 是输入步长，不是端到端延迟。

<a id="architecture"></a>

## 模型架构

<img src="assets/architecture.png" alt="流式 Thinker–Talker 架构：流式音频编码器、Thinker、Dual-Path Gating Bridge、Talker，以及以参考语音为条件的因果声学后端" width="840" />

LIVoice-Simul-4B 的流式 Thinker–Talker 架构：流式音频编码器、Thinker、Dual-Path Gating Bridge、自回归 Talker，以及以参考语音为条件的因果声学后端。

<a id="quick-start"></a>

## 快速开始

### 1. 安装环境

使用 **Python 3.11**，先按照本机 CUDA 环境安装匹配的 [PyTorch / torchaudio](https://pytorch.org/)（两者必须配套、且先于其余依赖安装，原因见 [`requirements.txt`](requirements.txt) 顶部注释）。推理默认使用 `cuda:0` 与 `bfloat16`。

以下示例使用与 Docker 镜像一致的 CUDA 12.8 和 PyTorch 2.9.1。在**本仓库根目录**执行。

```bash
python -m pip install torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'torch==2.9.1+cu128' 'torchaudio==2.9.1+cu128' -r requirements.txt
```

### 2. 准备同传权重

同传权重**不随本仓库分发**，请自行从 Hugging Face 下载：

**下载地址：<https://huggingface.co/tencent/LIVoice-Simul-4B>**

下载整个仓库（**一个已合并好的自包含权重目录**，约 14 GB）并放到本地，下文以 `checkpoints/streaming_si_4b/merged/` 为例。Thinker（Qwen3.5-4B）、Talker、Voxtral 音频塔与声码器（Flow/HiFT）权重均已打包在这一个目录下，推理时只需 `--model_dir checkpoints/streaming_si_4b/merged`，不需要再单独下载或合并任何组件。

权重目录中应包含以下文件（前两组缺失时无法加载）：

- `config.json`、`voxtral_processor_config.json`、`model.safetensors.index.json` 及其引用的全部权重分片
- `speech_decoder/flow.pt`、`speech_decoder/hift.pt`，以及声码器配置 yaml（默认 `speech_decoder/cosyvoice3.yaml`）
- `speech_decoder/campplus.onnx`、`speech_decoder/speech_tokenizer_v3.onnx`：源声纹与声学提示所需

> 请只使用来源可信的权重目录：`--model_dir` 指向的目录会被当作输入读取，其中声码器的 yaml 与权重在加载前会经过白名单检查，但主权重文件（safetensors）的内容是否可信仍取决于来源。
>
> **推理前必查**：同传权重不随代码仓库分发，请确认权重目录已下载完整并能成功加载。

<a id="inference"></a>

## 推理指南

### 离线整句推理（分块 + 写阈值 + 十方向）

`scripts/infer_offline.py` 以训练时的分块配置做**离线整句推理**：整段音频按 `--chunk_ms` 逐块喂入，逐步产生 WAIT / WRITE 决策，译文与语音在整句末尾一次合成。`--write_threshold` 控制决策从 argmax 改为概率阈值，用于调整延迟与质量的取舍。

```bash
python scripts/infer_offline.py \
    --model_dir checkpoints/streaming_si_4b/merged \
    --audio source.wav --tgt_lang ja --out_dir out --chunk_ms 1920 --write_threshold 0.2
```

> 需要麦克风 / WebSocket 的实时推流推理请用[实时部署](#live-deployment)，本脚本不提供持续会话与长流处理。

`--model_dir` 指向下载得到的合并后自包含目录即可：Thinker/Talker/Voxtral 音频塔/LoRA 微调权重已全部折叠进这一个目录的权重，声码器权重也已打包在其 `speech_decoder/` 子目录下自动发现，Flow/HiFT 的 Python 类定义代码默认用仓库自带的 `model/third_party` vendor 子集。

**默认参数**：默认 `--chunk_ms 1920`（支持 640ms/1280ms/1920ms/2560ms）；`--write_threshold` 中英互译不设 WRITE 阈值、其余语言对为 0.2（留空则退化为 argmax 决策）。

目标语言代码：`zh`（中文）、`en`（英文）、`ja`（日文）、`ko`（韩文）。

<a id="live-deployment"></a>

### 实时部署与 WebSocket API

单张支持 BF16 的 NVIDIA GPU 使用 `LIVoice-Simul-4B` 合并权重提供一路实时同传，模型按 1920 ms 分块，中英互译不设 WRITE 阈值、其余为 0.2，启动时默认在 `/healthz` 就绪前预热 CUDA Graph。

#### 启动

在仓库根目录运行。直接用 Python 时，先按[快速开始](#quick-start)安装推理依赖并准备权重。

```bash
python -m pip install -r deploy/requirements-live.txt
python -m inference.realtime_server --model-dir checkpoints/streaming_si_4b/merged
```

也可通过 Docker Compose 启动，并用 `/healthz` 检查就绪状态。

```bash
docker compose -f deploy/compose.yaml up --build -d --wait
curl -fsS http://127.0.0.1:8000/healthz
```

Compose 默认绑定本机，`LIVOICE_MODEL_DIR` 指定权重目录的绝对路径，`LIVOICE_PORT` 设置宿主机端口。

#### 推理示例

客户端只需安装 `deploy/requirements-live.txt` 中的依赖，按 100 ms 一包、1× 速度发送 WAV 并保存 24 kHz 译音。

```bash
ffmpeg -i source.wav -ar 16000 -ac 1 -c:a pcm_s16le input-16k.wav
python -m inference.realtime_client \
    --url ws://127.0.0.1:8000/ws/live --direction zh2en \
    --audio input-16k.wav --output translation.wav
```

麦克风等客户端连接 `/ws/live`，也可沿用 `/ws/test/live` 和状态接口 `/api/test/status`。二进制帧的首字节标识消息类型。

| 方向 | 首字节 | 内容 |
| :--- | :--- | :--- |
| 客户端 → 服务端 | `0x00` | 首帧为 UTF-8 JSON 配置，如 `{"direction":"zh2en"}` |
| 客户端 → 服务端 | `0x01` | 16 kHz 单声道小端 PCM16，100 ms 对应 3200 字节音频 |
| 客户端 → 服务端 | `0x03` | 结束输入，仅发送此字节 |
| 服务端 → 客户端 | `0x00` | UTF-8 JSON 事件。收到 `ready` 后发音频，`text` 返回累计译文，`limit` 通知到限，`done.final` 返回最终结果，`error` 返回错误 |
| 服务端 → 客户端 | `0x01` | 24 kHz 单声道小端 PCM16 译音 |

<details>
<summary>高级参数、音色 ONNX 补齐与反向代理</summary>

停顿时请继续发送静音 PCM。重置不会断开连接或强制补译句尾，累计字幕保留，再次开口的译音淡入 10 ms。结束发言时可直接发 `0x03` 收尾。

| 参数 | 用途 |
| :--- | :--- |
| `--no-warmup` | 将 CUDA Graph 捕获延后到首条会话 |
| `--idle-timeout` | 默认 60 秒。一直未收到音频或结束包时返回 `idle_timeout` 并释放槽位 |
| `--max-session-sec` | 会话墙钟时长上限，默认未设置。到限时发送 `limit`（`max_duration_reached`）并收尾，客户端停发音频并等待 `done` |
| `--allow-origin` | 浏览器默认需同源。可重复添加完整来源，如 `http://localhost:5173` |
| `--trusted-proxy` | 信任直连代理的 IP 或 CIDR，可重复指定 |
| `--no-speaker` | 关闭源声纹迁移（合并权重缺少 `campplus.onnx` 时使用） |
| `--no-source-prompt` | 关闭源声学提示（合并权重缺少 `speech_tokenizer_v3.onnx` 时使用） |

默认启用源声纹和声学提示。若合并权重缺少相应 ONNX，请自行从官方 Fun-CosyVoice3-0.5B-2512（<https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512>）下载 `campplus.onnx`、`speech_tokenizer_v3.onnx`，放到权重目录的 `speech_decoder/` 下。

从底座和 LoRA 自行导出时，用与训练匹配的 Transformers 和 PEFT 版本完成合并后再挂载。容器从安装包离线加载 Silero VAD。

Docker 部署需要 NVIDIA 驱动、NVIDIA Container Toolkit 和 Docker Compose v2。权重以只读方式挂载，UID `10001` 须能进入目录并读取分片。

通过 HTTPS 提供 `wss://` 时，反向代理须转发 WebSocket Upgrade、保留对外的 `Host`，并将 `X-Forwarded-Proto` 覆盖为客户端使用的协议。对外访问控制可在代理配置。

</details>


<a id="languages"></a>

## 支持语言方向

本项目覆盖 **中文、英语、日语、韩语四种语言、5 组语言对、10 个翻译方向**：

| 语言对 | 方向 |
| :--- | :--- |
| 中文 ↔ 英文 | 中文 → 英文，英文 → 中文 |
| 中文 ↔ 日文 | 中文 → 日文，日文 → 中文 |
| 中文 ↔ 韩文 | 中文 → 韩文，韩文 → 中文 |
| 英文 ↔ 日文 | 英文 → 日文，日文 → 英文 |
| 英文 ↔ 韩文 | 英文 → 韩文，韩文 → 英文 |

<a id="evaluation"></a>

## 评测结果

**4B** 在 FLEURS 的中、英、日、韩十个方向上评测。对比系统为 **Qwen3.8-LiveTranslate**（`qwen3.8-livetranslate-flash-realtime`）、**GPT-Realtime-Translate**（OpenAI `gpt-realtime-translate`）与 **Seed LiveInterpret 2.0**（豆包同传2.0，经火山引擎同声传译 API 调用），均为同类流式语音翻译系统。

> 各对比系统的评测日期为 2026-11-03。

### FLEURS 十方向汇总

<img src="assets/eval/fig1-fleurs-overview.png" alt="FLEURS 十方向汇总：ASR-BLEU、ASR-COMET、中位首包延迟，以及按目标语言平均的 GAP" width="840" />

FLEURS 汇总结果。(a)–(f) 为平均质量分数与中位首包延迟，其中 (a)–(c) 只统计中英两个方向，(d)–(f) 为其余八个方向；(g)–(j) 为 FluentS2STBench 中 FLEURS 部分按目标语言平均的 GAP（秒 / 100 字，越低越好）。Seed LiveInterpret 2.0 只覆盖中英，其两个方向的 GAP（en→zh 2.4967、zh→en 0.7761）不计入分组平均。

中英两个方向上，4B 的首包延迟早于 Qwen3.8-LiveTranslate 与 Seed LiveInterpret 2.0（4.369 s），ASR-BLEU 与 ASR-COMET 低于三者中最高的系统。其余八个方向上，4B 的首包延迟最低（4.808 s），ASR-BLEU 与 ASR-COMET 高于 GPT-Realtime-Translate、低于 Qwen3.8-LiveTranslate。GAP 方面，Qwen3.8-LiveTranslate 在中文、英文、日文目标上更低，4B 在韩文目标上最低（1.464）。

### FLEURS 逐方向

<img src="assets/eval/fig4-fleurs-by-direction.png" alt="FLEURS 逐方向气泡图：横轴中位首包延迟，纵轴 ASR-COMET，气泡面积为 GAP" width="840" />

FLEURS 逐方向结果。每个子图对应一个翻译方向：气泡越靠左，中位首包延迟越低；越靠上，ASR-COMET 越高；气泡面积与 GAP 成正比，越小表示超限停顿越少。所有子图使用相同的坐标范围。Seed LiveInterpret 2.0 只覆盖中英。

4B 在全部十个方向上的首包延迟都早于 ASR-COMET 最高的 Qwen3.8-LiveTranslate。与 GPT-Realtime-Translate 相比，4B 在十个方向上的 ASR-COMET 更高、GAP 更低，并在其中七个方向上首包更早。

## 代码组织

模型代码集中在 `model/`，按「与同传任务无关的基础设施」和「同传模型本体」划分；分块流式推理、长流会话等运行时逻辑都在 `inference/` 下按能力拆成独立文件：

| 文件 | 内容 |
| :--- | :--- |
| `model/base_model.py` | `OmniSIConfig`（全部超参）、`VoxtralAudioBackend` 与增量 mel 前端、流式特殊 token（`<\|wait\|>` / `<\|W\|>` / `<\|chunk\|>` 等）的注册与反解、音频特征注入 |
| `model/model_si.py` | `SITalker`（Qwen3 风格 speech token 解码器，支持 CUDA Graph 定长解码）、`SI`（Thinker + 桥接 + Talker）、Flow/HiFT 流式声码 |
| `model/modeling_streaming_si.py` | `StreamingSIForConditionalGeneration`：HF `PreTrainedModel` 风格的顶层包装，按 `thinker_arch` 自动分发到 `qwen3` / `qwen3_5` |


## 相关项目

本项目基于 [Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B)、[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)、[Voxtral](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) 与 [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) 构建。各基座模型、模型权重与演示素材的使用请遵循其各自的许可与授权要求，逐项明细见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。

<a id="license"></a>

## 许可证

本仓库的**原创代码与文档**以 [Apache License 2.0](LICENSE) 授权，可使用、修改与再分发（含商用），并附带专利授权条款。按 [`LICENSE`](LICENSE) 的声明，**LIVoice-Simul 不得在欧盟境内使用**；这一限制同样适用于下表中归属 LIVoice-Simul 的各项。

有几类资源的授权相互独立，需要分别确认：

| 范围 | 授权情况 |
| :--- | :--- |
| 本仓库原创代码与文档 | Apache-2.0，见 [`LICENSE`](LICENSE)；受其中不得在欧盟境内使用的限制 |
| `model/third_party/` 下的 vendored 代码 | 沿用上游许可（CosyVoice 为 Apache-2.0，Matcha-TTS 为 MIT），许可证全文随目录附上，见 [`model/third_party/NOTICE.md`](model/third_party/NOTICE.md) |
| LIVoice-Simul 同传模型权重 | 按 [`LICENSE`](LICENSE) 的定义，LIVoice-Simul 的参数与权重与代码同属 Apache-2.0 授权范围，同样不得在欧盟境内使用；权重**不随本仓库分发**，将发布于 Hugging Face Hub |
| 基座模型（Qwen3 / Qwen3.5 / Voxtral / CosyVoice 权重） | 各自独立许可，以官方模型卡为准 |

完整清单与逐项链接见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。若计划用于商业产品或对外服务，请先确认上述每一环的授权范围。

## 致谢

本项目站在若干优秀开源工作的肩膀上：

- [Qwen](https://github.com/QwenLM/Qwen3) 提供的 Thinker / Talker 基座模型与文本主干实现；
- [Mistral AI](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) 提供的 Voxtral 实时音频编码器；
- [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) 与 [Matcha-TTS](https://github.com/shivammehta25/Matcha-TTS) 提供的 Flow Matching / HiFT 声码器实现；
- [transformers](https://github.com/huggingface/transformers)、[PyTorch](https://pytorch.org/)、[silero-vad](https://github.com/snakers4/silero-vad) 等基础设施项目。

同时感谢参与本项目的同学在算法研发、模型训练、数据与分布式训练基础设施方面的工作。

## 贡献者

LIVoice-Simul 由以下贡献者完成：

Hao Guo, Wenqiang Liu, Zeyang Song, Haoming Li, Yangjing Zhou, Zihan Li, Zezhong Jin, Zaitian Wang, Jin Li, Aokai Hao, Junyao Yang, Zhaoyu Wang, Boyu Di, Zegao Yu, Xinyu Yang, Songqing Yang, Xiaoping Lei, Yuchen Song, Yucheng Huang, Junxuan Huang, Haiman Situ, Hao Fu, Liang Wang, Ruidong Wang, Zeng Zhao

## 引用 LIVoice-Simul-4B

如果 LIVoice-Simul-4B 对你的研究或工作有帮助，请引用：

技术报告：[LIVoice-Simul Technical Report](docs/LIVoice-Simul_Technical_Report.pdf)（PDF，英文）。

```bibtex
@misc{LIVoice-Simul,
  title  = {LIVoice-Simul Technical Report: 0.6B and 4B End-to-End Streaming Speech-to-Speech Simultaneous Translation Models},
  author = {Hao Guo and Wenqiang Liu and Zeyang Song and Haoming Li and Yangjing Zhou and Zihan Li and Zezhong Jin and Zaitian Wang and Jin Li and Aokai Hao and Junyao Yang and Zhaoyu Wang and Boyu Di and Zegao Yu and Xinyu Yang and Songqing Yang and Xiaoping Lei and Yuchen Song and Yucheng Huang and Junxuan Huang and Haiman Situ and Hao Fu and Liang Wang and Ruidong Wang and Zeng Zhao},
  year   = {2026},
  month  = {dec},
  url    = {https://github.com/Tencent/LIVoice-Simul/blob/main/docs/LIVoice-Simul_Technical_Report.pdf}
}
```

---

<p align="center">
  <strong>LIVoice-Simul · 边听边译，让交流更自然。</strong><br />
  <a href="#quick-start">开始使用</a> · <a href="#demo">观看 Demo</a>
</p>
