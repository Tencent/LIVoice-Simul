<div align="center">

[English](README.md) | [简体中文](README_ZH.md)

<img src="assets/livoice-logo.png" alt="LIVoice" width="280" />

<h1>LIVoice-Simul</h1>

<p><strong>Listen · Translate · Speak — in real time</strong></p>
<p>End-to-end Simultaneous Speech-to-Speech Translation</p>

<p>
  <a href="https://huggingface.co/tencent/LIVoice-Simul-4B"><img src="https://img.shields.io/badge/Hugging%20Face-LIVoice--Simul--4B-FFD21E?style=flat-square&amp;logo=huggingface&amp;logoColor=white" alt="Hugging Face: LIVoice-Simul-4B" /></a>
  <a href="https://github.com/Tencent/LIVoice-Simul"><img src="https://img.shields.io/badge/GitHub-LIVoice--Simul-181717?style=flat-square&amp;logo=github&amp;logoColor=white" alt="GitHub: LIVoice-Simul" /></a>
  <img src="https://img.shields.io/badge/Languages-zh_en_ja_ko_10_directions-16A34A?style=flat-square" alt="4 languages, 10 translation directions" />
  <img src="https://img.shields.io/badge/Streaming-1920_ms-0891B2?style=flat-square" alt="1920 ms default streaming step" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-475569?style=flat-square" alt="Apache License 2.0" /></a>
</p>

<p align="center">
  <a href="#demo"><strong>Watch Demo</strong></a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#inference">Inference</a> ·
  <a href="#live-deployment">Live deployment</a> ·
  <a href="#languages">Languages</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#license">License</a>
</p>

</div>

<a id="demo"></a>

<table align="center" width="100%">
  <tr>
    <td align="center" width="33%">
      <video src="https://github.com/user-attachments/assets/f65c7a83-651d-49b4-a30d-f8b10061c53b" width="100%" controls></video>
      <sub><b>Speech · ZH → EN</b> · <a href="assets/videos/speech-zh-en.mp4">Watch in 1080p</a></sub>
    </td>
    <td align="center" width="33%">
      <video src="https://github.com/user-attachments/assets/be42680b-cac0-4621-a9a9-2010a2793d7b" width="100%" controls></video>
      <sub><b>Speech · ZH → JA</b> · <a href="assets/videos/speech-zh-ja.mp4">Watch in 1080p</a></sub>
    </td>
    <td align="center" width="33%">
      <video src="https://github.com/user-attachments/assets/1d0324f6-6d95-468e-9b04-bb165b4dcdca" width="100%" controls></video>
      <sub><b>Speech · ZH → KO</b> · <a href="assets/videos/speech-zh-ko.mp4">Watch in 1080p</a></sub>
    </td>
  </tr>
</table>

These three demo videos cover three directions — Chinese→English, Chinese→Japanese, and Chinese→Korean — drawn from public speeches.

## Highlights

**LIVoice-Simul** targets real-time cross-lingual voice communication, aiming to let users of different languages converse naturally with low latency. The project implements **4B multilingual end-to-end simultaneous speech-to-speech translation**: it covers **Chinese, English, Japanese, and Korean — five language pairs and ten translation directions** — and is jointly optimized for translation quality, latency, fluency of the translated speech, and preservation of the original voice.

Technically, the project chains a **streaming audio encoder (Voxtral), a Thinker, a Talker, and the CosyVoice3 vocoder** into a single end-to-end streaming interpretation pipeline. The model consumes input chunk by chunk, autonomously decides when to *wait* or *translate*, and progressively emits target-language text and speech. The Thinker is based on **Qwen3.5-4B**, and the Talker follows a **0.6B architecture**.

| Streaming decision | Text + speech output | Source speaker timbre transfer | 4 languages, 10 directions |
| :--- | :--- | :--- | :--- |
| Ingests input in **1920 ms** steps by default (tunable quality/latency trade-off via the write threshold), deciding when to translate as it listens | Emits translation text and **24 kHz** speech in sync, with step-by-step event traces | Extracts speaker embedding online to condition the translated speech on the source voice | zh↔en/ja/ko, en↔ja/ko — 5 language pairs / 10 translation directions |

> **Scope note**: this repository provides streaming inference for audio files, a live WebSocket server, demo videos, and poster images. Model weights must be prepared separately (see [Quick Start](#quick-start)). "4B" refers to the Thinker backbone size, not the full system parameter count; 1920 ms is the input step size, not end-to-end latency.

<a id="architecture"></a>

## Model Architecture

<img src="assets/architecture.png" alt="Streaming Thinker–Talker architecture: streaming audio encoder, Thinker, Dual-Path Gating Bridge, Talker, and a causal acoustic backend conditioned on reference speech" width="840" />

The streaming Thinker–Talker architecture of LIVoice-Simul-4B: the streaming audio encoder, the Thinker, the Dual-Path Gating Bridge, the autoregressive Talker, and a causal acoustic backend conditioned on reference speech.

<a id="quick-start"></a>

## Quick Start

### 1. Set up the environment

Use **Python 3.11**. First install a matching [PyTorch / torchaudio](https://pytorch.org/) build for your local CUDA environment (the two must be paired, and installed before the remaining dependencies — see the note at the top of [`requirements.txt`](requirements.txt)). Inference uses `cuda:0` and `bfloat16` by default.

Run all commands from the **repository root**:

```bash
# CUDA 12.8, matching the Docker image
python -m pip install torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'torch==2.9.1+cu128' 'torchaudio==2.9.1+cu128' -r requirements.txt
```

### 2. Fetch the interpretation weights

Interpretation weights are **not distributed with this repository**. Download them yourself from Hugging Face:

**Download: <https://huggingface.co/tencent/LIVoice-Simul-4B>**

Download the whole repository (**a single merged, self-contained weight directory**, about 14 GB) and put it somewhere local; the examples below use `checkpoints/streaming_si_4b/merged/`. The Thinker (Qwen3.5-4B), Talker, Voxtral audio tower, and vocoder (Flow/HiFT) weights are all bundled in this one directory, so at inference time you only need `--model_dir checkpoints/streaming_si_4b/merged` — no separate downloads or merging are required.

The weight directory should contain the following files (the first two groups are required to load):

- `config.json`, `voxtral_processor_config.json`, `model.safetensors.index.json`, and every weight shard it references
- `speech_decoder/flow.pt`, `speech_decoder/hift.pt`, and the vocoder configuration yaml (by default `speech_decoder/cosyvoice3.yaml`)
- `speech_decoder/campplus.onnx`, `speech_decoder/speech_tokenizer_v3.onnx`: required for source speaker and acoustic conditioning.

> Only use weight directories from a source you trust: the directory passed to `--model_dir` is read as input. The vocoder yaml and weights are checked against an allow-list before loading, but whether the main weight files (safetensors) are trustworthy still depends on where they came from.
>
> **Check before inference**: interpretation weights are not distributed with this repository. Make sure the weight directory was downloaded completely and loads successfully.

<a id="inference"></a>

## Inference Guide

### Offline sentence-level inference (chunking + write threshold + 10 directions)

`scripts/infer_offline.py` runs **offline sentence-level inference** with the chunking configuration used in training: the whole clip is fed chunk by chunk according to `--chunk_ms`, WAIT / WRITE decisions are made step by step, and the transcript and speech are synthesized once at the end of the sentence. `--write_threshold` switches the decision from argmax to a probability threshold, tuning the latency–quality trade-off.

```bash
python scripts/infer_offline.py \
    --model_dir checkpoints/streaming_si_4b/merged \
    --audio source.wav --tgt_lang ja --out_dir out --chunk_ms 1920 --write_threshold 0.2
```

> For microphone / WebSocket streaming inference use [live deployment](#live-deployment); this script does not provide continuous sessions or long-stream handling.

`--model_dir` simply points to the merged self-contained directory you downloaded: the Thinker/Talker/Voxtral audio tower/LoRA fine-tuning weights are all folded into this one directory, the vocoder weights are packaged under its `speech_decoder/` subdirectory and discovered automatically, and the Flow/HiFT Python class definitions default to the repository's vendored `model/third_party` subset.

**Default parameters**: `--chunk_ms` defaults to 1920 (640ms/1280ms/1920ms/2560ms are supported). The recommended `--write_threshold` is no WRITE threshold for Chinese–English and 0.2 for other pairs (omit it to fall back to argmax decisions).

Target language codes: `zh` (Chinese), `en` (English), `ja` (Japanese), `ko` (Korean).

<a id="live-deployment"></a>

### Live deployment and WebSocket API

The live server uses the merged `LIVoice-Simul-4B` weights for one session on one BF16-capable NVIDIA GPU, with 1920 ms model chunks, no WRITE threshold for Chinese–English and 0.2 for other pairs, and CUDA Graph warmup before `/healthz` reports ready.

#### Start the server

Run from the repository root. For Python, install the inference dependencies and prepare the checkpoint in [Quick Start](#quick-start) first.

```bash
python -m pip install -r deploy/requirements-live.txt
python -m inference.realtime_server --model-dir checkpoints/streaming_si_4b/merged
```

You can also start with Docker Compose and check readiness at `/healthz`.

```bash
docker compose -f deploy/compose.yaml up --build -d --wait
curl -fsS http://127.0.0.1:8000/healthz
```

Compose binds to localhost by default. Set `LIVOICE_MODEL_DIR` to an absolute checkpoint path and `LIVOICE_PORT` to the host port.

#### Live inference example

The client only needs the packages in `deploy/requirements-live.txt`. It sends 100 ms WAV chunks at real-time speed and saves the 24 kHz translation.

```bash
ffmpeg -i source.wav -ar 16000 -ac 1 -c:a pcm_s16le input-16k.wav
python -m inference.realtime_client \
    --url ws://127.0.0.1:8000/ws/live --direction zh2en \
    --audio input-16k.wav --output translation.wav
```

Microphone and other clients connect to `/ws/live`. The existing `/ws/test/live` and `/api/test/status` paths also work. The first byte of each binary frame identifies its payload.

| Direction | First byte | Payload |
| :--- | :--- | :--- |
| Client → server | `0x00` | First frame with UTF-8 JSON config, e.g. `{"direction":"zh2en"}` |
| Client → server | `0x01` | 16 kHz mono little-endian PCM16, 3200 audio bytes per 100 ms |
| Client → server | `0x03` | End of input. Send this byte alone |
| Server → client | `0x00` | UTF-8 JSON event. Send audio after `ready`. `text` is the cumulative translation, `limit` signals the time limit, `done.final` holds the final result, and `error` reports a failure |
| Server → client | `0x01` | 24 kHz mono little-endian PCM16 translation |

<details>
<summary>Advanced options, voice-reference assets, and reverse proxy</summary>

Keep sending silent PCM during pauses. A reset preserves the connection and accumulated subtitles without forcing a final translation. Output fades in over 10 ms when speech resumes. Send `0x03` to finish the session and flush pending speech.

| Option | Purpose |
| :--- | :--- |
| `--no-warmup` | Defer CUDA Graph capture until the first session |
| `--idle-timeout` | Defaults to 60 seconds. With no audio or EOS frame, returns `idle_timeout` and releases the slot |
| `--max-session-sec` | Optional wall-clock limit. At the limit the server sends `limit` (`max_duration_reached`) and finalizes. The client stops sending and waits for `done` |
| `--allow-origin` | Browsers must match the service origin by default. Repeat to allow exact origins such as `http://localhost:5173` |
| `--trusted-proxy` | Trust the IP address or CIDR of the immediate proxy. Repeat for multiple proxies |
| `--no-speaker` | Disable source speaker conditioning (use when the merged weights lack `campplus.onnx`) |
| `--no-source-prompt` | Disable source acoustic prompting (use when the merged weights lack `speech_tokenizer_v3.onnx`) |

Speaker and acoustic conditioning are enabled by default. If either ONNX file is missing, download `campplus.onnx` and `speech_tokenizer_v3.onnx` yourself from the official Fun-CosyVoice3-0.5B-2512 repository (<https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512>) and place them under `speech_decoder/` in the weight directory.

If exporting from a base model and LoRA adapter, merge with the Transformers and PEFT versions used for training before mounting the result. The container loads Silero VAD offline from the installed package.

Docker deployment requires the NVIDIA driver, NVIDIA Container Toolkit, and Docker Compose v2. The checkpoint mount is read-only. UID `10001` must be able to traverse the directory and read the shards.

To expose `wss://` over HTTPS, forward the WebSocket Upgrade, preserve the public `Host`, and overwrite `X-Forwarded-Proto` with the client-facing scheme. Configure access control at the proxy when exposing the service.

</details>


<a id="languages"></a>

## Supported Language Directions

This project covers **Chinese, English, Japanese, and Korean — 5 language pairs and 10 translation directions**:

| Language pair | Directions |
| :--- | :--- |
| Chinese ↔ English | Chinese → English, English → Chinese |
| Chinese ↔ Japanese | Chinese → Japanese, Japanese → Chinese |
| Chinese ↔ Korean | Chinese → Korean, Korean → Chinese |
| English ↔ Japanese | English → Japanese, Japanese → English |
| English ↔ Korean | English → Korean, Korean → English |

<a id="evaluation"></a>

## Evaluation Results

**4B** is evaluated on all ten FLEURS directions across Chinese, English, Japanese, and Korean. The comparison systems are **Qwen3.8-LiveTranslate** (`qwen3.8-livetranslate-flash-realtime`), **GPT-Realtime-Translate** (OpenAI `gpt-realtime-translate`), and **Seed LiveInterpret 2.0** (Doubao Simultaneous Interpretation 2.0, called through the Volcengine simultaneous interpretation API), all streaming speech translation systems of the same kind.

> The comparison systems were evaluated on 2026-11-03.

### FLEURS ten-direction overview

<img src="assets/eval/fig1-fleurs-overview.png" alt="FLEURS overview: ASR-BLEU, ASR-COMET, median first-audio latency, and GAP averaged by target language" width="840" />

FLEURS overview. Panels (a)-(f) show mean quality scores and median first-audio latency; (a)-(c) cover only the two Chinese-English directions and (d)-(f) the other eight. Panels (g)-(j) show GAP (seconds / 100 characters, lower is better) on the FLEURS portion of FluentS2STBench, averaged by target language. Seed LiveInterpret 2.0 covers only Chinese-English, so its two GAP values (en→zh 2.4967, zh→en 0.7761) are excluded from the group means.

On the two Chinese-English directions, 4B starts earlier than Qwen3.8-LiveTranslate and Seed LiveInterpret 2.0 (4.369 s), while its ASR-BLEU and ASR-COMET are below the highest of the three. On the other eight directions, 4B has the lowest first-audio latency (4.808 s); its ASR-BLEU and ASR-COMET are above GPT-Realtime-Translate and below Qwen3.8-LiveTranslate. For GAP, Qwen3.8-LiveTranslate is lower for Chinese, English, and Japanese targets, and 4B is lowest for Korean targets (1.464).

### FLEURS by direction

<img src="assets/eval/fig4-fleurs-by-direction.png" alt="FLEURS bubble charts by direction: median first-audio latency on the x-axis, ASR-COMET on the y-axis, bubble area is GAP" width="840" />

FLEURS results by translation direction. Each panel is one direction: bubbles farther left have lower median first-audio latency, higher bubbles have higher ASR-COMET, and bubble area is proportional to GAP, so smaller bubbles mean less excess silence. All panels share the same scales. Seed LiveInterpret 2.0 covers only Chinese-English.

4B starts earlier than Qwen3.8-LiveTranslate, which achieves the highest ASR-COMET, on all ten directions. Compared with GPT-Realtime-Translate, 4B has higher ASR-COMET and lower GAP on all ten directions and starts earlier on seven of them.

## Code Organization

Model code lives in `model/`, split between "infrastructure unrelated to the interpretation task" and "the interpretation model itself"; runtime logic such as chunked streaming inference and long-stream sessions is factored into separate files under `inference/` by capability:

| File | Content |
| :--- | :--- |
| `model/base_model.py` | `OmniSIConfig` (all hyperparameters), `VoxtralAudioBackend` and the incremental mel frontend, registration/parsing of streaming special tokens (`<\|wait\|>` / `<\|W\|>` / `<\|chunk\|>` etc.), audio feature injection |
| `model/model_si.py` | `SITalker` (Qwen3-style speech-token decoder with CUDA Graph fixed-length decoding), `SI` (Thinker + bridge + Talker), Flow/HiFT streaming vocoding |
| `model/modeling_streaming_si.py` | `StreamingSIForConditionalGeneration`: HF `PreTrainedModel`-style top-level wrapper dispatching to `qwen3` / `qwen3_5` by `thinker_arch` |

## Related Projects

This project is built on [Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B), [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), [Voxtral](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602), and [CosyVoice](https://github.com/FunAudioLLM/CosyVoice). Please follow the respective licenses and terms of each base model, model weight, and demo asset; see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for the itemized details.

<a id="license"></a>

## License

The **original code and documentation of this repository** are licensed under [Apache License 2.0](LICENSE), which permits use, modification, and redistribution (including commercial use), with patent grant provisions. As stated in [`LICENSE`](LICENSE), **LIVoice-Simul is not intended for use within the European Union**; this restriction applies equally to every LIVoice-Simul item in the table below.

Several categories of assets have independent licenses that must be confirmed separately:

| Scope | Licensing |
| :--- | :--- |
| Original code and documentation in this repository | Apache-2.0, see [`LICENSE`](LICENSE); not intended for use within the European Union |
| Vendored code under `model/third_party/` | Follows upstream licenses (CosyVoice: Apache-2.0; Matcha-TTS: MIT); full license texts are included with the directories, see [`model/third_party/NOTICE.md`](model/third_party/NOTICE.md) |
| LIVoice-Simul interpretation model weights | Per the definition in [`LICENSE`](LICENSE), the parameters and weights of LIVoice-Simul fall under the same Apache-2.0 license as the code and are likewise not intended for use within the European Union; **not distributed with this repository**, to be released on the Hugging Face Hub |
| Base models (Qwen3 / Qwen3.5 / Voxtral / CosyVoice weights) | Independently licensed per their official model cards |

See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for the complete itemized list. If you plan to use this in a commercial product or public service, please confirm the licensing scope of each of the above first.

## Acknowledgements

This project stands on the shoulders of several excellent open-source efforts:

- The Thinker / Talker base models and text backbone implementation from [Qwen](https://github.com/QwenLM/Qwen3);
- The Voxtral real-time audio encoder from [Mistral AI](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602);
- The Flow Matching / HiFT vocoder implementations from [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) and [Matcha-TTS](https://github.com/shivammehta25/Matcha-TTS);
- Infrastructure projects such as [transformers](https://github.com/huggingface/transformers), [PyTorch](https://pytorch.org/), and [silero-vad](https://github.com/snakers4/silero-vad).

We also thank everyone who contributed to this project across algorithm research, model training, and data and distributed-training infrastructure.

## Contributors

LIVoice-Simul was built by:

Hao Guo, Wenqiang Liu, Zeyang Song, Haoming Li, Yangjing Zhou, Zihan Li, Zezhong Jin, Zaitian Wang, Jin Li, Aokai Hao, Junyao Yang, Zhaoyu Wang, Boyu Di, Zegao Yu, Xinyu Yang, Songqing Yang, Xiaoping Lei, Yuchen Song, Yucheng Huang, Junxuan Huang, Haiman Situ, Hao Fu, Liang Wang, Ruidong Wang, Zeng Zhao

## Citing LIVoice-Simul-4B

If you find LIVoice-Simul-4B useful, please cite:

Technical report: [LIVoice-Simul Technical Report](docs/LIVoice-Simul_Technical_Report.pdf) (PDF).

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
  <strong>LIVoice-Simul · Listen, translate, and speak — naturally.</strong><br />
  <a href="#quick-start">Get Started</a> · <a href="#demo">Watch Demo</a>
</p>
