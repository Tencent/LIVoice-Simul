"""Adapt the public checkpoint's streaming runtime to live PCM input."""
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .realtime_protocol import IN_RATE, OUT_RATE, PCM, WRITE_THRESHOLDS, pack_json
from .realtime_vad import ONSET_THRESHOLD, SilenceResetGate
from .silero_vad import SileroFrameVad

LOGGER = logging.getLogger(__name__)
CHUNK_MS = 1920
FADE_IN_MS = 10
FADE_IN = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, OUT_RATE * FADE_IN_MS // 1000))).astype(np.float32)


class LiveStream:
    """Keep one incremental translation session and emit output as it is produced."""

    def __init__(self, detector, make_session, emit):
        self.gate = SilenceResetGate(detector)
        self.resets = 0
        self.fade_position = FADE_IN.size
        self.make_session = make_session
        self.emit = emit
        self.session = None
        self.input_samples = 0
        self.output_samples = 0

    def _text(self, _delta):
        self.emit(pack_json(event="text", text=self.session.text))

    def _pcm(self, samples):
        if self.fade_position < FADE_IN.size:
            gains = FADE_IN[self.fade_position:self.fade_position + samples.size]
            samples = samples.copy()
            samples[:gains.size] *= gains
            self.fade_position += gains.size
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
        self.emit(PCM + pcm.tobytes())
        self.output_samples += pcm.size

    def _feed(self, samples, *, final=False):
        for chunk in self.gate.push(samples, final=final):
            if chunk is None:
                self.session.reset_after_silence()
                self.resets += 1
                self.fade_position = 0
                continue
            if self.session is None:
                self.session = self.make_session(self._text, self._pcm)
            self.session.push(chunk)

    def push(self, payload):
        samples = np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768
        self.input_samples += samples.size
        self._feed(samples)

    def finish(self):
        self._feed(np.empty(0, dtype=np.float32), final=True)
        flow_window = dict(slides=0, max_slide_anchor_tokens=None)
        if self.session is None:
            text, stop = "", "no_speech"
        else:
            self.session.finish()
            text, stop = self.session.text, self.session.stop
            stats = getattr(self.session, "acoustic_stats", None)
            if stats is not None:
                flow_window = dict(slides=stats["flow_slides"],
                                   max_slide_anchor_tokens=stats["max_slide_anchor_tokens"])
        return dict(text=text, stop=stop, in_dur_sec=self.input_samples / IN_RATE,
                    out_dur_sec=self.output_samples / OUT_RATE, flow_window=flow_window,
                    silence_reset=dict(silent=self.resets, soft_eos=0))

    def close(self):
        if self.session is not None:
            self.session.close()
            self.session = None


def _check_checkpoint(model_dir, *, speaker, source_prompt):
    from model.speech_decoder import resolve_speech_decoder

    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"no merged LIVoice-Simul checkpoint at {model_dir}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    cond_positions = config.get("talker_cond_positions") or "answer"
    if cond_positions != "answer":
        raise ValueError(f"live inference requires talker_cond_positions='answer', got {cond_positions!r}")

    decoder_dir, _ = resolve_speech_decoder(str(model_dir))
    missing = []
    if speaker and not (Path(decoder_dir) / "campplus.onnx").is_file():
        missing.append("campplus.onnx (or use --no-speaker)")
    prompt_tokenizer = None
    if source_prompt:
        from .source_prompt import TOKENIZER_NAME, find_tokenizer

        prompt_tokenizer = find_tokenizer(decoder_dir)
        if prompt_tokenizer is None:
            missing.append(f"{TOKENIZER_NAME} (or use --no-source-prompt)")
    if missing:
        raise FileNotFoundError(f"Missing voice reference assets in {decoder_dir}: {', '.join(missing)}")
    return decoder_dir, prompt_tokenizer


def load_stream_factory(model_dir, device, *, speaker=True, source_prompt=True, warmup=True):
    """Load the merged 4B checkpoint and reuse it across sequential sessions."""
    model_dir = Path(model_dir).expanduser().resolve()
    decoder_dir, prompt_tokenizer = _check_checkpoint(
        model_dir, speaker=speaker, source_prompt=source_prompt)

    import torch

    gpu = torch.device(device)
    if gpu.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("live inference requires an NVIDIA CUDA device")
    if gpu.index is None:
        gpu = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(gpu)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("live inference requires CUDA bfloat16 support")

    from model.qwen3_5_compat import fla_kernels_available
    from .infer_common import setup_runtime
    from .live_session import LiveSession

    if not fla_kernels_available():
        raise RuntimeError("live inference requires the fla-core CUDA kernels")

    detector = SileroFrameVad(threshold=ONSET_THRESHOLD)
    args = SimpleNamespace(
        model_dir=str(model_dir), device=str(gpu), dtype="bfloat16",
        cosyvoice_dir=decoder_dir, cosyvoice_repo=None,
        no_vocoder=False, no_speaker=not speaker, source_prompt=source_prompt,
        prompt_tokenizer=prompt_tokenizer,
    )
    try:
        model, tokenizer, ids, processor, speaker_extractor, _, _, prompter = setup_runtime(
            args, require_speaker=speaker)
    except SystemExit as exc:
        raise RuntimeError(str(exc)) from exc
    model.audio_processor = processor

    def make_session(direction, on_text, on_pcm):
        with torch.inference_mode():
            return LiveSession(
                model, tokenizer, ids, direction[3:], device=str(gpu), speaker=speaker_extractor,
                prompter=prompter, chunk_ms=CHUNK_MS, write_threshold=WRITE_THRESHOLDS[direction],
                on_text=on_text, on_pcm=on_pcm, pin_talker_sos=True, flush_write_tail=True,
                dual=True, dual_thinker=True, keep_source=False, on_source=lambda _samples: None,
                anchor_sec=0.,
            )

    if warmup:
        LOGGER.info("Warming up live CUDA graphs")
        with torch.random.fork_rng(devices=[gpu]):
            session = make_session("en2zh", None, None)
            try:
                session.warmup()
            finally:
                session.close()
            torch.cuda.synchronize(gpu)
        LOGGER.info("Live CUDA graph warmup complete")

    def make_stream(direction, emit):
        return LiveStream(detector, lambda on_text, on_pcm: make_session(direction, on_text, on_pcm), emit)

    return make_stream
