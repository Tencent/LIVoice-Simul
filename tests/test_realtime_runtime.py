from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

np = pytest.importorskip("numpy")

from inference.realtime_runtime import _check_checkpoint
from inference.silero_vad import FRAME, SileroFrameVad


@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    monkeypatch.delenv("COSYVOICE_SPEECH_TOKENIZER", raising=False)
    decoder = tmp_path / "speech_decoder"
    decoder.mkdir()
    for asset in ("flow.pt", "hift.pt", "cosyvoice3.yaml"):
        (decoder / asset).touch()
    (tmp_path / "config.json").write_text('{"talker_cond_positions": "answer"}', encoding="utf-8")
    return tmp_path


def test_check_checkpoint_reports_missing_assets_with_explicit_fallbacks(model_dir):
    pytest.importorskip("torch")
    with pytest.raises(FileNotFoundError) as exc:
        _check_checkpoint(model_dir, speaker=True, source_prompt=True)
    assert "campplus.onnx (or use --no-speaker)" in str(exc.value)
    assert "speech_tokenizer_v3.onnx (or use --no-source-prompt)" in str(exc.value)
    with pytest.raises(FileNotFoundError, match="campplus.onnx"):
        _check_checkpoint(model_dir, speaker=True, source_prompt=False)
    with pytest.raises(FileNotFoundError, match="speech_tokenizer_v3.onnx"):
        _check_checkpoint(model_dir, speaker=False, source_prompt=True)

    assert _check_checkpoint(model_dir, speaker=False, source_prompt=False) == (
        str(model_dir / "speech_decoder"), None,
    )


def test_check_checkpoint_resolves_bundled_or_explicit_prompt(model_dir, monkeypatch):
    pytest.importorskip("torch")
    decoder = model_dir / "speech_decoder"
    (decoder / "campplus.onnx").touch()
    external = model_dir / "prompt.onnx"
    external.touch()
    monkeypatch.setenv("COSYVOICE_SPEECH_TOKENIZER", str(external))
    assert _check_checkpoint(model_dir, speaker=True, source_prompt=True) == (
        str(decoder), str(external),
    )

    bundled = decoder / "speech_tokenizer_v3.onnx"
    bundled.touch()
    assert _check_checkpoint(model_dir, speaker=True, source_prompt=True) == (
        str(decoder), str(bundled),
    )


def test_check_checkpoint_rejects_unsupported_talker_condition(model_dir):
    config = model_dir / "config.json"
    config.write_text(json.dumps({"talker_cond_positions": "audio"}), encoding="utf-8")
    with pytest.raises(ValueError, match="talker_cond_positions='answer'"):
        _check_checkpoint(model_dir, speaker=False, source_prompt=False)


def test_prompt_mel_matches_matcha_reference(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("librosa")
    ort = pytest.importorskip("onnxruntime")
    from inference.source_prompt import SourcePrompt

    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: SimpleNamespace(get_inputs=lambda: []))
    source_prompt = SourcePrompt("speech_tokenizer_v3.onnx")
    time = np.arange(24_000, dtype=np.float64) / 24_000
    pulse = 0.22 * np.sin(2 * np.pi * 440 * time) + 0.16 * np.sin(2 * np.pi * 990 * time)
    wave = (pulse * (0.5 + 0.5 * np.cos(2 * np.pi * 3 * time))).astype(np.float32)
    mel = source_prompt.feat(wave)
    assert mel.shape == (1, 50, 80)
    assert mel.dtype == torch.float32
    # Full output of Matcha-TTS matcha/utils/audio.py:mel_spectrogram on this waveform,
    # with the Fun-CosyVoice3 FFT/window 1920, hop 480, 80 bands, fmin=0, fmax=None.
    fixture = Path(__file__).with_name("fixtures") / "matcha_prompt_mel.npz"
    with np.load(fixture, allow_pickle=False) as reference:
        expected = torch.from_numpy(reference["mel"])
    torch.testing.assert_close(mel, expected, rtol=1e-5, atol=1e-5)


def test_silero_uses_packaged_cpu_model(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("silero_vad")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    vad = SileroFrameVad(threshold=0.03)
    assert not vad.is_speech(np.zeros(FRAME, dtype=np.float32))
    vad.reset()


def test_stream_tokens_extend_existing_special_tokens():
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    from data.stream_tokens import register_stream_tokens
    from model.base_model import stream_special_tokens

    vocab = {"<unk>": 0, "<existing>": 1, "<|audio_pad|>": 2}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
        unk_token="<unk>", additional_special_tokens=["<existing>", "<|audio_pad|>"],
    )
    register_stream_tokens(tokenizer, capacity=len(vocab) + len(stream_special_tokens()))
    assert "<existing>" in tokenizer.all_special_tokens
    assert tokenizer.convert_tokens_to_ids(stream_special_tokens()) == list(
        range(len(vocab), len(vocab) + len(stream_special_tokens()))
    )



@pytest.mark.parametrize("warmup", [True, False])
def test_live_factory_warms_and_closes_before_serving(monkeypatch, model_dir, warmup):
    torch = pytest.importorskip("torch")
    from inference import realtime_runtime, infer_common, live_session
    from model import qwen3_5_compat

    events = Mock()
    model = SimpleNamespace()
    processor = object()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _gpu: None)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", events.synchronize)
    monkeypatch.setattr(torch.random, "fork_rng", lambda **_kwargs: nullcontext())
    monkeypatch.setattr(qwen3_5_compat, "fla_kernels_available", lambda: True)
    monkeypatch.setattr(infer_common, "setup_runtime",
                        lambda *_args, **_kwargs: (model, None, None, processor, None, None, None, None))
    monkeypatch.setattr(realtime_runtime, "SileroFrameVad", lambda **_kwargs: SimpleNamespace(reset=Mock()))

    def make_session(_model, _tokenizer, _ids, target, **kwargs):
        assert _model.audio_processor is processor
        assert kwargs["dual"] and kwargs["dual_thinker"] and kwargs["anchor_sec"] == 0
        events.create(target)
        return SimpleNamespace(warmup=events.warmup, close=events.close)

    monkeypatch.setattr(live_session, "LiveSession", make_session)
    options = {} if warmup else {"warmup": False}
    factory = realtime_runtime.load_stream_factory(
        model_dir, "cuda:0", speaker=False, source_prompt=False, **options)
    assert events.mock_calls == (
        [call.create("zh"), call.warmup(), call.close(), call.synchronize(torch.device("cuda:0"))]
        if warmup else [])
    assert factory("en2zh", Mock()).session is None


def test_live_session_warmup_primes_real_first_block_and_both_talker_slots():
    torch = pytest.importorskip("torch")
    from inference.live_session import LiveSession

    events = Mock()
    session = LiveSession.__new__(LiveSession)
    session.dual = True
    session.chunk_mel = 96
    session.wave = SimpleNamespace(hop_length=320, feed=Mock(return_value=torch.zeros(128, 96)))
    sos = object()
    session.talker = SimpleNamespace(pending=sos, graph=SimpleNamespace(graphs=(events.a, events.b)))
    session.run = SimpleNamespace(static=events.thinker)
    session._feed_source_step = events.source
    session._thinker_forward = events.prefill

    session.warmup()

    (synthetic,), options = session.wave.feed.call_args
    assert options == {"finalize": True}
    assert synthetic.shape == (30_720,) and synthetic.dtype == np.float32 and not synthetic.any()
    assert events.mock_calls == [
        call.source(session.wave.feed.return_value, is_last=False), call.prefill(),
        call.a.prefill(sos), call.a.step(sos), call.b.prefill(sos), call.b.step(sos),
        call.thinker.reset(), call.a.reset(), call.b.reset(),
    ]
