"""Exercise live silence boundaries and the actual dual-cache reset on CPU."""
import asyncio
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from inference.realtime_protocol import EOS, IN_RATE, OUT_RATE, PCM, pack_json, unpack_json
from inference.realtime_runtime import LiveStream
from inference.realtime_vad import FRAME, SilenceResetGate


class Detector:
    def reset(self):
        pass

    def score(self, frame):
        assert frame.size == FRAME
        return float(frame[0])


def route(audio, packet):
    gate = SilenceResetGate(Detector())
    segments = [[]]
    for start in range(0, audio.size, packet):
        for chunk in gate.push(audio[start:start + packet], final=start + packet >= audio.size):
            if chunk is None:
                segments.append([])
            else:
                segments[-1].append(chunk)
    return [np.concatenate(parts) if parts else np.empty(0) for parts in segments]


@pytest.mark.parametrize("packet", [163, 1600, 200_000])
def test_reset_is_sample_exact_once_and_reopens_with_preroll(packet):
    voice = np.ones(2 * FRAME, dtype=np.float32)
    quiet = np.zeros(3 * IN_RATE, dtype=np.float32)
    for duration in [IN_RATE // 2, 2 * IN_RATE, quiet.size - 1]:
        source = np.concatenate((voice, quiet[:duration]))
        heard, = route(source, packet)
        np.testing.assert_array_equal(heard, source)

    before, after = route(np.concatenate((voice, quiet)), packet)
    np.testing.assert_array_equal(before, np.concatenate((voice, quiet)))
    assert not after.size
    pause = np.zeros(97 * FRAME, dtype=np.float32)  # 3.104 s
    source = np.concatenate((voice, pause, voice, np.zeros(8 * IN_RATE), voice))
    first, second, third = route(source, packet)
    np.testing.assert_array_equal(first, before)
    np.testing.assert_array_equal(second, np.concatenate((pause[quiet.size:], voice, quiet)))
    np.testing.assert_array_equal(third, np.concatenate((quiet[:10 * FRAME], voice)))


def test_single_spike_does_not_restart_clock_but_confirmed_speech_does():
    # 93 frames fall just short of the reset. The next two straddle the boundary.
    source = np.repeat(np.array([.04, .04] + [0.] * 93 + [.9, 0., 0.], np.float32), FRAME)
    first, rest = route(source, FRAME)
    assert first.size == 2 * FRAME + 3 * IN_RATE and not rest.size
    source[-2 * FRAME:] = .9
    unbroken, = route(source, FRAME)
    np.testing.assert_array_equal(unbroken, source)


def test_websocket_silent_resets_preserve_subtitles_and_fade_only_resumed_pcm():
    pytest.importorskip("aiohttp")
    from aiohttp.test_utils import TestClient, TestServer
    from inference.realtime_server import create_app

    calls = []

    class Session:
        text = ""
        stop = None

        def __init__(self, on_text, on_pcm):
            self.on_text, self.on_pcm = on_text, on_pcm

        def push(self, samples):
            calls.append("push")
            if np.any(samples):
                self.text += "a"
                self.on_text("a")
                for count in (51, 211):
                    self.on_pcm(np.ones(count, dtype=np.float32))

        def reset_after_silence(self):
            calls.append("reset")

        def finish(self):
            calls.append("end")
            self.stop = "eos"

        def close(self):
            calls.append("close")

    async def check():
        app = create_app(lambda: lambda _, emit: LiveStream(Detector(), Session, emit))
        async with TestClient(TestServer(app)) as client:
            async with client.get("/healthz") as response:
                config = await response.json()
                assert config["silence_reset_sec"] == 3 and not config["silence_reset_soft_eos"]
                assert config["silence_reset_fade_in_ms"] == 10
            async with client.ws_connect("/ws/live") as ws:
                await ws.send_bytes(pack_json(direction="en2zh"))
                assert unpack_json(await ws.receive_bytes())["event"] == "ready"
                for index in (1, 2):
                    await ws.send_bytes(PCM + np.full(2 * FRAME, 26000, dtype="<i2").tobytes())
                    assert unpack_json(await ws.receive_bytes())["text"] == "a" * index
                    frames = [await ws.receive_bytes() for _ in range(2)]
                    assert all(frame.startswith(PCM) for frame in frames)
                    pcm = np.frombuffer(b"".join(frame[1:] for frame in frames), dtype="<i2")
                    expected = np.ones(262, np.float32)
                    if index == 2:
                        expected[:240] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, OUT_RATE // 100))
                    np.testing.assert_array_equal(pcm, (expected * 32767).astype("<i2"))
                    for _ in range(4):
                        await ws.send_bytes(PCM + bytes(2 * 32 * FRAME))
                await ws.send_bytes(EOS)
                done = unpack_json(await ws.receive_bytes())
                assert done["event"] == "done"
                assert done["final"]["text"] == "aa"
                assert done["final"]["silence_reset"] == dict(silent=2, soft_eos=0)
        # The fourth silent packet in each pause never enters the model.
        assert calls == (["push"] * 4 + ["reset"]) * 2 + ["end", "close"]

    asyncio.run(asyncio.wait_for(check(), timeout=10))


def test_session_resets_both_lanes_and_voxtral_without_eos_or_voice_loss(monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from inference import infer_streaming, dual_thinker, live_session
    from inference.acoustic_window import VoiceReference
    from model.model_si import TalkerDecodeGraph, TalkerStreamState
    from model.qwen3_5_static import Qwen3_5StaticRunner

    config = transformers.Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                                      num_hidden_layers=1, num_attention_heads=2,
                                      num_key_value_heads=1, head_dim=8)
    backbone = transformers.Qwen3Model(config).eval()
    sos = torch.randn(1, 1, 16)
    talker = SimpleNamespace(backbone=backbone, speech_embedding=backbone.embed_tokens,
                             sos_embed=lambda *_: sos)
    thinker = SimpleNamespace(config=config, parameters=backbone.parameters, embed_tokens=backbone.embed_tokens,
                              layers=[SimpleNamespace(layer_type="full_attention")])
    lanes = [Qwen3_5StaticRunner(thinker, ring=True) for _ in range(2)]
    monkeypatch.setattr(infer_streaming, "thinker_static_runner", lambda *a, **kw: lanes[0])
    monkeypatch.setattr(dual_thinker, "thinker_static_runner", lambda *a, **kw: lanes[1])

    def cpu_talker(*args, **options):
        state = TalkerStreamState(*args, **options)
        if options.get("cuda_graph"):
            state.graph = TalkerDecodeGraph(talker, max_len=16, ring=True, pin_sos=True)
        return state

    monkeypatch.setattr(live_session, "TalkerStreamState", cpu_talker)
    flow = SimpleNamespace(parameters=backbone.parameters, token_mel_ratio=2, pre_lookahead_len=1)
    sine = SimpleNamespace(causal=True, flag_for_pulse=False, sine_waves=None, upsample_scale=480)
    hift = SimpleNamespace(sampling_rate=OUT_RATE, m_source=SimpleNamespace(l_sin_gen=sine))
    model = SimpleNamespace(thinker=thinker, talker=talker, config=SimpleNamespace(audio_ids=[0]),
                            audio_processor=None, audio_encoder=SimpleNamespace(encoder=SimpleNamespace(config=None)),
                            speech_decoder=(flow, hift), STREAM_TOKEN_HOP_LEN=25, STREAM_SAMPLES_PER_MEL=480)
    tokenizer = SimpleNamespace(eos_token_id=2, vocab_size=32, encode=lambda *a, **kw: [1, 2])

    with torch.inference_mode():
        session = live_session.LiveSession(model, tokenizer, [3, 4, 5, 6], "zh", device="cpu",
                                        dual=True, dual_thinker=True, pin_talker_sos=True, anchor_sec=0.)
        wrapper = session.talker.graph
        for lane in lanes:
            lane.pos = 9
            lane.kv[0][0].fill_(1)
            lane.rec[1] = torch.ones(2)
            lane.conv[1] = torch.ones(2)
        for graph in wrapper.graphs:
            graph.prefill(torch.randn(1, 3, 16))
            assert graph.cache.layers[0].values.count_nonzero()
        wrapper.primary = session.run.static.primary = 1
        session.talker.pending = None
        session.talker.decoded.append(8)
        session.embeds.clear()
        session.pieces.append("字幕")
        session.vcache.n_mel_seen = 123
        session.mel_pending = torch.ones(128, 16)
        session.pending_source = np.zeros(720, dtype=np.float32)
        ref = VoiceReference(0, 32000, object(), [1, 2], object())
        session.reference.current = session.decoder.reference = ref
        inputs = session.decoder.inputs = object()
        previous = session.decoder
        previous.pending.append((8, ref))
        previous.slides, previous.max_slide_anchor_tokens = 5, 0
        session._drain = lambda *_: pytest.fail("silent reset or idle EOS ran inference")
        session.reset_after_silence()

        assert session.run.static.primary == wrapper.primary == 0
        assert session.run.embeds is session.embeds and session.embeds == [session._prompt_embed]
        for lane in lanes:
            assert not lane.pos and not lane.kv[0][0].any() and not lane.rec[1].any() and not lane.conv[1].any()
        assert session.talker.graph is wrapper and not session.talker.decoded
        for graph in wrapper.graphs:
            assert not graph.pos and not graph.cache.layers[0].values.any()
        torch.testing.assert_close(session.talker.pending, sos)
        assert session.vcache.n_mel_seen == session.mel_pending.numel() == session.pending_source.size == 0
        assert session.reference.consumed == 720 and session.text == "字幕"
        assert session.reference.current is session.decoder.reference is ref and session.decoder.inputs is inputs
        assert session.decoder.hift is not previous.hift and not session.decoder.pending
        assert session.decoder.anchor_tokens == 0
        assert session.finish() == ([], []) and session.stop == "eos"
        assert session.acoustic_stats["flow_slides"] == 5 and session.acoustic_stats["max_slide_anchor_tokens"] == 0
