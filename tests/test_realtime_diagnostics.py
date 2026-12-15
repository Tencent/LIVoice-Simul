"""Check live diagnostics without loading model weights."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from inference.target_script import foreign_script_counts


@pytest.mark.parametrize(("text", "language", "expected"), [
    ("TTS, MBC and 尖塔语; 한국; ﾃｽﾄ.", "eng", {"han": 3, "hangul": 2, "kana": 3}),
    ("在 2025 年用 MBC 和 TTS。", "zh", {}),
    ("東京で 한국語", "jpn", {"hangul": 2}),
    ("서울에서 漢字와 MBC를 쓰다.", "ko", {}),
    ("한국에서 テスト", "kor", {"kana": 3}),
    ("42。・･ 「TTS」 ㍿ ©", "en", {}),
    ("漢字", "unknown", {}),
])
def test_foreign_script_counts(text, language, expected):
    assert foreign_script_counts(text, language) == expected


def test_translation_diagnostics_keep_the_same_subtitle_and_condition(caplog):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from inference.live_session import LiveSession

    session = LiveSession.__new__(LiveSession)
    selected_ids = [4, 5]
    translated = "English and 尖塔语"
    hidden = torch.zeros(1, 2, 2)
    condition = torch.ones(1, 2, 2)
    session.tokenizer = SimpleNamespace(decode=Mock(return_value=translated))
    session.device, session.target_language = "cpu", "en"
    session.decision_step, session.write_index = 1, 1
    session.reference = SimpleNamespace(consumed=19_200)
    session.pieces = []
    session.src_done = True
    session.on_text = Mock()
    events = []
    session.on_trace = events.append

    def build_condition(selected_hidden, ids):
        torch.testing.assert_close(selected_hidden, hidden)
        assert ids.tolist() == [selected_ids]
        assert events == [dict(kind="TARGET_SCRIPT_MISMATCH", component="Thinker",
                               step=1, write_id=1, source_sec=1.2, target_lang="en",
                               foreign_scripts={"han": 3})]
        session.on_text.assert_not_called()
        return condition

    session.model = SimpleNamespace(pick_bridge_hidden=Mock(return_value=hidden),
                                    gather_answer_hidden=Mock(return_value=(hidden, [2])),
                                    build_stream_talker_condition=build_condition)
    actual, text = session._translation_condition(selected_ids, SimpleNamespace(last_hidden_state=hidden))
    assert actual is condition
    assert text == translated
    session.tokenizer.decode.assert_called_once_with(selected_ids, skip_special_tokens=True)
    session.on_text.assert_called_once_with(translated)
    assert "TARGET_SCRIPT_MISMATCH" in caplog.text
    assert translated not in caplog.text


@pytest.mark.parametrize(("anchor_sec", "expected"), [(0., 0), (0.2, 5)])
def test_flow_records_the_applied_anchor_after_its_window_slides(monkeypatch, anchor_sec, expected):
    torch = pytest.importorskip("torch")
    from inference import acoustic_window

    class HiFT:
        total_samples = 0

        def feed(self, mel, **_):
            self.total_samples += mel.size(-1) * 480
            return torch.empty(0)

    monkeypatch.setattr(acoustic_window, "BoundedCausalHiFT", lambda *_a, **_kw: HiFT())
    flow = SimpleNamespace(token_mel_ratio=2, pre_lookahead_len=1,
                           parameters=lambda: iter([torch.empty(0)]),
                           decoder=SimpleNamespace(rand_noise=torch.zeros(1, 80, 1000)))
    model = SimpleNamespace(
        speech_decoder=(flow, SimpleNamespace(sampling_rate=24_000)),
        STREAM_TOKEN_HOP_LEN=25, STREAM_TOKEN_MAX_HOP_LEN=100, STREAM_SCALE_FACTOR=2,
        STREAM_SAMPLES_PER_MEL=480,
        _prep_decode_inputs=lambda *_: (torch.zeros(1, 0, dtype=torch.long), torch.empty(1, 0, 80), None),
        _set_ode_steps=Mock(),
        _flow_infer=lambda _flow, targets, *_a, **_kw: torch.zeros(1, 80, targets.size(1) * 2),
    )
    blocks = []
    decoder = acoustic_window.SlidingSpeechDecoder(
        model, context_sec=2., anchor_sec=anchor_sec, on_block=lambda **fields: blocks.append(fields))
    assert decoder.max_slide_anchor_tokens is None
    decoder.feed(range(105), None, Mock())
    decoder.flush_write(Mock())
    assert decoder.slides == 1
    assert [block["window_start"] for block in blocks] == [0, 0, 25]
    assert [block["target_anchor_tokens"] for block in blocks] == [0, 0, expected]
    assert decoder.max_slide_anchor_tokens == expected


def test_live_finish_sends_a_compact_flow_window_summary():
    pytest.importorskip("numpy")
    from inference.realtime_runtime import LiveStream

    stream = LiveStream(SimpleNamespace(reset=Mock()), Mock(), Mock())
    stream.session = SimpleNamespace(text="Hello", stop="eos", finish=Mock(),
                                     acoustic_stats=dict(flow_slides=2, max_slide_anchor_tokens=0))
    final = stream.finish()
    assert final["flow_window"] == dict(slides=2, max_slide_anchor_tokens=0)
    assert final["text"] == "Hello"
    assert final["stop"] == "eos"
