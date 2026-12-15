"""Non-persistent encoder state must survive checkpoint materialization."""
import pytest


def test_voxtral_rope_is_restored_after_loading_a_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from model.modeling_streaming_si import StreamingSIConfig, StreamingSIForConditionalGeneration

    config = StreamingSIConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        talker_hidden_size=32, talker_intermediate_size=64, talker_num_hidden_layers=1,
        talker_num_attention_heads=4, talker_num_key_value_heads=2, talker_head_dim=8,
        speech_token_size=16,
        voxtral_audio_config=dict(
            hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, head_dim=8, num_mel_bins=8,
            rope_parameters=dict(rope_type="default", rope_theta=10000.0),
        ),
        voxtral_projector_config=dict(audio_hidden_size=32, text_hidden_size=32, downsample_factor=4),
    )
    model = StreamingSIForConditionalGeneration(config).eval()
    expected = model.audio_encoder.encoder.rotary_emb.inv_freq.clone()
    assert "audio_encoder.encoder.rotary_emb.inv_freq" not in model.state_dict()
    model.save_pretrained(tmp_path)

    loaded = StreamingSIForConditionalGeneration.from_pretrained(tmp_path).eval()
    rotary = loaded.audio_encoder.encoder.rotary_emb
    torch.testing.assert_close(rotary.inv_freq, expected, rtol=0, atol=0)
    data = torch.linspace(-0.25, 0.25, 8 * 32).reshape(1, 8, 32)
    with torch.inference_mode():
        expected_hidden = model.audio_encoder.encoder(data).last_hidden_state
        actual_hidden = loaded.audio_encoder.encoder(data).last_hidden_state
    torch.testing.assert_close(actual_hidden, expected_hidden, rtol=0, atol=0)
