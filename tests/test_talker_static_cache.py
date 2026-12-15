from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@pytest.mark.parametrize("pin_sos", [False, True])
def test_talker_static_cache_overwrites_explicit_slots(attention, pin_sos):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from model.model_si import TalkerDecodeGraph

    torch.manual_seed(0)
    config = transformers.Qwen3Config(
        vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
    )
    config._attn_implementation = attention
    decoder = transformers.Qwen3Model(config).eval()
    talker = SimpleNamespace(backbone=decoder, speech_embedding=decoder.embed_tokens)
    graph = TalkerDecodeGraph(talker, max_len=6, ring=pin_sos, pin_sos=pin_sos)
    tokens = torch.randn(1, 8, config.hidden_size)

    with torch.inference_mode():
        graph.prefill(tokens[:, :2])
        pos = torch.tensor([2])
        # CUDA warmup and capture repeatedly forward the same position. These
        # forwards must leave all later slots available for subsequent tokens.
        first = graph._forward(tokens[:, 2:3], pos)
        for _ in range(3):
            torch.testing.assert_close(graph._forward(tokens[:, 2:3], pos), first)
        layer = graph.cache.layers[0]
        assert torch.count_nonzero(layer.values[:, :, 3:]).item() == 0

        pos.fill_(3)
        actual = graph._forward(tokens[:, 3:4], pos)
        expected = decoder(inputs_embeds=tokens[:, :4], use_cache=False).last_hidden_state[:, -1:]
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

        if pin_sos:
            for index in (4, 5):
                graph._forward(tokens[:, index:index + 1], pos.fill_(index))
            before_wrap = layer.values.clone()
            graph._forward(tokens[:, 6:7], pos.fill_(6))
            # Position 6 wraps to slot 1. Position 0 (SOS) and the other slots survive.
            assert not torch.equal(layer.values[:, :, 1], before_wrap[:, :, 1])
            assert torch.equal(layer.values[:, :, 0], before_wrap[:, :, 0])
            assert torch.equal(layer.values[:, :, 2:], before_wrap[:, :, 2:])

        graph.reset()
        assert torch.count_nonzero(layer.values).item() == 0
