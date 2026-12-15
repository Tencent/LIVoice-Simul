"""Exercise the Thinker convolution entry point without a CUDA device."""
import pytest


def test_eager_causal_conv_uses_transformers_fallback():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from model import qwen3_5_compat as compat

    if compat._TRANSFORMERS_MAJOR < 5:
        pytest.skip("requires Transformers with a built-in causal convolution fallback")

    class DispatchInput(torch.Tensor):
        @property
        def is_cuda(self):
            # Exercise _conv's dispatch condition while keeping all tensor operations on CPU.
            return True

    config = compat.Qwen3_5TextCompatConfig(
        hidden_size=16, num_hidden_layers=1, linear_key_head_dim=4, linear_value_head_dim=4,
        linear_num_key_heads=2, linear_num_value_heads=2,
    )
    conv = compat.Qwen3_5GatedDeltaNet(config, layer_idx=0)
    mixed_qkv = torch.randn(1, conv.conv_dim, 8)
    with torch.inference_mode():
        expected = conv._conv(mixed_qkv, mixed_qkv.shape[-1])
        actual = conv._conv(mixed_qkv.as_subclass(DispatchInput), mixed_qkv.shape[-1])
    torch.testing.assert_close(actual.as_subclass(torch.Tensor), expected)
