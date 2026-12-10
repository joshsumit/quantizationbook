"""Chapter 6, Listing 6.2 -- measure SQNR on a convolution weight tensor.

Creates a fixed-seed, untrained PyTorch Conv2d layer and compares symmetric
per-tensor and per-output-channel quantization at INT8 and INT4. No model
weights are downloaded.
"""
import numpy as np
import torch


def quantized_sqnr(weights, q_max, axis):
    amax = np.max(np.abs(weights), axis=axis, keepdims=axis is not None)
    scale = np.maximum(amax, 1e-12) / q_max
    codes = np.clip(np.rint(weights / scale), -q_max, q_max)
    reconstructed = codes * scale
    return 10 * np.log10(
        np.sum(weights**2) / np.sum((weights - reconstructed)**2))


def main():
    torch.manual_seed(0)
    layer = torch.nn.Conv2d(3, 16, 3, bias=False)
    weights = layer.weight.detach().cpu().numpy()

    expected = {
        127: (48.0, 48.5),
        7: (22.7, 23.2),
    }
    for q_max, (tensor_expected, channel_expected) in expected.items():
        tensor = quantized_sqnr(weights, q_max, None)
        channel = quantized_sqnr(weights, q_max, (1, 2, 3))
        bits = 8 if q_max == 127 else 4
        print(f"INT{bits}: per-tensor {tensor:.2f} dB, "
              f"per-channel {channel:.2f} dB")
        assert round(tensor, 1) == tensor_expected
        assert round(channel, 1) == channel_expected
        assert channel > tensor
    print("All checks passed.")


if __name__ == "__main__":
    main()
