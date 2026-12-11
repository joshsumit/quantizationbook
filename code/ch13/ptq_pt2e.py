"""Chapter 13, Listing 13.1: PyTorch PT2E post-training quantization.

torch.export -> X86InductorQuantizer -> prepare_pt2e -> calibrate ->
convert_pt2e -> torch.compile, on a small Conv-BN-ReLU network with synthetic
calibration data.

Import path: with torch 2.10 the PT2E entry points still live in
`torch.ao.quantization.quantize_pt2e` (they emit a deprecation warning that
points to `torchao.quantization.pt2e`, which hosts the same names).

The graph must be captured with `strict=True`. torch 2.10's default
(non-strict) export no longer records the `source_fn_stack` metadata that
X86InductorQuantizer uses to find Conv/Linear patterns, so without it the
quantizer annotates nothing and convert_pt2e silently returns a float graph.
The demo checks that Q/DQ nodes are present.

Inductor only replaces the Q/DQ patterns with oneDNN INT8 kernels
(qconv_pointwise, qlinear_pointwise) when freezing is on; without it the
compiled model still runs the quantize-dequantize arithmetic in float.

Run: python3 code/ch13/ptq_pt2e.py (about 15 s on CPU, mostly
     torch.compile)
"""

import warnings

import torch
from torch.ao.quantization.quantize_pt2e import prepare_pt2e, convert_pt2e
from torch.ao.quantization.quantizer.x86_inductor_quantizer import (
    X86InductorQuantizer,
    get_default_x86_inductor_quantization_config,
)


def ptq_pt2e(model, example_inputs, calib_loader, num_batches=32):
    model.eval()                                                 # step 1
    graph = torch.export.export(model, example_inputs,           # ATen graph
                                strict=True).module()
    quantizer = X86InductorQuantizer()
    quantizer.set_global(get_default_x86_inductor_quantization_config())
    prepared = prepare_pt2e(graph, quantizer)  # steps 2, 4: fold BN and observe
    with torch.no_grad():  # step 5: labels are ignored
        for i, (x, _) in enumerate(calib_loader):
            if i == num_batches:
                break
            prepared(x)
    quantized = convert_pt2e(prepared)  # steps 6-7: freeze and emit Q/DQ
    torch._inductor.config.freezing = True  # freeze weights for INT8 lowering
    return torch.compile(quantized)  # step 8: lower to kernels


# --- Demo -------------------------------------------------------------------

class SmallCNN(torch.nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, 3, padding=1),
            torch.nn.BatchNorm2d(16),
            torch.nn.ReLU(),
            torch.nn.Conv2d(16, 32, 3, padding=1),
            torch.nn.BatchNorm2d(32),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
        )
        self.classifier = torch.nn.Linear(32, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x))


def make_model():
    """A float model with non-trivial batch-norm statistics to fold."""
    torch.manual_seed(0)
    model = SmallCNN()
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-0.2, 0.2)
            m.running_var.uniform_(0.5, 2.0)
            m.weight.data.uniform_(0.5, 1.5)
            m.bias.data.uniform_(-0.1, 0.1)
    return model.eval()


def synthetic_loader(num_batches, batch_size=16, seed=1):
    gen = torch.Generator().manual_seed(seed)
    return [(torch.randn(batch_size, 3, 16, 16, generator=gen),
             torch.randint(0, 10, (batch_size,), generator=gen))
            for _ in range(num_batches)]


def sqnr_db(ref, test):
    numerator = ref.pow(2).sum()
    error = (ref - test).pow(2).sum()
    return (10 * torch.log10(numerator / error)).item()


def count_qdq_nodes(graph_module):
    names = (
        "quantize_per_tensor",
        "dequantize_per_tensor",
        "dequantize_per_channel",
    )
    return sum(
        any(k in str(node.target) for k in names)
        for node in graph_module.graph.nodes
    )


if __name__ == "__main__":
    warnings.filterwarnings("ignore")     # torch.ao deprecation notices
    model = make_model()
    example_inputs = (torch.randn(16, 3, 16, 16),)
    compiled = ptq_pt2e(model, example_inputs, synthetic_loader(32))

    # torch.compile wraps the converted graph; _orig_mod is the QDQ reference.
    reference = compiled._orig_mod
    qdq = count_qdq_nodes(reference)
    print(f"Q/DQ nodes in the converted graph: {qdq}")
    assert qdq > 0, (
        "quantizer annotated nothing (was the graph exported with strict=True?)"
    )
    assert not any(
        "batch_norm" in str(node.target) for node in reference.graph.nodes
    ), "batch norm should be folded into the convolutions"

    # The graph has a static batch size of 16, so test in batches of 16.
    test = [x for x, _ in synthetic_loader(4, seed=2)]
    with torch.no_grad():
        y_float, y_qdq, y_int8 = (torch.cat([f(x) for x in test])
                                  for f in (model, reference, compiled))
    s_qdq, s_int8 = sqnr_db(y_float, y_qdq), sqnr_db(y_float, y_int8)
    agree = (y_float.argmax(1) == y_int8.argmax(1)).float().mean().item()
    print(f"SQNR float vs QDQ graph:      {s_qdq:.1f} dB")
    print(
        f"SQNR float vs compiled INT8:  {s_int8:.1f} dB, "
        f"top-1 agreement {agree:.0%}"
    )
    assert s_qdq > 25 and s_int8 > 25 and agree >= 0.9
    print("Chapter 13 PT2E PTQ checks passed.")
