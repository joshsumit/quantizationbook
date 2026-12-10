"""Chapter 14, Listing 14.3: a PT2E QAT fine-tuning loop with batch-norm and
observer freezing.

prepare_qat_pt2e -> SGD with a cosine learning rate -> freeze batch-norm
statistics at epoch 3 -> freeze observers at epoch 4 -> convert_pt2e. The full
file adds the `freeze_bn_stats(prepared)` helper that the listing calls.

The demo fine-tunes a small Conv-BN-ReLU classifier on synthetic data (fixed
seed, a few seconds of training) with X86InductorQuantizer(is_qat=True), and
checks that the batch-norm running statistics stop moving at epoch 3, that the
fake-quant scales stop moving at epoch 4, and that the converted integer
model keeps the float model's accuracy.

As in Listing 13.1, torch 2.10 needs `torch.export.export(..., strict=True)`:
the default non-strict export lacks the `source_fn_stack` metadata that
X86InductorQuantizer matches on, and the quantizer would annotate nothing.

Run: python3 code/ch14/qat_loop.py   (about 25 s on CPU, mostly convert_pt2e)
"""

import os
import warnings

# CPU demo. convert_pt2e traces its conv-BN folding patterns once per device
# type, so a visible GPU doubles its (already ~15 s) cost; hide it.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402  (after the environment variable on purpose)
from torch.ao.quantization import disable_observer  # noqa: E402
from torch.ao.quantization.quantize_pt2e import prepare_qat_pt2e, convert_pt2e  # noqa: E402
from torch.ao.quantization.quantizer.x86_inductor_quantizer import (  # noqa: E402
    X86InductorQuantizer,
    get_default_x86_inductor_quantization_config,
)

BATCH_NORM_OPS = (
    torch.ops.aten.batch_norm.default,
    torch.ops.aten._native_batch_norm_legit.default,
    torch.ops.aten.cudnn_batch_norm.default,
)


def freeze_bn_stats(prepared):
    """Make every exported batch norm use (and stop updating) its running stats.

    An exported graph has no module.eval(); the training flag is the sixth
    argument of each batch-norm node, so flip it and regenerate the code.
    """
    for node in prepared.graph.nodes:
        if node.op == "call_function" and node.target in BATCH_NORM_OPS:
            args = list(node.args)
            args[5] = False                                   # training=False
            node.args = tuple(args)
    prepared.recompile()


def qat(model, quantizer, example_inputs, train_loader, epochs=8,
        bn_freeze_epoch=3, observer_freeze_epoch=4, lr=1e-4, on_epoch_end=None):
    graph = torch.export.export(model, example_inputs, strict=True).module()
    prepared = prepare_qat_pt2e(graph, quantizer)        # fake-quant + BN fold sim
    opt = torch.optim.SGD(prepared.parameters(), lr=lr, momentum=0.9)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for epoch in range(epochs):
        if epoch == bn_freeze_epoch:
            freeze_bn_stats(prepared)
        if epoch == observer_freeze_epoch:
            prepared.apply(disable_observer)              # scales become constants
        for x, target in train_loader:
            loss = torch.nn.functional.cross_entropy(prepared(x), target)
            opt.zero_grad()
            loss.backward()                               # STE through fake-quant
            opt.step()
        sched.step()
        if on_epoch_end is not None:                      # demo instrumentation
            on_epoch_end(epoch, prepared)
    return convert_pt2e(prepared)                         # static integer model


# --- Demo -------------------------------------------------------------------

BATCH = 32          # torch.export fixes the batch size, so every batch has 32


class TinyNet(torch.nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.body = torch.nn.Sequential(
            torch.nn.Conv2d(1, 8, 3, padding=1), torch.nn.BatchNorm2d(8), torch.nn.ReLU(),
            torch.nn.Conv2d(8, 16, 3, padding=1), torch.nn.BatchNorm2d(16), torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
        )
        self.head = torch.nn.Linear(16, num_classes)

    def forward(self, x):
        return self.head(self.body(x))


def make_dataset(num_batches, seed):
    """Class k is a bright blob in quadrant k of an 8x8 image, plus noise."""
    gen = torch.Generator().manual_seed(seed)
    batches = []
    for _ in range(num_batches):
        y = torch.randint(0, 4, (BATCH,), generator=gen)
        x = torch.randn(BATCH, 1, 8, 8, generator=gen) * 0.5
        for i, k in enumerate(y.tolist()):
            r, c = 4 * (k // 2), 4 * (k % 2)
            x[i, 0, r:r + 4, c:c + 4] += 1.0
        batches.append((x, y))
    return batches


@torch.no_grad()
def accuracy(model, loader):
    hits = sum((model(x).argmax(1) == y).sum().item() for x, y in loader)
    return hits / (len(loader) * BATCH)


def train_float(model, loader, epochs=6):
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            loss = torch.nn.functional.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()


def bn_running_vars(prepared):
    return torch.cat([b.detach().clone().flatten() for n, b in prepared.named_buffers()
                      if "running_var" in n])


def fake_quant_scales(prepared):
    return torch.cat([b.detach().clone().flatten() for n, b in prepared.named_buffers()
                      if n.endswith(".scale")])


if __name__ == "__main__":
    warnings.filterwarnings("ignore")         # torch.ao deprecation notices
    torch.manual_seed(0)
    train, test = make_dataset(16, seed=1), make_dataset(8, seed=2)

    model = TinyNet()
    train_float(model, train)
    model.eval()
    float_acc = accuracy(model, test)
    model.train()                             # export with batch norm in training mode

    snapshots = {}

    def record(epoch, prepared):
        snapshots[epoch] = (bn_running_vars(prepared), fake_quant_scales(prepared))

    quantizer = X86InductorQuantizer()
    quantizer.set_global(get_default_x86_inductor_quantization_config(is_qat=True))
    int8_model = qat(model, quantizer, (train[0][0],), train, epochs=8, lr=0.01,
                     on_epoch_end=record)

    def changed(a, b):
        return not torch.equal(a, b)

    bn = [changed(snapshots[e][0], snapshots[e - 1][0]) for e in range(1, 8)]
    sc = [changed(snapshots[e][1], snapshots[e - 1][1]) for e in range(1, 8)]
    print("BN running stats changed in epochs 1-7:   ", bn)
    print("fake-quant scales changed in epochs 1-7:  ", sc)
    assert bn[:2] == [True, True] and not any(bn[2:])     # frozen from epoch 3
    assert sc[:3] == [True, True, True] and not any(sc[3:])  # frozen from epoch 4

    targets = [str(n.target) for n in int8_model.graph.nodes]
    assert any("quantize_per_tensor" in t for t in targets), "no Q/DQ nodes"
    assert not any("batch_norm" in t for t in targets), "batch norm not folded"

    int8_acc = accuracy(int8_model, test)
    print(f"test accuracy: float {float_acc:.3f}, QAT int8 {int8_acc:.3f}")
    assert float_acc > 0.9 and int8_acc >= float_acc - 0.03
    print("Chapter 14 QAT loop checks passed.")
