"""Chapter 1, Listing 1.2 -- the batch size at which weight-only decode stops
being memory-bound.

A decode GEMM at batch B performs 2 FLOPs per weight per request, so its
arithmetic intensity is 2B / (bytes per weight). The roofline bound is
min(P, I * bandwidth); the kernel leaves the bandwidth slope at I = P / bandwidth
(the ridge point). The demo reproduces Chapter 1's ridge-point table (Table 1.1)
and the crossover batches for W16A16, W8A16 and W4A16 on the H100 (295, 148
and 74). Weight-only kernels compute in FP16, so the FP16 peak is the roof.
"""


def attainable_tflops(batch, bytes_per_weight, peak_tflops, bw_tbs):
    """Roofline bound for a decode GEMM: 2 FLOPs per weight per request."""
    intensity = 2 * batch / bytes_per_weight          # FLOP per byte
    return min(peak_tflops, intensity * bw_tbs)


def crossover_batch(bytes_per_weight, peak_tflops, bw_tbs):
    """Batch at which the intensity reaches the ridge point P / bandwidth."""
    ridge = peak_tflops / bw_tbs                      # FLOP per byte
    return ridge * bytes_per_weight / 2


# Datasheet figures: dense FP16 and FP8 tensor-core TFLOP/s, HBM TB/s.
GPUS = {
    "V100": (125, None, 0.9),
    "A100": (312, None, 2.039),
    "H100": (989.5, 1979, 3.35),  # half the sparse 1,979 FP16
    "B200": (2250, 4500, 8.0),
}


def main():
    print("GPU   FP16 ridge  FP8 ridge  (FLOP/byte)")
    ridges = {}
    for name, (p16, p8, bw) in GPUS.items():
        r16 = round(p16 / bw)
        r8 = round(p8 / bw) if p8 else None
        ridges[name] = (r16, r8)
        print(f"{name:5s} {r16:8d}   {r8 if r8 else '-':>8}")
    assert ridges == {"V100": (139, None), "A100": (153, None),
                      "H100": (295, 591), "B200": (281, 562)}

    # Listing 1.2 as printed in the book.
    print()
    for name, bpw in [("W16A16", 2), ("W8A16", 1), ("W4A16", 0.5)]:
        b = crossover_batch(bpw, 989.5, 3.35)
        print(f"{name}: memory-bound below batch {b:5.1f}")

    b16, b8, b4 = (crossover_batch(x, 989.5, 3.35) for x in (2, 1, 0.5))
    assert (round(b16), round(b8), round(b4)) == (295, 148, 74)

    # Below the crossover, W4A16 delivers 4x the FP16 throughput bound;
    # at and above the FP16 crossover both sit on the same compute roof.
    for batch in (1, 16, 64):
        ratio = (attainable_tflops(batch, 0.5, 989.5, 3.35)
                 / attainable_tflops(batch, 2, 989.5, 3.35))
        assert abs(ratio - 4.0) < 1e-12
    assert attainable_tflops(296, 0.5, 989.5, 3.35) == 989.5
    assert attainable_tflops(296, 2, 989.5, 3.35) == 989.5
    print("All checks passed.")


if __name__ == "__main__":
    main()
