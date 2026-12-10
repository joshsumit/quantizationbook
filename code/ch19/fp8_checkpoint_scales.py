"""Chapter 19, Listing 19.3: audit FP8 scale metadata against a BF16 reference.

The synthetic checkpoint uses a per-output-row scale. The demo tests both
dequantization conventions, then confirms that an inverse-scale field selects
the opposite interpretation. It does not infer a convention from field names.
"""
import torch


def audit_scale(weight_fp8, weight_scale, weight_bf16):
    scale = weight_scale.reshape(-1, 1)
    decoded = weight_fp8.float()
    candidate_scale = decoded * scale
    candidate_inverse = decoded / scale
    err_scale = (candidate_scale - weight_bf16).norm()
    err_inverse = (candidate_inverse - weight_bf16).norm()
    chosen = candidate_scale if err_scale < err_inverse else candidate_inverse
    assert torch.allclose(chosen, weight_bf16.float(), atol=0.01)
    return chosen, err_scale, err_inverse


def main():
    weight_bf16 = torch.tensor(
        [[0.125, -0.25, 0.5, -1.0], [0.25, -0.5, 1.0, 2.0]],
        dtype=torch.bfloat16,
    )
    weight_scale = torch.tensor([[0.25], [0.5]], dtype=torch.float32)
    weight_fp8 = (weight_bf16.float() / weight_scale).to(torch.float8_e4m3fn)

    chosen, err_scale, err_inverse = audit_scale(
        weight_fp8, weight_scale, weight_bf16
    )
    print(
        "stored scale relative errors: "
        f"{err_scale / weight_bf16.norm():.3e}, "
        f"{err_inverse / weight_bf16.norm():.3e}"
    )
    assert torch.equal(chosen, weight_bf16.float())

    inverse_metadata = weight_scale.reciprocal()
    chosen, err_scale, err_inverse = audit_scale(
        weight_fp8, inverse_metadata, weight_bf16
    )
    print(
        "inverse metadata relative errors: "
        f"{err_scale / weight_bf16.norm():.3e}, "
        f"{err_inverse / weight_bf16.norm():.3e}"
    )
    assert torch.equal(chosen, weight_bf16.float())
    print("scale convention selected by reference comparison")


if __name__ == "__main__":
    main()
