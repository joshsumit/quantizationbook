# Code-file pass notes: writer c (Chapters 12–16)

Environment: Python 3.12, numpy 2.x, torch 2.10.0 (CPU quantized engine `x86`). Runtimes are wall-clock on an unloaded 8-core machine. Under parallel load the PT2E files ran up to about 1.7× slower.

## Files

| File | Status | Runtime |
|---|---|---|
| `code/ch12/observers.py` (Listings 12.1–12.3) | runs | 19 s |
| `code/ch13/ptq_pt2e.py` (Listing 13.1) | runs | 13 s |
| `code/ch13/cross_layer_equalization.py` (Listing 13.2) | runs | 2 s |
| `code/ch13/bias_correction.py` (Listing 13.3) | runs | 2 s |
| `code/ch14/fake_quant_ste.py` (Listing 14.1) | runs | 2 s |
| `code/ch14/lsq.py` (Listing 14.2) | runs | 3 s |
| `code/ch14/qat_loop.py` (Listing 14.3) | runs | 21 s |
| `code/ch15/per_token_dynamic.py` (Listing 15.1) | runs | < 1 s |
| `code/ch15/quantize_dynamic.py` (Listing 15.2) | runs, including the ONNX Runtime part (see below); skipped-onnx path tested | 2 s |
| `code/ch15/sensitivity.py` (Listing 15.3) | runs | 2 s |
| `code/ch15/hawq_trace.py` (Listing 15.4) | runs | 5 s |
| `code/ch16/per_layer_sqnr.py` (Listing 16.1, plus the isolated profile) | runs | 2 s |
| `code/ch16/bisect_blocks.py` (Listing 16.2) | runs | < 1 s |

All 13 files exit 0 with passing asserts. The 15 manifest rows map to 13 files because `observers.py` covers three listings.

Environment findings:
- **`onnx` 1.23.2 and `onnxruntime` 1.32.0 are installed** in this venv, contrary to the brief. `onnxscript` is not installed, so `torch.onnx.export` is called with `dynamo=False` (the TorchScript exporter needs only `onnx`). The lazy-import skip path was tested by blocking the imports, and it prints `skipped: onnx not installed` and exits 0.
- **PT2E import path (Ch13 question).** With torch 2.10 the APIs are still available at `torch.ao.quantization.quantize_pt2e` and `torch.ao.quantization.quantizer.x86_inductor_quantizer`, so the files use that path. Each import emits a `DeprecationWarning` that points to `torchao.quantization.pt2e`. `torchao` is not installed. The chapter can keep the `torch.ao` imports. The Note at ch13:70 should say that 2.10 still accepts them with a deprecation warning (text below).
- `qat_loop.py` hides CUDA (`CUDA_VISIBLE_DEVICES=""`) before importing torch. `convert_pt2e` traces its conv-BN folding patterns once per device type, which took about 30 s with the GPU visible and about 14 s without it.

## Book text changes needed

1. **src/ch13_post_training_quantization.md:55** (Listing 13.1)
   old: `    graph = torch.export.export(model, example_inputs).module()  # ATen graph`
   new: `    graph = torch.export.export(model, example_inputs, strict=True).module()  # ATen graph`
   Why: in torch 2.10, the default non-strict `torch.export.export` no longer records the `source_fn_stack` node metadata. `X86InductorQuantizer` uses that metadata to find its Conv and Linear patterns. Without `strict=True` the quantizer annotates nothing, and `convert_pt2e` silently returns an unquantized float graph (verified: 0 Q/DQ nodes, output identical to float). With `strict=True` the graph has 13 Q/DQ nodes and an SQNR of 44 dB.

2. **src/ch13_post_training_quantization.md:65** (Listing 13.1). Insert a line before `return torch.compile(quantized)`:
   new: `    torch._inductor.config.freezing = True        # constant weights: INT8 lowering`
   Why: without Inductor freezing, `torch.compile` keeps the Q/DQ arithmetic in float and never emits INT8 kernels. That contradicts the comment "step 8: lower to INT8 kernels". With freezing on, the generated code calls `onednn.qconv_pointwise` ×2 and `onednn.qlinear_pointwise` ×1. Without it, the generated code contains no INT8 kernels.

3. **src/ch13_post_training_quantization.md:70** (Note)
   old: `Older PyTorch versions capture the graph with \`torch.export.export_for_training\`, and recent releases host \`prepare_pt2e\`, \`convert_pt2e\` and the quantizers in the \`torchao.quantization.pt2e\` package under the same names.`
   new: `Older PyTorch versions capture the graph with \`torch.export.export_for_training\`. PyTorch 2.10 still accepts the \`torch.ao.quantization\` imports shown, with a deprecation warning, and needs \`strict=True\` at export so that the quantizer can match its patterns. The maintained home of \`prepare_pt2e\`, \`convert_pt2e\` and the quantizers is the \`torchao.quantization.pt2e\` package, under the same names.`
   Why: this records the import path that works on 2.10 and the reason for `strict=True`.

4. **src/ch14_quantization_aware_training.md:228** (Listing 14.3)
   old: `    graph = torch.export.export(model, example_inputs).module()`
   new: `    graph = torch.export.export(model, example_inputs, strict=True).module()`
   Why: same as change 1. `prepare_qat_pt2e` with `X86InductorQuantizer(is_qat=True)` inserts no fake-quant nodes on a non-strict export (verified).

5. **src/ch12_calibration_and_observers.md:187** (observer table, Percentile 99.99 row)
   old: `| Percentile 99.99 | 9.32 | 0.0734 | 0.0100% | 35.2 |`
   new: `| Percentile 99.99 | 9.32 | 0.0733 | 0.0100% | 35.2 |`
   Why: α = 9.315, and 9.315 / 127 = 0.07335, which rounds to 0.0733. The table value 0.0734 came from dividing the already-rounded 9.32.

6. **src/ch12_calibration_and_observers.md:189** (observer table, Entropy row)
   old: `| Entropy (KL) | 10.56 | 0.0831 | 0.0022% | 35.1 |`
   new: `| Entropy (KL) | 10.55 | 0.0831 | 0.0022% | 35.1 |`
   Why: Listing 12.3 returns the upper edge of the chosen bin, as step 4 of the text says, which gives 10.551. The 10.56 came from the original script, which used the bin centre (10.555).

Optional, no change required:
- **ch12:128** (Listing 12.2, `num_candidates=400`). With the default 400-point grid the MSE search returns α = 9.74 (S = 0.0767, 0.0059% clipped, 35.3 dB) instead of the table's 9.69. That is the same flat minimum, but the grid is too coarse to resolve 9.69. The demo passes `num_candidates=1000`, which reproduces 9.69 / 0.0763 / 0.0062% and the 41.1 of the 100-outlier variant. The book could raise the default to 1000, or keep 400 and accept the small mismatch. The prose's "a few hundred quantize-dequantize passes" fits either choice.
- `qat_loop.py` adds one demo-only keyword argument, `on_epoch_end=None`, to `qat()`. It records BN statistics and scales after each epoch so the demo can assert the epoch-3 and epoch-4 freezes. The listing's behaviour is unchanged.
