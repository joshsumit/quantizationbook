# Code notes, writer e (Chapters 25–26, Part V)

All files pass `python3 -m py_compile` and `code/run_all.sh ch24 ch25` (12 passed, 0 failed). None of the vendor SDKs is installed here: AIMET, qai_hub, QAIRT/QNN, TensorRT, ModelOpt, TensorRT-LLM, tritonclient and Polygraphy are all missing, and there is no CUDA GPU. Nothing was installed. Each file imports its vendor modules inside `main()` or inside the listing function. It always runs the vendor-independent checks and asserts first. If the SDK is missing, it prints `skipped: <module> not installed (needs …)` and exits 0. Every vendor file accepts `--dry-run`. `onnx` 1.x and `onnxruntime` turned out to be installed, so the ONNX checks run; without `onnx` they print a skip message.

The vendor code follows the APIs exactly as the chapters show them. Calls that go beyond the excerpts carry a comment naming the doc to check: AdaRound import path and `set_and_freeze_param_encodings`, AI Hub profile keys, `get_onnx_bytes_and_metadata` arguments, TensorRT `HardwareCompatibilityLevel`/`VERSION_COMPATIBLE` Python names, `parser.num_errors`, `is_model_ready`, and the LPBQ `bw`/`compressed_bw` semantics. None of the vendor paths was executed. Run them on a GPU host before publication: AIMET on a CUDA workstation, the NVIDIA files in the NGC containers named in Ch25.

| File | Status | Runtime | What runs without the SDK |
|---|---|---|---|
| code/ch25/aimet_ptq.py | runs; AIMET part skipped | 0.1 s | Encodings reader (1.0.0 and 0.6.1) and the Table 25.3 triage on the chapter sample. Recomputes S = 0.0290196 and offset −79, and the converter-only example S = 0.255 with ≈24 codes |
| code/ch25/aimet_lpbq.py | runs; AIMET part skipped | 0.1 s | NumPy LPBQ: s ≤ 16, the INT4×s expansion stays in INT8 ([−112, 112]), and the MSE ordering group-wise ≤ LPBQ < per-channel. Also the LPBQ encodings entry, KV 65,536 B/token and 256 MiB, 68.7 ms, and the tiles 1 MiB / 8 MiB / 512 KiB / 128 KiB ×16, 2.25 MiB double-buffered |
| code/ch25/ai_hub_loop.py | runs; qai_hub part skipped | 0.1 s | Calibration-sample checks; ops-off-NPU parser on an embedded sample profile |
| code/ch25/compare_device_sim.py | runs fully | 0.1 s | Listing 25.4 on synthetic `Result_<i>` dirs. The input-mismatch example: S = 0.018659, offset −114, pixel 128 → 6974, saturation from pixel 3 |
| code/ch26/make_calib_data.py | runs fully | 2.6 s | Listing 26.1 on a synthetic ImageFolder; npz checks; ONNX input-name check; `load_data` |
| code/ch26/calib_loader.py | runs fully | 2.6 s | Polygraphy data-loader script (re-exports `load_data`) |
| code/ch26/modelopt_ptq_cnn.py | runs; ModelOpt part skipped | 1.5 s | Q/DQ and dynamic-batch check on a fake-quant model exported with `torch.onnx.export(..., dynamo=False)` |
| code/ch26/build_engine.py | runs; TensorRT part skipped | < 0.1 s | Version parsing, creation flags, profile min ≤ opt ≤ max |
| code/ch26/run_engine.py | runs; TensorRT part skipped | 1.4 s | TensorRT → torch dtype map |
| code/ch26/triton_parity.py | runs; Triton part skipped | 1.3 s | `config.pbtxt` generator reproduces the chapter's file byte for byte; the four config rules; parity statistics |
| code/ch26/modelopt_llm_ptq.py | runs; ModelOpt part skipped | < 0.1 s | 64 KiB/token, ≈915,527 tokens in 60 GB vs 524,288 needed, 70B 140/70 GB, NVLink/PCIe ≈ 7× |
| code/ch26/audit_qdq_scales.py | runs fully (onnx present) | 0.2 s | Listing 26.7 (fixed, see below) on in-memory healthy, broken, uncalibrated, single-scale and empty graphs |

`code/ch26/calib_loader.py` is an extra file. The chapter's Polygraphy commands name it, and the manifest row of Listing 26.1 asks for it. It has its own manifest row.

## Book text changes needed

### 1. src/ch26_nvidia_deployment.md:627–643 (Listing 26.7): the median, the identical-scales test and empty graphs

The listing as printed has three bugs. I ran it verbatim on the demo graphs to confirm each one:
- **The median mixes weights and activations.** `med` is the median over all Q scales, so per-channel weight scales set it. They outnumber activation scales by hundreds to one and are 10–100× smaller. On a healthy graph (activation scales 0.05–0.4, weight scales 0.001–0.004) the listing reports "act2/Q: scale 0.4 is 164x the median (outlier range)" and "act4/Q: 123x".
- **The identical-scales test cannot fire on a real graph.** The test looks at `v[0]` of every Q node, weights included, and weight scales differ even when calibration never ran. On a graph whose activation scales are all 1.0 it stays silent and instead flags each activation as "412x the median". On a graph with one activation Q node it always fires.
- **It crashes when no scale is an initializer.** If no QuantizeLinear has its scale in an initializer (for example scales in Constant nodes, as the TorchScript exporter writes them), `np.concatenate([])` raises `ValueError: need at least one array to concatenate`.

The full file fixes all three and also reads Constant-node scales. Suggested replacement for the listing body, lines 627–643. The new body is 25 lines, so the listing stays within the 25-line limit:

Old:
```python
def audit_qdq_scales(path, tiny=1e-8, ratio=100.0):
    """Report Q/DQ scales that are zero, non-finite, tiny, or far above the median."""
    g = onnx.load(path).graph
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    scales = {}
    for n in g.node:
        if n.op_type == "QuantizeLinear" and n.input[1] in init:
            scales[n.name] = init[n.input[1]].astype(np.float64).ravel()
    med = np.median(np.concatenate(list(scales.values())))
```
New:
```python
def audit_qdq_scales(path, tiny=1e-8, ratio=100.0):
    """Report Q/DQ scales that are zero, non-finite, tiny, or far above the activation median."""
    g = onnx.load(path).graph
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    scales, acts = {}, []
    for n in g.node:
        if n.op_type == "QuantizeLinear" and n.input[1] in init:
            scales[n.name] = init[n.input[1]].astype(np.float64).ravel()
            if n.input[0] not in init and scales[n.name].size == 1:
                acts.append(float(scales[n.name][0]))          # activation, not weight
    if not acts:
        print("no activation scales in initializers (Constant nodes?)"); return
    med = np.median(acts)
```
and, at the end of the function:

Old:
```python
    if len({float(v[0]) for v in scales.values()}) == 1:
        print("all scales identical: calibration loop did not run on varied inputs")
```
New:
```python
    if len(acts) > 1 and len(set(acts)) == 1:
        print("all activation scales identical: calibration loop did not run on varied inputs")
```
Also change `the median (outlier range)` to `the activation median (outlier range)` in the `print` at line 641.

Lines 648 and 620 of the prose need no change.

### 2. Optional, src/ch26_nvidia_deployment.md:293 (Listing 26.3)
`strong = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)` runs on TensorRT 11 too. That is harmless only as long as TensorRT 11 keeps the enum member. Ch25's notes say the flag is "needed only on 10.x" but do not say whether 11 still defines it. The full file reads the member only when `major < 11`. No text change is needed unless the TensorRT 11.x Python API reference shows that the member was removed. If it was, change line 293–295 to compute `strong` inside `if major < 11`.

No other listing needed a fix. Every number attributed to the Part V listings and worked examples reproduces: Ch24 S = 0.0290196 and offset −79, 65/255 = 0.255 with ≈24 codes, S = 0.018659 with Z = 114, code 6974, pixel 3, 65,536 B/token, 256 MiB, 68.7 ms and the tile sizes; Ch25 512 calibration images, about 900,000 tokens, 140/70 GB and ≈7×.
