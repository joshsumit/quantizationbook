# Revision e05 — Chapters 10–11

## Review findings

### Novice2

- **Fixed — Ch10 identity:** corrected the removable equal-parameter pair to
  DQ → Q; Q → DQ remains fake quantization and is not removable.
- **Fixed — Ch10 folding arithmetic:** states the unfused and folded
  accumulator scales (0.000237 and 0.0001896), unchanged per-channel weight
  codes, absorbed bias correction, and INT8 intermediate with Z = 0.
- **Fixed — Ch10 library density:** reduced the library-name list and points
  to Appendix A for tool comparisons.
- **Fixed — Ch10 graph verification:** added the ONNX Runtime
  `optimized_model_filepath` example, node-type counts, and a complete script.
  The QDQ fusion example reports six nodes before and one after its rewrite.
- **Fixed — Ch10 terminology:** defines a bottleneck block as a
  1×1 → 3×3 → 1×1 convolution block; adds forward references for GELU/SiLU.
- **Fixed for Ch10 instance — observer:** defines it as a component that
  records tensor ranges during calibration. The Ch9 first-use occurrence is
  outside this row's scope.
- **Fixed — Ch11 capability-envelope example:** adds a hypothetical support
  table, graph partitions, fallback boundaries, and a runnable byte-count
  example (1,280 bytes for LayerNorm, 5,120 for GELU, 6,400 total).
- **Fixed — Ch11 GPU vocabulary/history:** defines GPU, SM, warp, shared
  memory, Tensor Core, MMA, fragment, `wgmma`, and asynchronous copy before
  using them; moves selected ISA and generation availability into a table.
- **Fixed — Ch11 extension density:** adds availability rows for the named
  x86/Arm/NVIDIA and Qualcomm paths, with instruction semantics kept in prose.
- **Fixed — Ch11 saturation evidence:** replaces “small systematic errors”
  with the seeded result: 67.8% wrong dots, median absolute error 2,488
  overall and 5,335 among nonzero errors.
- **Fixed — Ch11 layouts/delegate/MAC count:** expands NCHW/NHWC, explains
  `nChw16c`, glosses a TFLite delegate, and separates USDOT's 16 MACs from
  SMMLA's 32.
- **Fixed — Ch11 filler:** removed the redundant checklist announcement;
  one filler sentence cut.

### Expert1

- **Fixed — BN folding pitfalls:** adds near-zero-variance channel behavior,
  per-tensor versus per-channel effects, FP16 scale overflow risk, invalid
  fold placements, and remedies.
- **Fixed — transformer recipes:** adds LayerNorm/RMSNorm → per-token
  quantize, SwiGLU (SiLU × Mul) → quantize, and quantize-on-store for KV cache.
- **Fixed — kernel microarchitecture:** compares 1×16 and 4×64 tiles, quantifies
  weight traffic as 1.00 versus 0.25 bytes/MAC, and includes a register-blocked
  VNNI kernel with runtime feature checks.
- **Fixed — DSP/NPU coverage:** adds the documented Qualcomm HVX `vrmpy` row
  and notes that a public HMX reference manual is available. The documented
  `vrmpy` row is described as four UINT8 products per lane.
- **Partially addressed — Blackwell throughput/INT4 claims:** the chapter now
  records documented FP8/FP4 availability but does not state B200/B300
  INT8-versus-FP8 throughput or claim that INT4 Tensor Core paths disappeared
  after Ada. The reviewed official material did not establish comparable
  per-GPU rates or prove that absence claim; those claims remain unverified.
- **Open cross-file issue — Hopper FP8 accumulation:** did not repeat the
  approximate 14-bit wording. The Chapter 19 statement needs an exact source
  and scope: the reviewed NVIDIA PTX material describes implementation
  precision as above half and below single precision, but does not confirm
  “about 14 bits.”

### Publisher

- **Fixed for these chapters — numbered references:** captions and prose
  references now identify the affected listings and tables by number.
- **Fixed for these chapters — spelling and line width:** American spelling
  is used; chapter code blocks and companion source files are within 80
  columns. Further Reading entries include the requested year and venue or
  Documentation label.
- **No Chapter 10/11 restructuring:** the chapter-length finding was
  book-wide; e05 added only requested material and removed the redundant
  checklist sentence.

## New sections

- **Ch10, Folding Pitfalls:** explains when BN folding can amplify or invalidate
  quantized channels and how to mitigate it.
- **Ch10, Transformer fusion recipes:** gives three deployment-oriented
  fusion patterns.
- **Ch10, ONNX Runtime graph check:** saves the optimized graph and counts
  relevant node types.
- **Ch11, Register and Cache Blocking:** shows why a 4×64 tile reuses packed
  weights better than the 1×16 example.
- **Ch11, Worked Partition and Traffic Example:** follows support-table
  constraints through graph partitioning and fallback byte costs.

## Terms and symbols for back matter

| Term or symbol | Proposed definition |
|---|---|
| Bottleneck block | A convolution block with 1×1, 3×3, then 1×1 convolutions. |
| Per-token quantization | Quantization whose scale and zero-point are selected independently for each token vector. |
| SwiGLU | Gated feed-forward operation `SiLU(gate) × value`. |
| Quantize-on-store KV cache | Quantize key/value tensors when writing them to the cache and dequantize when reading them. |
| Streaming multiprocessor (SM) | GPU execution unit that schedules thread groups and provides registers and on-chip storage. |
| Warp | Thirty-two NVIDIA CUDA threads scheduled together. |
| Shared memory | Programmer-managed on-chip storage shared by threads in a block. |
| Tensor Core | GPU matrix multiply-accumulate unit. |
| MMA | Matrix multiply-accumulate, \(D = AB + C\). |
| Fragment | A matrix tile distributed among participating threads' registers or shared-memory operands. |
| `wgmma` | Hopper warpgroup matrix-multiply-accumulate instruction family. |
| Asynchronous copy | Transfer from global to shared memory that can overlap other work; use a barrier/wait before consuming the tile. |
| Capability envelope | Set of operator, type, granularity, shape, and layout forms a target supports natively. |
| NCHW / NHWC | Tensor layouts ordered batch-channel-height-width / batch-height-width-channel. |
| `nChw16c` | Blocked layout with channels split into blocks of 16, each block innermost. |
| TFLite delegate | Backend to which TensorFlow Lite hands supported subgraphs. |
| \(s_n\) | Batch-normalization fold factor for output channel \(n\), \(\gamma_n/\sqrt{\sigma_n^2+\epsilon}\); add to Appendix C. |

## Listings and code files

| Path | Chapter / Listing | Purpose |
|---|---|---|
| `code/ch10/bn_fold_sweep.py` | Ch10 supporting numerical check | Reproduces folded/unfolded BN scale and quantization comparison. |
| `code/ch10/fold_bn.py` | Ch10 / Listing 10.1 | Folds BN into a preceding linear layer. |
| `code/ch10/gemm_epilogue.c` | Ch10 / Listing 10.2 | Fused INT8 GEMM requantization epilogue. |
| `code/ch10/fuse_qdq_gemm.py` | Ch10 / Listing 10.3 | Rewrites the supported QDQ/Gemm/ReLU graph and asserts node counts. |
| `code/ch10/inspect_ort_graph.py` | Ch10 / Listing 10.4 (new) | Saves an ONNX Runtime optimized graph and counts selected node types. |
| `code/ch11/x86_int8_lanes.py` | Ch11 / Listing 11.1 | Demonstrates `vpmaddubsw` saturation and reproduces seeded error statistics. |
| `code/ch11/dot16_vnni.c` | Ch11 / Listings 11.2 and 11.5 | Portable reference, 1×16 VNNI path, and guarded 4×64 AVX-512 VNNI path. |
| `code/ch11/unpack_int4.c` | Ch11 / Listing 11.3 | Unpacks and dequantizes signed INT4 weights. |
| `code/ch11/pack_weights_vnni.py` | Ch11 / Listing 11.4 | Packs weights into the VNNI layout and computes channel sums. |
| `code/ch11/partition_cost.py` | Ch11 / Listing 11.6 (new) | Counts conversion, operator, requantization, and boundary tensor bytes. |

## Cross-file issues

- Chapter 19's approximate Hopper FP8 accumulation precision needs a source
  and careful qualification; no matching exact figure was confirmed in the
  reviewed NVIDIA documentation.
- Chapter 19 owns the full FP8/FP4/FP6 format treatment. Ch11 avoids
  extrapolating system datasheets into per-GPU Blackwell throughput or
  post-Ada INT4 absence claims.
- Appendix C should add \(s_n\) as the BN fold factor and reconcile its
  channel-index notation; no shared appendix was edited.
- Appendix A should retain the toolchain comparisons referenced by Ch10.
- The observer first-use definition in Ch9 and global publisher findings
  outside Ch10–11 remain for their assigned editors.

## Word counts

| Chapter | Before e05 | After e05 |
|---|---:|---:|
| Ch10 | 3,273 | 3,375 |
| Ch11 | 3,803 | 4,449 |
