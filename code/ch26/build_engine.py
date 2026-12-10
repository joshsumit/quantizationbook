"""Chapter 26, Listing 26.3: build a strongly typed TensorRT engine from a Q/DQ
ONNX graph.

`build_engine` is the listing: the STRONGLY_TYPED network flag on TensorRT 10.x
(the major
version parsed as an integer), the default on 11.x; one optimization profile; a
4 GiB
workspace; detailed profiling verbosity; and a persistent timing cache. No
precision flag,
calibrator or per-layer override appears: the ONNX graph fixes the numerics. The
full file adds:
- every parser error, not only the first;
- several optimization profiles (`--profile` repeated);
- optional sparse weights (`BuilderFlag.SPARSE_WEIGHTS`, for 2:4-pruned weights)
and the
  hardware/version compatibility options of Table 26.7;
- checks that run without TensorRT: version parsing, the network-creation flags
and the
  min <= opt <= max rule of each profile.

Needs TensorRT 10.x or 11.x with a CUDA GPU (for example
`nvcr.io/nvidia/tensorrt:26.10-py3`).
"""

import argparse
import os
import sys


def trt_major(version):
    """'10.13.0.35' -> 10, '11.5.0' -> 11."""
    return int(version.split(".")[0])


def network_flags(major, strongly_typed_bit):
    """Creation flags: opt in to strong typing on 10.x; 11.x networks are
    always strongly typed."""
    return (1 << strongly_typed_bit) if major < 11 else 0


def parse_shape(text):
    """'16x3x224x224' -> (16, 3, 224, 224)."""
    return tuple(int(d) for d in text.lower().split("x"))


def check_profile(shapes):
    """shapes = (min, opt, max), each a tuple of the same rank with min <=
    opt <= max."""
    mn, opt, mx = shapes
    assert (
        len(mn) == len(opt) == len(mx)
    ), "min, opt and max must have the same rank"
    assert all(
        a <= b <= c for a, b, c in zip(mn, opt, mx)
    ), f"need min <= opt <= max: {shapes}"
    return shapes


def self_test():
    assert trt_major("10.13.0.35") == 10 and trt_major("11.5.0") == 11
    assert network_flags(10, 1) == 2 and network_flags(11, 1) == 0
    check_profile(((1, 3, 224, 224), (16, 3, 224, 224), (64, 3, 224, 224)))
    try:
        check_profile(((1, 3, 224, 224), (128, 3, 224, 224), (64, 3, 224, 224)))
        raise RuntimeError("opt > max was accepted")
    except AssertionError:
        pass
    assert parse_shape("64x3x224x224") == (64, 3, 224, 224)
    print("local checks: version parsing, creation flags and profile rules OK")


def build_engine(
    onnx_path,
    plan_path,
    cache_path,
    name="input",
    shapes=((1, 3, 224, 224), (16, 3, 224, 224), (64, 3, 224, 224)),
    extra_profiles=(),
    sparse=False,
    hw_compat=None,
    version_compatible=False,
):
    """Listing 26.3, plus the options of the full file (all off by default)."""
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    major = trt_major(trt.__version__)
    # The listing evaluates STRONGLY_TYPED unconditionally; reading it only on
    # 10.x keeps the
    # build working if a TensorRT 11 release drops the enum member.
    strong_bit = (
        int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        if major < 11
        else 0
    )
    network = builder.create_network(
        network_flags(major, strong_bit)
    )  # 10.x opt-in; 11 default
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(onnx_path):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX parse failed:\n  " + "\n  ".join(errors))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    old = open(cache_path, "rb").read() if os.path.exists(cache_path) else b""
    config.set_timing_cache(
        config.create_timing_cache(old), ignore_mismatch=False
    )
    for prof_shapes in (shapes, *extra_profiles):
        profile = builder.create_optimization_profile()
        profile.set_shape(name, *check_profile(prof_shapes))  # min, opt, max
        config.add_optimization_profile(profile)
    if sparse:  # only weights already in the 2:4 pattern use sparse kernels
        config.set_flag(trt.BuilderFlag.SPARSE_WEIGHTS)
    # Python names of the compatibility options: check the TensorRT "Engine
    # Compatibility"
    # pages (trtexec: --hardwareCompatibilityLevel, --versionCompatible).
    if hw_compat == "ampere+":
        config.hardware_compatibility_level = (
            trt.HardwareCompatibilityLevel.AMPERE_PLUS
        )
    elif hw_compat == "sameComputeCapability":
        config.hardware_compatibility_level = (
            trt.HardwareCompatibilityLevel.SAME_COMPUTE_CAPABILITY
        )
    if (
        version_compatible
    ):  # the loading runtime must then mark the engine trusted
        config.set_flag(trt.BuilderFlag.VERSION_COMPATIBLE)

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("engine build failed; see the TensorRT log above")
    with open(plan_path, "wb") as f:
        f.write(plan)
    with open(cache_path, "wb") as f:
        f.write(config.get_timing_cache().serialize())
    typing_mode = (
        "strongly typed flag" if major < 11 else "strongly typed by default"
    )
    print(
        f"built {plan_path} with TensorRT {trt.__version__} " f"({typing_mode})"
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--onnx")
    p.add_argument("--plan", default="model.plan")
    p.add_argument("--timing-cache", default="timing.cache")
    p.add_argument("--input-name", default="input")
    p.add_argument(
        "--profile",
        action="append",
        default=[],
        help="min,opt,max shapes, e.g. 1x3x224x224,16x3x224x224,64x3x224x224",
    )
    p.add_argument("--sparse", action="store_true")
    p.add_argument("--hw-compat", choices=["ampere+", "sameComputeCapability"])
    p.add_argument("--version-compatible", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    self_test()
    profiles = [
        tuple(parse_shape(s) for s in prof.split(",")) for prof in args.profile
    ]
    for prof in profiles:
        check_profile(prof)
    try:
        import tensorrt  # noqa: F401
    except ImportError:
        print(
            "skipped: tensorrt not installed "
            "(needs TensorRT 10.x/11.x and an NVIDIA GPU)"
        )
        return 0
    if args.dry_run:
        print("dry run: TensorRT import and arguments OK")
        return 0
    if not args.onnx:
        sys.exit("--onnx is required")
    kwargs = (
        {"shapes": profiles[0], "extra_profiles": profiles[1:]}
        if profiles
        else {}
    )
    build_engine(
        args.onnx,
        args.plan,
        args.timing_cache,
        args.input_name,
        sparse=args.sparse,
        hw_compat=args.hw_compat,
        version_compatible=args.version_compatible,
        **kwargs,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
