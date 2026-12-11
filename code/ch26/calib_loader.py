"""Chapter 26, Section 'Correctness with Polygraphy': the data-loader script for

    CALIB_IMAGE_DIR=<images> polygraphy run model.onnx --onnxrt --trt \\
        --data-loader-script calib_loader.py

Polygraphy imports this file and calls `load_data()`, which yields feed dicts
preprocessed
with `PREPROCESS` from Listing 26.1 (`make_calib_data.py`), so the comparison
runs on the same
inputs as calibration and serving. Run directly, it prints the batches of a
synthetic folder.
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_calib_data import (
    load_data,
    make_synthetic_image_folder,
)  # noqa: E402,F401

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        folder = make_synthetic_image_folder(tmp, per_class=3)
        shapes = [
            feed["input"].shape for feed in load_data(folder, batch_size=4)
        ]
        assert shapes == [(4, 3, 224, 224), (2, 3, 224, 224)], shapes
        print("load_data batches:", shapes)
