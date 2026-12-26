#!/usr/bin/env python3
"""Optional helper to dynamically quantize `squiz` ONNX models (FP32 -> INT8).

Requires: `pip install onnxruntime onnx`

Usage:
  python3 scripts/quantize_models.py --models-dir ~/.local/share/squiz/models
  python3 scripts/quantize_models.py --models-dir ~/.local/share/squiz/models --include-det
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process


def quantize_file(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"Missing model: {src}")
    with tempfile.TemporaryDirectory(prefix="squiz-quant-") as tmp:
        prep = Path(tmp) / f"{src.stem}_prep.onnx"
        quant_pre_process(str(src), str(prep), skip_symbolic_shape=True)
        quantize_dynamic(
            model_input=str(prep),
            model_output=str(dst),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["Conv", "MatMul", "Gemm"],
        )
    src_mb = src.stat().st_size / 1_048_576
    dst_mb = dst.stat().st_size / 1_048_576
    print(f"Quantized {src.name} ({src_mb:.2f} MiB) -> {dst.name} ({dst_mb:.2f} MiB)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Quantize squiz ONNX models to INT8")
    ap.add_argument(
        "--models-dir",
        type=Path,
        required=True,
        help="Directory containing rec.onnx (and det.onnx)",
    )
    ap.add_argument(
        "--include-det",
        action="store_true",
        help="Also quantize det.onnx -> det_int8.onnx (default: rec.onnx only)",
    )
    args = ap.parse_args()

    quantize_file(args.models_dir / "rec.onnx", args.models_dir / "rec_int8.onnx")
    if args.include_det:
        quantize_file(args.models_dir / "det.onnx", args.models_dir / "det_int8.onnx")

    print("\nDone! `squiz` automatically uses `*_int8.onnx` when present (disable via SQUIZ_QUANTIZED=0).")


if __name__ == "__main__":
    main()
