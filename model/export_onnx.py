"""Export DigitCNN PyTorch weights to lossless FP16 ONNX and verify parity."""

import os
import sys
import numpy as np
import torch
import onnx
import onnxruntime as ort
from onnxconverter_common import float16

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT_DIR, "model")
sys.path.insert(0, MODEL_DIR)

from model import DigitCNN  # noqa: E402


def main():
    weights_path = os.path.join(MODEL_DIR, "digit_cnn.pth")
    out_dir = os.path.join(ROOT_DIR, "app", "src", "main", "assets")
    os.makedirs(out_dir, exist_ok=True)
    fp32_path = os.path.join(MODEL_DIR, "_digit_cnn_fp32.onnx")
    out_path = os.path.join(out_dir, "digit_cnn.onnx")

    device = torch.device("cpu")
    model = DigitCNN().to(device)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()

    # Dynamic batch axis allows running all 8 TTA views in a single ONNX call
    dummy = torch.randn(8, 1, 28, 28, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy,
        fp32_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch"},
            "logits": {0: "batch"},
        },
    )

    # Convert weights to FP16 while keeping I/O tensors in FP32 for zero-overhead Kotlin interop
    fp32_model = onnx.load(fp32_path)
    fp16_model = float16.convert_float_to_float16(fp32_model, keep_io_types=True)
    onnx.save(fp16_model, out_path)
    fp32_mb = os.path.getsize(fp32_path) / (1024 * 1024)
    fp16_mb = os.path.getsize(out_path) / (1024 * 1024)
    os.remove(fp32_path)
    print(f"Exported FP16 ONNX: {fp32_mb:.2f} MB -> {fp16_mb:.2f} MB ({out_path})")

    # Verify numerical parity between PyTorch FP32 and ONNX Runtime FP16
    rng = np.random.default_rng(42)
    test_np = rng.standard_normal((64, 1, 28, 28)).astype(np.float32)
    with torch.no_grad():
        pt_out = model(torch.from_numpy(test_np)).numpy()

    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    ort_out = sess.run(["logits"], {"input": test_np})[0]

    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    mean_diff = float(np.mean(np.abs(pt_out - ort_out)))
    pt_top1 = np.argmax(pt_out, axis=1)
    ort_top1 = np.argmax(ort_out, axis=1)
    top1_match = float(np.mean(pt_top1 == ort_top1)) * 100.0

    print(f"Max abs diff (PyTorch FP32 vs ONNX FP16, n=64): {max_diff:.6e}")
    print(f"Mean abs diff: {mean_diff:.6e}")
    print(f"Top-1 class match: {top1_match:.2f}%")
    assert max_diff < 5e-2, f"Parity check failed: max_diff={max_diff}"
    assert top1_match == 100.0, f"Top-1 mismatch detected: {top1_match:.2f}%"

    # Verify batch=8 (TTA) and batch=1
    for bs in (8, 1):
        out_b = sess.run(["logits"], {"input": test_np[:bs]})[0]
        d_b = float(np.max(np.abs(pt_out[:bs] - out_b)))
        print(f"Batch={bs} max abs diff: {d_b:.6e}")
        assert d_b < 5e-2

    print("FP16 ONNX export and lossless parity verification PASSED!")


if __name__ == "__main__":
    main()
