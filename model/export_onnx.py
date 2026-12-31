"""Export DigitCNN PyTorch weights to ONNX and verify numerical parity."""

import os
import sys
import numpy as np
import torch
import onnxruntime as ort

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT_DIR, "model")
sys.path.insert(0, MODEL_DIR)

from model import DigitCNN  # noqa: E402


def main():
    weights_path = os.path.join(MODEL_DIR, "digit_cnn.pth")
    out_dir = os.path.join(ROOT_DIR, "app", "src", "main", "assets")
    os.makedirs(out_dir, exist_ok=True)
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
        out_path,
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

    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Exported {out_path} ({size_mb:.2f} MB)")

    # Verify numerical parity between PyTorch and ONNX Runtime on random batch of 8
    rng = np.random.default_rng(42)
    test_np = rng.standard_normal((8, 1, 28, 28)).astype(np.float32)
    with torch.no_grad():
        pt_out = model(torch.from_numpy(test_np)).numpy()

    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    ort_out = sess.run(["logits"], {"input": test_np})[0]

    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    print(f"Max abs diff (PyTorch vs ONNX, batch=8): {max_diff:.6e}")
    assert max_diff < 1e-3, f"Parity check failed: max_diff={max_diff}"

    # Also verify single-image batch=1 works with dynamic axis
    ort_single = sess.run(["logits"], {"input": test_np[:1]})[0]
    single_diff = float(np.max(np.abs(pt_out[:1] - ort_single)))
    print(f"Max abs diff (PyTorch vs ONNX, batch=1): {single_diff:.6e}")
    assert single_diff < 1e-3, f"Single parity check failed: {single_diff}"

    print("ONNX export and parity verification PASSED!")


if __name__ == "__main__":
    main()
