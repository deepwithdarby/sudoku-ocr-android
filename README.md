# Sudoku OCR — Offline Native Android App

Native Kotlin Android port of [`itspriyambhattacharya/SudokuSOlver`](https://huggingface.co/spaces/itspriyambhattacharya/SudokuSOlver) (Telegraph Edition).

## Tech Stack
- **Language:** Kotlin (Android SDK 34, minSdk 24)
- **Computer Vision:** OpenCV Android `4.10.0` (exact same C++ core as Python `opencv-python-headless`)
- **OCR Model:** Custom `DigitCNN` (`digit_cnn.pth` → `digit_cnn.onnx`, verified numerically in CI)
- **Inference:** ONNX Runtime Mobile `1.19.2` (batched 8-pass TTA)
- **Solver:** Pure Kotlin Backtracking + MRV heuristic

## OCR Pipeline Parity
1. Image decode & resize (800–2000 px long side)
2. 5-strategy grid detection cascade (`adaptiveGaussian`, `adaptiveMean`, `otsu`, `morph`, `hough`)
3. Perspective warp to `450×450`
4. Cell extraction (`81` cells, `40×40` inner crop, `CELL_MARGIN = 5`)
5. 12-candidate binarisation (6 raw + 6 CLAHE `clipLimit=2.0, 4×4`)
6. Blank detection gate: `non-blank = S1 AND (S2 OR S3)`
7. `DigitCNN` 8-pass Test-Time Augmentation (`mean=0.8693, std=0.3081`)
8. Self-supervised template re-scoring (`TM_CCOEFF_NORMED`)
9. 6-pass Sudoku constraint correction

## Build (GitHub Actions)
Push to `main` (or trigger `workflow_dispatch`) to automatically:
1. Export `model/digit_cnn.pth` → `app/src/main/assets/digit_cnn.onnx` and verify PyTorch vs ONNX parity.
2. Build `app-debug.apk` (`arm64-v8a`).
3. Upload the APK as the `sudoku-ocr-debug-apk` workflow artifact.
