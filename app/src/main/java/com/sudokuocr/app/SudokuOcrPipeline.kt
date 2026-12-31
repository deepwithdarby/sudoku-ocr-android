package com.sudokuocr.app

import android.graphics.Bitmap
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * Faithful native Kotlin + OpenCV 4.10 port of backend/ocr.py:
 *  - Stage 1: Resize (800..2000 px long side)
 *  - Stage 2: 5-strategy grid detection cascade
 *  - Stage 3: Perspective warp -> 450x450
 *  - Stage 4: Cell extraction (81 cells, 40x40, CELL_MARGIN = 5)
 *  - Stage 5: 12-candidate binarisation (6 raw + 6 CLAHE)
 *  - Gate 1 : Blank detection: non-blank = S1 AND (S2 OR S3)
 *  - Layer 1: DigitCNN 8-pass TTA inference (ONNX Runtime Mobile)
 *  - Layer 2: Self-supervised template re-scoring (TM_CCOEFF_NORMED)
 *  - Layer 3: 6-pass Sudoku constraint correction
 */
object SudokuOcrPipeline {

    private const val GRID_SIZE = 450
    private const val CELL_SIZE = GRID_SIZE / 9 // 50 px
    private const val CELL_MARGIN = 5            // -> 40x40 px inner crops
    private const val MIN_AREA_RATIO = 0.008
    private const val MIN_DIM = 3
    private const val MAX_ASPECT = 6.0
    private const val CONF_HIGH = 0.60f
    private const val CONF_LOW = 0.18f

    data class OcrResult(
        val board: IntArray,
        val digitCount: Int,
        val elapsedMs: Long,
        val stages: LinkedHashMap<String, Bitmap>
    )

    private data class CellMeta(
        var digit: Int = 0,
        var conf: Float = 0f,
        var runnerUp: Int = 0,
        var source: String = "blank",
        var allProbs: FloatArray = FloatArray(10)
    )

    private data class ContourResult(
        val valid: Boolean,
        val bbox: Rect?
    )

    fun run(bitmap: Bitmap, classifier: DigitClassifier): OcrResult {
        val t0 = System.currentTimeMillis()

        val rgba = Mat()
        Utils.bitmapToMat(bitmap, rgba)
        val bgrFull = Mat()
        Imgproc.cvtColor(rgba, bgrFull, Imgproc.COLOR_RGBA2BGR)
        rgba.release()

        // Stage 1: Resize to [800, 2000] on long side
        val img = resizeForDetection(bgrFull)
        if (img !== bgrFull) bgrFull.release()

        val gray = Mat()
        Imgproc.cvtColor(img, gray, Imgproc.COLOR_BGR2GRAY)

        // Stage 2: 5-strategy grid detection cascade
        val corners = findGridCorners(gray)

        // Stage 3: Perspective warp -> 450x450
        val warped = warpGrid(gray, corners)

        // Stage 4: Extract 81 inner crops (40x40 each)
        val cells = extractCells(warped)

        // Layer 1 + 2 + 3: Blank gate, TTA CNN, templates, 6-pass constraint fix
        val board = classifyCnn(cells, classifier)

        // Build stage preview bitmaps for UI inspection
        val stages = LinkedHashMap<String, Bitmap>()
        stages["Detected"] = matToBitmap(drawDetectedGrid(img, corners))
        stages["Warped"] = matToBitmap(warped)
        stages["Threshold"] = matToBitmap(buildThresholdPreview(gray))
        stages["Binary Grid"] = matToBitmap(buildBinaryGrid(cells))
        stages["Grayscale"] = matToBitmap(gray)

        // Cleanup
        for (c in cells) c.release()
        warped.release()
        gray.release()
        img.release()

        val elapsed = System.currentTimeMillis() - t0
        return OcrResult(
            board = board,
            digitCount = board.count { it != 0 },
            elapsedMs = elapsed,
            stages = stages
        )
    }

    // ── Stage 1 ───────────────────────────────────────────────────────────────

    private fun resizeForDetection(src: Mat): Mat {
        val h = src.rows()
        val w = src.cols()
        val longSide = max(h, w)
        return when {
            longSide < 800 -> {
                val s = 800.0 / longSide
                Mat().also {
                    Imgproc.resize(src, it, Size(w * s, h * s), 0.0, 0.0, Imgproc.INTER_CUBIC)
                }
            }
            longSide > 2000 -> {
                val s = 2000.0 / longSide
                Mat().also {
                    Imgproc.resize(src, it, Size(w * s, h * s), 0.0, 0.0, Imgproc.INTER_AREA)
                }
            }
            else -> src
        }
    }

    // ── Stage 2: 5-strategy grid detection cascade ────────────────────────────

    private fun orderCorners(pts: Array<Point>): Array<Point> {
        var tl = pts[0]
        var br = pts[0]
        var tr = pts[0]
        var bl = pts[0]
        var minSum = Double.POSITIVE_INFINITY
        var maxSum = Double.NEGATIVE_INFINITY
        var minDiff = Double.POSITIVE_INFINITY
        var maxDiff = Double.NEGATIVE_INFINITY

        for (p in pts) {
            val s = p.x + p.y
            val d = p.y - p.x
            if (s < minSum) { minSum = s; tl = p }
            if (s > maxSum) { maxSum = s; br = p }
            if (d < minDiff) { minDiff = d; tr = p }
            if (d > maxDiff) { maxDiff = d; bl = p }
        }
        return arrayOf(tl, tr, br, bl)
    }

    private fun quadScore(quad: Array<Point>?, rows: Int, cols: Int): Double {
        if (quad == null || quad.size != 4) return -1.0
        val mat = MatOfPoint2f(*quad)
        val area = Imgproc.contourArea(mat)
        mat.release()
        val imgArea = rows.toDouble() * cols.toDouble()
        if (area < imgArea * 0.10) return -1.0

        val rect = orderCorners(quad)
        val w = (hypot(rect[1].x - rect[0].x, rect[1].y - rect[0].y) +
            hypot(rect[2].x - rect[3].x, rect[2].y - rect[3].y)) / 2.0
        val h = (hypot(rect[3].x - rect[0].x, rect[3].y - rect[0].y) +
            hypot(rect[2].x - rect[1].x, rect[2].y - rect[1].y)) / 2.0
        if (w < 10.0 || h < 10.0) return -1.0

        val aspect = min(w, h) / max(w, h)
        return (area / imgArea) * 0.4 + aspect * 0.6
    }

    private fun largestQuad(thresh: Mat): Array<Point>? {
        val k = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0))
        val dilated = Mat()
        Imgproc.dilate(thresh, dilated, k)
        k.release()

        val cnts = ArrayList<MatOfPoint>()
        val hierarchy = Mat()
        Imgproc.findContours(dilated, cnts, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)
        hierarchy.release()
        dilated.release()

        if (cnts.isEmpty()) return null
        val imgArea = thresh.rows().toDouble() * thresh.cols().toDouble()
        cnts.sortByDescending { Imgproc.contourArea(it) }

        var result: Array<Point>? = null
        val epsList = doubleArrayOf(0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10)
        for (cnt in cnts) {
            if (Imgproc.contourArea(cnt) < imgArea * 0.10) break
            val cnt2f = MatOfPoint2f(*cnt.toArray())
            val peri = Imgproc.arcLength(cnt2f, true)
            for (eps in epsList) {
                val approx = MatOfPoint2f()
                Imgproc.approxPolyDP(cnt2f, approx, eps * peri, true)
                val pts = approx.toArray()
                approx.release()
                if (pts.size == 4) {
                    result = pts
                    break
                }
            }
            cnt2f.release()
            if (result != null) break
        }
        for (c in cnts) c.release()
        return result
    }

    private fun strategyThresh(gray: Mat, method: String): Array<Point>? {
        val blr = Mat()
        Imgproc.GaussianBlur(gray, blr, Size(5.0, 5.0), 0.0)
        val t = Mat()
        when (method) {
            "ag" -> Imgproc.adaptiveThreshold(
                blr, t, 255.0, Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C,
                Imgproc.THRESH_BINARY_INV, 11, 2.0
            )
            "am" -> Imgproc.adaptiveThreshold(
                blr, t, 255.0, Imgproc.ADAPTIVE_THRESH_MEAN_C,
                Imgproc.THRESH_BINARY_INV, 15, 3.0
            )
            else -> Imgproc.threshold(
                blr, t, 0.0, 255.0,
                Imgproc.THRESH_BINARY_INV or Imgproc.THRESH_OTSU
            )
        }
        blr.release()
        val quad = largestQuad(t)
        t.release()
        return quad
    }

    private fun strategyMorph(gray: Mat): Array<Point>? {
        val blr = Mat()
        Imgproc.GaussianBlur(gray, blr, Size(3.0, 3.0), 0.0)
        val b = Mat()
        Imgproc.threshold(blr, b, 0.0, 255.0, Imgproc.THRESH_BINARY_INV or Imgproc.THRESH_OTSU)
        blr.release()

        val h = max(1, b.rows() / 3)
        val w = max(1, b.cols() / 3)
        val hk = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(w.toDouble(), 1.0))
        val vk = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(1.0, h.toDouble()))
        val horiz = Mat()
        val vert = Mat()
        Imgproc.morphologyEx(b, horiz, Imgproc.MORPH_OPEN, hk)
        Imgproc.morphologyEx(b, vert, Imgproc.MORPH_OPEN, vk)
        val lines = Mat()
        Core.add(horiz, vert, lines)
        val dk = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(5.0, 5.0))
        val dilated = Mat()
        Imgproc.dilate(lines, dilated, dk, Point(-1.0, -1.0), 2)

        hk.release(); vk.release(); dk.release()
        horiz.release(); vert.release(); lines.release(); b.release()

        val quad = largestQuad(dilated)
        dilated.release()
        return quad
    }

    private fun strategyHough(gray: Mat): Array<Point>? {
        val blr = Mat()
        Imgproc.GaussianBlur(gray, blr, Size(5.0, 5.0), 0.0)
        val edges = Mat()
        Imgproc.Canny(blr, edges, 30.0, 80.0)
        blr.release()

        val lines = Mat()
        Imgproc.HoughLines(edges, lines, 1.0, PI / 180.0, 100)
        edges.release()

        if (lines.rows() < 4) {
            lines.release()
            return null
        }

        val hl = ArrayList<Pair<Double, Double>>()
        val vl = ArrayList<Pair<Double, Double>>()
        val limit = min(40, lines.rows())
        for (i in 0 until limit) {
            val data = lines.get(i, 0) ?: continue
            val r = data[0]
            val t = data[1]
            if (abs(cos(t)) < 0.3) hl.add(r to t)
            else if (abs(sin(t)) < 0.3) vl.add(r to t)
        }
        lines.release()

        if (hl.size < 2 || vl.size < 2) return null
        hl.sortBy { it.first }
        vl.sortBy { it.first }

        val pts = ArrayList<Point>(4)
        for ((r1, t1) in listOf(hl.first(), hl.last())) {
            for ((r2, t2) in listOf(vl.first(), vl.last())) {
                val a1 = cos(t1); val b1 = sin(t1)
                val a2 = cos(t2); val b2 = sin(t2)
                val det = a1 * b2 - a2 * b1
                if (abs(det) < 1e-6) continue
                val x = (r1 * b2 - r2 * b1) / det
                val y = (a1 * r2 - a2 * r1) / det
                pts.add(Point(x, y))
            }
        }
        return if (pts.size == 4) pts.toTypedArray() else null
    }

    private fun findGridCorners(gray: Mat): Array<Point> {
        val candidates = ArrayList<Array<Point>>(5)
        for (m in listOf("ag", "am", "otsu")) {
            strategyThresh(gray, m)?.let { candidates.add(it) }
        }
        strategyMorph(gray)?.let { candidates.add(it) }
        strategyHough(gray)?.let { candidates.add(it) }

        val rows = gray.rows()
        val cols = gray.cols()
        val fallback = arrayOf(
            Point(0.0, 0.0),
            Point(cols.toDouble(), 0.0),
            Point(cols.toDouble(), rows.toDouble()),
            Point(0.0, rows.toDouble())
        )
        if (candidates.isEmpty()) return fallback

        var best: Array<Point>? = null
        var bestScore = -1.0
        for (q in candidates) {
            val s = quadScore(q, rows, cols)
            if (s > bestScore) {
                bestScore = s
                best = q
            }
        }
        return if (best != null && bestScore >= 0.0) best else fallback
    }

    // ── Stage 3: Perspective Warp ─────────────────────────────────────────────

    private fun warpGrid(gray: Mat, corners: Array<Point>): Mat {
        val rect = orderCorners(corners)
        val src = MatOfPoint2f(*rect)
        val maxIdx = (GRID_SIZE - 1).toDouble()
        val dst = MatOfPoint2f(
            Point(0.0, 0.0),
            Point(maxIdx, 0.0),
            Point(maxIdx, maxIdx),
            Point(0.0, maxIdx)
        )
        val transform = Imgproc.getPerspectiveTransform(src, dst)
        val warped = Mat()
        Imgproc.warpPerspective(gray, warped, transform, Size(GRID_SIZE.toDouble(), GRID_SIZE.toDouble()))
        src.release(); dst.release(); transform.release()
        return warped
    }

    // ── Stage 4: Cell Extraction ──────────────────────────────────────────────

    private fun extractCells(warped: Mat): List<Mat> {
        val cells = ArrayList<Mat>(81)
        for (row in 0 until 9) {
            for (col in 0 until 9) {
                val x1 = col * CELL_SIZE + CELL_MARGIN
                val y1 = row * CELL_SIZE + CELL_MARGIN
                val size = CELL_SIZE - CELL_MARGIN * 2
                val roi = Rect(x1, y1, size, size)
                cells.add(Mat(warped, roi).clone())
            }
        }
        return cells
    }

    // ── Stage 5: 12-candidate Binarisation ────────────────────────────────────

    private fun binarise(cell: Mat, method: String): Mat {
        val blr = Mat()
        Imgproc.GaussianBlur(cell, blr, Size(3.0, 3.0), 0.0)
        val b = Mat()
        when (method) {
            "a2" -> Imgproc.adaptiveThreshold(
                blr, b, 255.0, Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C,
                Imgproc.THRESH_BINARY_INV, 15, 2.0
            )
            "a4" -> Imgproc.adaptiveThreshold(
                blr, b, 255.0, Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C,
                Imgproc.THRESH_BINARY_INV, 15, 4.0
            )
            "a6" -> Imgproc.adaptiveThreshold(
                blr, b, 255.0, Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C,
                Imgproc.THRESH_BINARY_INV, 11, 6.0
            )
            "otsu" -> Imgproc.threshold(
                blr, b, 0.0, 255.0,
                Imgproc.THRESH_BINARY_INV or Imgproc.THRESH_OTSU
            )
            "otsu_inv" -> Imgproc.threshold(
                blr, b, 0.0, 255.0,
                Imgproc.THRESH_BINARY or Imgproc.THRESH_OTSU
            )
            else -> Imgproc.threshold(
                blr, b, 127.0, 255.0,
                Imgproc.THRESH_BINARY_INV
            )
        }
        blr.release()

        // Polarity check: border ring should be background (black)
        val h = b.rows()
        val w = b.cols()
        val bw = max(2, min(5, h / 6))
        val bytes = ByteArray(h * w)
        b.get(0, 0, bytes)
        var borderSum = 0L
        var borderCount = 0
        for (r in 0 until h) {
            for (c in 0 until w) {
                if (r < bw || r >= h - bw || c < bw || c >= w - bw) {
                    borderSum += bytes[r * w + c].toInt() and 0xFF
                    borderCount++
                }
            }
        }
        if (borderCount > 0 && borderSum.toDouble() / borderCount > 100.0) {
            Core.bitwise_not(b, b)
        }

        // Remove isolated noise pixels
        val k = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(2.0, 2.0))
        val opened = Mat()
        Imgproc.morphologyEx(b, opened, Imgproc.MORPH_OPEN, k)
        k.release()
        b.release()

        // >55% foreground is impossible for a digit cell
        val total = opened.rows() * opened.cols()
        if (Core.countNonZero(opened).toDouble() / total > 0.55) {
            opened.setTo(Scalar(0.0))
        }
        return opened
    }

    private fun binScore(b: Mat): Double {
        val ca = b.rows().toDouble() * b.cols().toDouble()
        val k = Mat.ones(2, 2, CvType.CV_8U)
        val eroded = Mat()
        Imgproc.erode(b, eroded, k)
        k.release()

        val cnts = ArrayList<MatOfPoint>()
        val hierarchy = Mat()
        Imgproc.findContours(eroded, cnts, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)
        hierarchy.release()
        eroded.release()

        var maxArea = 0.0
        for (c in cnts) {
            val a = Imgproc.contourArea(c)
            if (a >= ca * MIN_AREA_RATIO && a > maxArea) {
                maxArea = a
            }
            c.release()
        }
        return if (maxArea > 0.0) min(maxArea / ca, 0.5) else 0.0
    }

    private fun bestBinarise(cell: Mat): Mat {
        val clahe = Imgproc.createCLAHE(2.0, Size(4.0, 4.0))
        val claheCell = Mat()
        clahe.apply(cell, claheCell)

        var bestB: Mat? = null
        var bestS = -1.0
        val methods = arrayOf("a2", "a4", "a6", "otsu", "otsu_inv", "fixed")

        for (src in arrayOf(cell, claheCell)) {
            for (m in methods) {
                try {
                    val cand = binarise(src, m)
                    val s = binScore(cand)
                    if (s > bestS) {
                        bestB?.release()
                        bestB = cand
                        bestS = s
                    } else {
                        cand.release()
                    }
                } catch (_: Exception) {
                }
            }
        }
        claheCell.release()

        if (bestB == null) {
            bestB = Mat()
            Imgproc.threshold(cell, bestB, 127.0, 255.0, Imgproc.THRESH_BINARY_INV)
        }
        return bestB
    }

    // ── Gate 1: Blank Detection  is_blank = NOT(S1 AND (S2 OR S3)) ────────────

    private fun contrastSignal(cell: Mat): Boolean {
        val h = cell.rows()
        val w = cell.cols()
        val mh = max(1, h / 7)
        val mw = max(1, w / 7)
        val inner = Mat(cell, Rect(mw, mh, w - 2 * mw, h - 2 * mh))
        val rows = inner.rows()
        val cols = inner.cols()
        val total = rows * cols
        if (total <= 0) {
            inner.release()
            return false
        }
        val bytes = ByteArray(total)
        inner.get(0, 0, bytes)
        inner.release()

        var sum = 0.0
        for (i in 0 until total) sum += (bytes[i].toInt() and 0xFF)
        val mean = sum / total
        val darkThresh = mean * 0.72
        var darkCount = 0
        for (i in 0 until total) {
            if ((bytes[i].toInt() and 0xFF) < darkThresh) darkCount++
        }
        return (darkCount.toDouble() / total) > 0.030
    }

    private fun contourSignal(binary: Mat, requireMinHeight: Boolean): ContourResult {
        val ch = binary.rows()
        val cw = binary.cols()
        val ca = ch.toDouble() * cw.toDouble()
        val k = Mat.ones(2, 2, CvType.CV_8U)
        val eroded = Mat()
        Imgproc.erode(binary, eroded, k)
        k.release()

        for (src in arrayOf(eroded, binary)) {
            val cnts = ArrayList<MatOfPoint>()
            val hierarchy = Mat()
            Imgproc.findContours(src.clone(), cnts, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)
            hierarchy.release()

            var bestCnt: MatOfPoint? = null
            var bestArea = 0.0
            for (c in cnts) {
                val a = Imgproc.contourArea(c)
                if (a >= ca * MIN_AREA_RATIO && a > bestArea) {
                    bestArea = a
                    bestCnt = c
                }
            }
            if (bestCnt != null) {
                val bbox = Imgproc.boundingRect(bestCnt)
                for (c in cnts) c.release()
                val ok = bbox.width >= MIN_DIM &&
                    bbox.height >= MIN_DIM &&
                    !(bbox.width > bbox.height && bbox.width.toDouble() / max(bbox.height, 1) > MAX_ASPECT) &&
                    (!requireMinHeight || bbox.height >= ch * 0.15) &&
                    !(bbox.width > cw * 0.85 && bbox.height > ch * 0.85)
                if (ok) {
                    eroded.release()
                    return ContourResult(true, bbox)
                }
            } else {
                for (c in cnts) c.release()
            }
        }
        eroded.release()
        return ContourResult(false, null)
    }

    private fun strokeSignal(cell: Mat, bbox: Rect?): Boolean {
        if (bbox == null) return false
        val cw = cell.cols().toDouble()
        val ch = cell.rows().toDouble()
        return bbox.width >= cw * 0.06 && bbox.width <= cw * 0.92 &&
            bbox.height >= ch * 0.15 && bbox.height <= ch * 0.92
    }

    private fun isBlank(cell: Mat): Boolean {
        val binary = bestBinarise(cell)
        val s1 = contrastSignal(cell)
        val cRes = contourSignal(binary, requireMinHeight = true)
        binary.release()
        val s2 = cRes.valid
        val s3 = if (cRes.valid) strokeSignal(cell, cRes.bbox) else false
        return !(s1 && (s2 || s3))
    }

    // ── Cell preparation for DigitCNN (28x28, black digit on white bg) ────────

    private fun prepForCnn(cell: Mat): Mat {
        var binary = bestBinarise(cell)
        var cRes = contourSignal(binary, requireMinHeight = false)

        if (!cRes.valid || cRes.bbox == null) {
            val clahe = Imgproc.createCLAHE(3.0, Size(4.0, 4.0))
            val enhanced = Mat()
            clahe.apply(cell, enhanced)
            binary.release()
            binary = bestBinarise(enhanced)
            enhanced.release()
            cRes = contourSignal(binary, requireMinHeight = false)
        }

        val canvas = Mat(28, 28, CvType.CV_8UC1, Scalar(255.0))
        val bbox = cRes.bbox
        if (bbox == null) {
            val resized = Mat()
            Imgproc.resize(binary, resized, Size(20.0, 20.0), 0.0, 0.0, Imgproc.INTER_AREA)
            Core.bitwise_not(resized, resized)
            resized.copyTo(Mat(canvas, Rect(4, 4, 20, 20)))
            resized.release()
            binary.release()
            return canvas
        }

        val px = max(2, (bbox.width * 0.20).toInt())
        val py = max(2, (bbox.height * 0.20).toInt())
        val x1 = max(0, bbox.x - px)
        val y1 = max(0, bbox.y - py)
        val x2 = min(binary.cols(), bbox.x + bbox.width + px)
        val y2 = min(binary.rows(), bbox.y + bbox.height + py)
        val crop = if (x2 > x1 && y2 > y1) {
            Mat(binary, Rect(x1, y1, x2 - x1, y2 - y1))
        } else {
            binary
        }

        val dh = crop.rows()
        val dw = crop.cols()
        val scale = 20.0 / max(dh, dw)
        val nw = max(1, min(28, (dw * scale).toInt()))
        val nh = max(1, min(28, (dh * scale).toInt()))

        val resized = Mat()
        Imgproc.resize(crop, resized, Size(nw.toDouble(), nh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        Core.bitwise_not(resized, resized)

        val top = (28 - nh) / 2
        val left = (28 - nw) / 2
        resized.copyTo(Mat(canvas, Rect(left, top, nw, nh)))

        resized.release()
        if (crop !== binary) crop.release()
        binary.release()
        return canvas
    }

    // ── Layer 1 + 2 + 3: TTA CNN, Templates, 6-pass Constraint Fix ────────────

    private fun classifyCnn(cells: List<Mat>, classifier: DigitClassifier): IntArray {
        val active = ArrayList<Int>()
        for (i in 0 until 81) {
            if (!isBlank(cells[i])) active.add(i)
        }
        if (active.isEmpty()) return IntArray(81)

        val results = IntArray(81)
        val meta = Array(81) { CellMeta() }

        // Pre-prepare 28x28 crops once for reuse in templates
        val preps = HashMap<Int, Mat>(active.size)

        // Stage A: 8-pass TTA CNN inference
        for (i in active) {
            val prep = prepForCnn(cells[i])
            preps[i] = prep
            val probs = classifier.predictTtaProbs(prep)

            // Find top 2 classes
            var bp = 0; var bc = -1f
            var sp = 0; var sc = -1f
            for (d in 0 until 10) {
                val p = probs[d]
                if (p > bc) {
                    sp = bp; sc = bc
                    bp = d; bc = p
                } else if (p > sc) {
                    sp = d; sc = p
                }
            }

            // Blank gate already confirmed digit presence -> promote best 1-9
            if (bp == 0) {
                if (sp != 0) {
                    bp = sp; bc = sc
                } else {
                    var bestD = 1; var bestP = probs[1]
                    for (d in 2..9) {
                        if (probs[d] > bestP) { bestP = probs[d]; bestD = d }
                    }
                    bp = bestD; bc = bestP
                }
            }

            val source = when {
                bc >= CONF_HIGH -> "cnn_high"
                bc >= CONF_LOW -> "cnn_low"
                else -> "cnn_uncertain"
            }
            results[i] = bp
            meta[i] = CellMeta(
                digit = bp,
                conf = bc,
                runnerUp = if (sp != 0) sp else 0,
                source = source,
                allProbs = probs
            )
        }

        // Stage B: Build Telegraph-specific templates from high-confidence cells
        val templates = HashMap<Int, ArrayList<Mat>>()
        for (d in 1..9) templates[d] = ArrayList()
        for (i in active) {
            if (meta[i].source == "cnn_high" && results[i] in 1..9) {
                val fMat = Mat()
                preps[i]!!.convertTo(fMat, CvType.CV_32F)
                templates[results[i]]!!.add(fMat)
            }
        }
        val hasTemplates = templates.values.any { it.isNotEmpty() }

        // Stage C: Template re-scoring for uncertain / low-confidence cells
        if (hasTemplates) {
            for (i in active) {
                val src = meta[i].source
                if (src == "cnn_high") continue

                val imgF = Mat()
                preps[i]!!.convertTo(imgF, CvType.CV_32F)
                var tDigit = 0
                var tScore = -1.0
                for ((digit, tmpls) in templates) {
                    for (tmpl in tmpls) {
                        val res = Mat()
                        Imgproc.matchTemplate(imgF, tmpl, res, Imgproc.TM_CCOEFF_NORMED)
                        val mm = Core.minMaxLoc(res)
                        res.release()
                        if (mm.maxVal > tScore) {
                            tScore = mm.maxVal
                            tDigit = digit
                        }
                    }
                }
                imgF.release()

                val cnnDigit = results[i]
                if (tDigit == 0 || tScore < 0.35) continue

                if (src == "cnn_uncertain") {
                    results[i] = tDigit
                    meta[i].digit = tDigit
                    meta[i].conf = tScore.toFloat()
                    meta[i].source = "template"
                    meta[i].runnerUp = cnnDigit
                } else if (src == "cnn_low" && tDigit != cnnDigit && tScore >= 0.55) {
                    results[i] = tDigit
                    meta[i].digit = tDigit
                    meta[i].conf = tScore.toFloat()
                    meta[i].source = "template_override"
                    meta[i].runnerUp = cnnDigit
                }
            }
        }

        // Cleanup template & prep Mats
        for (list in templates.values) for (m in list) m.release()
        for (m in preps.values) m.release()

        // Stage D: 6-pass Sudoku constraint correction
        return constraintFix(results, meta)
    }

    private data class FixEntry(
        val priority: Int,
        val conf: Float,
        val index: Int,
        val candidates: List<Int>
    )

    private fun isSolvable(board: IntArray): Boolean {
        if (!SudokuSolver.isConsistent(board)) return false
        return SudokuSolver.backtrack(board.copyOf())
    }

    private fun constraintFix(results: IntArray, meta: Array<CellMeta>): IntArray {
        val board = results.copyOf()
        if (isSolvable(board)) return board

        val conflicts = SudokuSolver.conflictCellSet(board)
        val toTry = ArrayList<FixEntry>(81)
        for (i in 0 until 81) {
            val m = meta[i]
            val cands = (1..9).sortedByDescending { m.allProbs[it] }
            val priority = when {
                m.source == "blank" || m.digit == 0 -> 2
                i in conflicts -> 0
                m.source == "cnn_uncertain" || m.source == "template" -> 1
                else -> 3
            }
            toTry.add(FixEntry(priority, m.conf, i, cands))
        }
        toTry.sortWith(compareBy({ it.priority }, { it.conf }))

        // Pass 2: single substitution
        for (entry in toTry) {
            if (entry.priority >= 2) continue
            val orig = board[entry.index]
            for (d in entry.candidates) {
                if (d == orig) continue
                board[entry.index] = d
                if (isSolvable(board)) return board
            }
            board[entry.index] = orig
        }

        // Pass 3: double substitution
        val conflictEntries = toTry.filter { it.priority == 0 }
        val otherEntries = toTry.filter { it.priority <= 1 }.take(12)
        for (e1 in conflictEntries) {
            val oi = board[e1.index]
            for (di in e1.candidates) {
                if (di == oi) continue
                board[e1.index] = di
                for (e2 in otherEntries) {
                    if (e2.index == e1.index) continue
                    val oj = board[e2.index]
                    for (dj in e2.candidates) {
                        if (dj == oj) continue
                        board[e2.index] = dj
                        if (isSolvable(board)) return board
                        board[e2.index] = oj
                    }
                }
                board[e1.index] = oi
            }
        }

        // Pass 4: blank recovery using valid Sudoku candidates
        for (entry in toTry) {
            if (entry.priority != 2) continue
            val valid = SudokuSolver.candidates(board, entry.index)
            for (d in valid) {
                board[entry.index] = d
                if (isSolvable(board)) return board
            }
            board[entry.index] = 0
        }

        // Pass 5: nuclear — zero out cells by ascending confidence
        val srcOrder = mapOf(
            "cnn_uncertain" to 0,
            "template" to 1,
            "cnn_low" to 2,
            "template_override" to 3,
            "cnn_high" to 4
        )
        val classified = (0 until 81)
            .filter { meta[it].source != "blank" && board[it] != 0 }
            .sortedWith(compareBy({ srcOrder[meta[it].source] ?: 5 }, { meta[it].conf }))
        val zeroed = ArrayList<Pair<Int, Int>>()
        for (i in classified) {
            zeroed.add(i to board[i])
            board[i] = 0
            if (isSolvable(board)) return board
        }

        // Pass 6: restore best-effort board for manual editing
        for ((i, orig) in zeroed) {
            if (board[i] == 0) board[i] = orig
        }
        return board
    }

    // ── Preview Helpers ───────────────────────────────────────────────────────

    private fun drawDetectedGrid(imgBgr: Mat, corners: Array<Point>): Mat {
        val draw = Mat()
        Imgproc.cvtColor(imgBgr, draw, Imgproc.COLOR_BGR2RGBA)
        val ordered = orderCorners(corners)
        val poly = MatOfPoint(*ordered)
        Imgproc.polylines(draw, listOf(poly), true, Scalar(63.0, 185.0, 80.0, 255.0), 4)
        poly.release()
        for (pt in ordered) {
            Imgproc.circle(draw, pt, 10, Scalar(248.0, 81.0, 73.0, 255.0), -1)
        }
        return draw
    }

    private fun buildThresholdPreview(gray: Mat): Mat {
        val blr = Mat()
        Imgproc.GaussianBlur(gray, blr, Size(5.0, 5.0), 0.0)
        val thr = Mat()
        Imgproc.adaptiveThreshold(
            blr, thr, 255.0, Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C,
            Imgproc.THRESH_BINARY_INV, 11, 2.0
        )
        blr.release()
        return thr
    }

    private fun buildBinaryGrid(cells: List<Mat>): Mat {
        val grid = Mat(GRID_SIZE, GRID_SIZE, CvType.CV_8UC1, Scalar(255.0))
        val targetSize = CELL_SIZE - CELL_MARGIN * 2
        for (idx in 0 until 81) {
            val row = idx / 9
            val col = idx % 9
            val x1 = col * CELL_SIZE + CELL_MARGIN
            val y1 = row * CELL_SIZE + CELL_MARGIN
            try {
                val b = bestBinarise(cells[idx])
                Core.bitwise_not(b, b)
                val resized = Mat()
                Imgproc.resize(b, resized, Size(targetSize.toDouble(), targetSize.toDouble()), 0.0, 0.0, Imgproc.INTER_NEAREST)
                resized.copyTo(Mat(grid, Rect(x1, y1, targetSize, targetSize)))
                resized.release()
                b.release()
            } catch (_: Exception) {
            }
        }
        for (i in 0..9) {
            val th = if (i % 3 == 0) 3 else 1
            val p = (i * CELL_SIZE).toDouble()
            Imgproc.line(grid, Point(p, 0.0), Point(p, GRID_SIZE.toDouble()), Scalar(0.0), th)
            Imgproc.line(grid, Point(0.0, p), Point(GRID_SIZE.toDouble(), p), Scalar(0.0), th)
        }
        return grid
    }

    private fun matToBitmap(mat: Mat): Bitmap {
        val rgba = if (mat.channels() == 1) {
            Mat().also { Imgproc.cvtColor(mat, it, Imgproc.COLOR_GRAY2RGBA) }
        } else if (mat.channels() == 3) {
            Mat().also { Imgproc.cvtColor(mat, it, Imgproc.COLOR_BGR2RGBA) }
        } else {
            mat
        }
        val bmp = Bitmap.createBitmap(rgba.cols(), rgba.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(rgba, bmp)
        if (rgba !== mat) rgba.release()
        return bmp
    }
}
