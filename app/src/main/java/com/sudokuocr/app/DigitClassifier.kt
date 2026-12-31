package com.sudokuocr.app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.io.Closeable
import java.nio.FloatBuffer
import kotlin.math.exp

/**
 * ONNX Runtime Mobile wrapper for the exact DigitCNN model exported from digit_cnn.pth.
 * Includes the 8-pass Test-Time Augmentation (TTA) matching backend/ocr.py.
 */
class DigitClassifier(context: Context) : Closeable {

    companion object {
        private const val MODEL_ASSET = "digit_cnn.onnx"
        private const val IMG_SIZE = 28
        private const val NUM_CLASSES = 10
        private const val TTA_PASSES = 8
        private const val CNN_MEAN = 0.8693f
        private const val CNN_STD = 0.3081f
    }

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession

    init {
        val modelBytes = context.assets.open(MODEL_ASSET).use { it.readBytes() }
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(2)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(modelBytes, opts)
    }

    /**
     * Runs 8 augmented passes of [prep28] (CV_8UC1, 28x28, black digit on white bg)
     * in a single batched ONNX call and returns averaged softmax probabilities [0..9].
     */
    fun predictTtaProbs(prep28: Mat): FloatArray {
        val augs = buildTtaViews(prep28)
        val bufferSize = TTA_PASSES * IMG_SIZE * IMG_SIZE
        val inputBuffer = FloatBuffer.allocate(bufferSize)
        val pixelBuf = ByteArray(IMG_SIZE * IMG_SIZE)

        for (aug in augs) {
            val mat28 = if (aug.rows() == IMG_SIZE && aug.cols() == IMG_SIZE) {
                aug
            } else {
                Mat().also { Imgproc.resize(aug, it, Size(28.0, 28.0), 0.0, 0.0, Imgproc.INTER_LINEAR) }
            }
            mat28.get(0, 0, pixelBuf)
            for (i in pixelBuf.indices) {
                val norm01 = (pixelBuf[i].toInt() and 0xFF) / 255.0f
                inputBuffer.put((norm01 - CNN_MEAN) / CNN_STD)
            }
            if (mat28 !== aug) mat28.release()
            if (aug !== prep28) aug.release()
        }
        inputBuffer.rewind()

        val shape = longArrayOf(TTA_PASSES.toLong(), 1L, IMG_SIZE.toLong(), IMG_SIZE.toLong())
        val avgProbs = FloatArray(NUM_CLASSES)

        OnnxTensor.createTensor(env, inputBuffer, shape).use { tensor ->
            session.run(mapOf("input" to tensor)).use { result ->
                @Suppress("UNCHECKED_CAST")
                val logitsBatch = result[0].value as Array<FloatArray>
                for (b in 0 until TTA_PASSES) {
                    val probs = softmax(logitsBatch[b])
                    for (c in 0 until NUM_CLASSES) {
                        avgProbs[c] += probs[c]
                    }
                }
            }
        }

        val inv = 1.0f / TTA_PASSES
        for (c in 0 until NUM_CLASSES) avgProbs[c] *= inv
        return avgProbs
    }

    /**
     * Exact equivalent of _TTA_AUGS in backend/ocr.py:
     * 0: identity
     * 1: rotate +6 deg (white fill)
     * 2: rotate -6 deg (white fill)
     * 3: Gaussian blur (sigma 0.5)
     * 4: sharpen
     * 5: shear +0.10 around center (white fill)
     * 6: shear -0.10 around center (white fill)
     * 7: downscale 24x24 -> upscale 28x28
     */
    private fun buildTtaViews(src: Mat): List<Mat> {
        val white = Scalar(255.0)
        val size = Size(28.0, 28.0)
        val center = Point(14.0, 14.0)

        // 1 & 2: rotations
        val rotPos = Mat().also {
            val m = Imgproc.getRotationMatrix2D(center, 6.0, 1.0)
            Imgproc.warpAffine(src, it, m, size, Imgproc.INTER_LINEAR, 0, white)
            m.release()
        }
        val rotNeg = Mat().also {
            val m = Imgproc.getRotationMatrix2D(center, -6.0, 1.0)
            Imgproc.warpAffine(src, it, m, size, Imgproc.INTER_LINEAR, 0, white)
            m.release()
        }

        // 3: slight Gaussian blur
        val blur = Mat().also {
            Imgproc.GaussianBlur(src, it, Size(3.0, 3.0), 0.5)
        }

        // 4: sharpen kernel (similar to PIL ImageFilter.SHARPEN)
        val sharp = Mat().also {
            val kernel = Mat(3, 3, CvType.CV_32F)
            kernel.put(
                0, 0,
                -0.125, -0.125, -0.125,
                -0.125,  2.0,   -0.125,
                -0.125, -0.125, -0.125
            )
            Imgproc.filter2D(src, it, -1, kernel)
            kernel.release()
        }

        // 5 & 6: affine shear +-0.10 (WARP_INVERSE_MAP matches PIL's output->input affine transform)
        val shearPos = Mat().also {
            val m = Mat(2, 3, CvType.CV_64F)
            m.put(0, 0, 1.0, 0.10, -0.10 * 14.0, 0.0, 1.0, 0.0)
            Imgproc.warpAffine(
                src, it, m, size,
                Imgproc.INTER_LINEAR or Imgproc.WARP_INVERSE_MAP,
                0, white
            )
            m.release()
        }
        val shearNeg = Mat().also {
            val m = Mat(2, 3, CvType.CV_64F)
            m.put(0, 0, 1.0, -0.10, 0.10 * 14.0, 0.0, 1.0, 0.0)
            Imgproc.warpAffine(
                src, it, m, size,
                Imgproc.INTER_LINEAR or Imgproc.WARP_INVERSE_MAP,
                0, white
            )
            m.release()
        }

        // 7: downscale 24x24 -> upscale 28x28 using Lanczos4 (matches PIL.Image.LANCZOS)
        val small = Mat()
        Imgproc.resize(src, small, Size(24.0, 24.0), 0.0, 0.0, Imgproc.INTER_LANCZOS4)
        val resampled = Mat()
        Imgproc.resize(small, resampled, size, 0.0, 0.0, Imgproc.INTER_LANCZOS4)
        small.release()

        return listOf(src, rotPos, rotNeg, blur, sharp, shearPos, shearNeg, resampled)
    }

    private fun softmax(logits: FloatArray): FloatArray {
        var maxVal = Float.NEGATIVE_INFINITY
        for (v in logits) if (v > maxVal) maxVal = v
        val out = FloatArray(logits.size)
        var sum = 0.0
        for (i in logits.indices) {
            val e = exp((logits[i] - maxVal).toDouble())
            out[i] = e.toFloat()
            sum += e
        }
        val inv = (1.0 / sum).toFloat()
        for (i in out.indices) out[i] *= inv
        return out
    }

    override fun close() {
        session.close()
    }
}
