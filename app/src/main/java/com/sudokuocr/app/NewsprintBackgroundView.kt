package com.sudokuocr.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Shader
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View
import kotlin.random.Random

/**
 * Procedural high-DPI vintage newsprint background matching the reference design:
 *  - Warm aged paper base (#E9E0D4) with fine organic grain
 *  - Burgundy ink splatter along the left margin
 *  - Charcoal ink splatter along the right margin
 *  - Subtle faded decorative 3x3 digit grid behind the top-right READY badge
 */
class NewsprintBackgroundView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    private var grainShader: BitmapShader? = null
    private val basePaint = Paint().apply { color = Color.parseColor("#E9E0D4") }
    private val grainPaint = Paint()
    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#18231E1D")
        strokeWidth = 1.2f
        style = Paint.Style.STROKE
    }
    private val watermarkTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#4A6E6257")
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.SERIF, Typeface.BOLD)
    }
    private val leftSplatterPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#D84E181E")
    }
    private val rightSplatterPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#D01F1B1A")
    }
    private val specklePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#16231E1D")
    }
    private val paperSpecklePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#35F5EEE4")
    }

    init {
        buildGrainTile()
    }

    private fun buildGrainTile() {
        val size = 180
        val bmp = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val c = Canvas(bmp)
        val rng = Random(1337)
        val p = Paint()
        c.drawColor(Color.parseColor("#E9E0D4"))

        // Organic paper fiber flecks
        for (i in 0 until 2600) {
            val x = rng.nextFloat() * size
            val y = rng.nextFloat() * size
            val dark = rng.nextBoolean()
            val alpha = rng.nextInt(8, 28)
            p.color = if (dark) {
                Color.argb(alpha, 55, 42, 32)
            } else {
                Color.argb(alpha + 10, 250, 244, 234)
            }
            val r = rng.nextFloat() * 1.4f + 0.4f
            c.drawCircle(x, y, r, p)
        }

        // Subtle horizontal & vertical paper fibers
        p.strokeWidth = 0.8f
        for (i in 0 until 45) {
            val x = rng.nextFloat() * size
            val y = rng.nextFloat() * size
            val len = rng.nextFloat() * 18f + 6f
            p.color = Color.argb(rng.nextInt(10, 24), 70, 55, 40)
            c.drawLine(x, y, x + len, y + (rng.nextFloat() - 0.5f) * 3f, p)
        }

        grainShader = BitmapShader(bmp, Shader.TileMode.REPEAT, Shader.TileMode.REPEAT)
        grainPaint.shader = grainShader
    }

    override fun onDraw(canvas: Canvas) {
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return

        // Base tiled grain
        canvas.drawRect(0f, 0f, w, h, basePaint)
        canvas.drawRect(0f, 0f, w, h, grainPaint)

        // Subtle fold crease lines
        canvas.drawLine(w * 0.08f, 0f, w * 0.085f, h, linePaint)
        canvas.drawLine(w * 0.94f, 0f, w * 0.935f, h, linePaint)

        // Decorative faded 3x3 mini-grid watermark behind READY badge (top-right)
        drawWatermarkGrid(canvas, w, h)

        // Edge distress ink splatters (deterministic seed so no flicker!)
        val rng = Random(2026)

        // Left burgundy ink streak & splatter
        val leftPath = Path().apply {
            moveTo(0f, h * 0.14f)
            val steps = 28
            for (i in 0..steps) {
                val t = i.toFloat() / steps
                val y = h * (0.14f + t * 0.58f)
                val edge = w * (0.012f + 0.032f * Math.sin(t * Math.PI).toFloat()) +
                    rng.nextFloat() * w * 0.028f
                lineTo(edge, y)
            }
            lineTo(0f, h * 0.72f)
            close()
        }
        canvas.drawPath(leftPath, leftSplatterPaint)
        for (i in 0 until 90) {
            val y = h * (0.13f + rng.nextFloat() * 0.62f)
            val x = rng.nextFloat() * w * 0.09f
            val r = rng.nextFloat() * 5.2f + 0.8f
            leftSplatterPaint.alpha = rng.nextInt(70, 220)
            canvas.drawCircle(x, y, r, leftSplatterPaint)
        }
        leftSplatterPaint.alpha = 216

        // Right charcoal ink streak & splatter
        val rightPath = Path().apply {
            moveTo(w, h * 0.30f)
            val steps = 26
            for (i in 0..steps) {
                val t = i.toFloat() / steps
                val y = h * (0.30f + t * 0.52f)
                val edge = w - (w * (0.010f + 0.028f * Math.sin(t * Math.PI).toFloat()) +
                    rng.nextFloat() * w * 0.026f)
                lineTo(edge, y)
            }
            lineTo(w, h * 0.82f)
            close()
        }
        canvas.drawPath(rightPath, rightSplatterPaint)
        for (i in 0 until 85) {
            val y = h * (0.28f + rng.nextFloat() * 0.58f)
            val x = w - rng.nextFloat() * w * 0.085f
            val r = rng.nextFloat() * 4.8f + 0.8f
            rightSplatterPaint.alpha = rng.nextInt(60, 210)
            canvas.drawCircle(x, y, r, rightSplatterPaint)
        }
        rightSplatterPaint.alpha = 208

        // Light distressed holes punched inside edge splatters
        for (i in 0 until 70) {
            canvas.drawCircle(rng.nextFloat() * w * 0.055f, h * (0.18f + rng.nextFloat() * 0.50f), rng.nextFloat() * 2.5f + 0.6f, paperSpecklePaint)
            canvas.drawCircle(w - rng.nextFloat() * w * 0.05f, h * (0.34f + rng.nextFloat() * 0.45f), rng.nextFloat() * 2.2f + 0.6f, paperSpecklePaint)
        }

        // Subtle vintage ink dust across page
        for (i in 0 until 60) {
            canvas.drawCircle(rng.nextFloat() * w, rng.nextFloat() * h, rng.nextFloat() * 1.8f + 0.4f, specklePaint)
        }
    }

    private fun drawWatermarkGrid(canvas: Canvas, w: Float, h: Float) {
        val density = resources.displayMetrics.density
        val cell = 24f * density
        val gridW = cell * 3f
        val startX = w - gridW - 22f * density
        val startY = 82f * density

        val gridLine = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#2A6E6257")
            strokeWidth = 1.1f * density
        }

        for (i in 0..3) {
            val p = i * cell
            canvas.drawLine(startX + p, startY, startX + p, startY + gridW, gridLine)
            canvas.drawLine(startX, startY + p, startX + gridW, startY + p, gridLine)
        }

        val digits = arrayOf("7", "3", "9", "5", "1", "6", "8", "4", "2")
        watermarkTextPaint.textSize = 14f * density
        val fm = watermarkTextPaint.fontMetrics
        val baselineOffset = -(fm.ascent + fm.descent) / 2f
        for (i in digits.indices) {
            val r = i / 3
            val c = i % 3
            val cx = startX + (c + 0.5f) * cell
            val cy = startY + (r + 0.5f) * cell + baselineOffset
            canvas.drawText(digits[i], cx, cy, watermarkTextPaint)
        }
    }
}
