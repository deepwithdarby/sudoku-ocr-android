package com.sudokuocr.app

import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorFilter
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.RectF
import android.graphics.drawable.Drawable
import kotlin.random.Random

/**
 * Lightweight distressed rounded button background with subtle cream ink speckles
 * (matches the vintage rubber-stamp look of the burgundy & charcoal buttons).
 */
class DistressedSurfaceDrawable(
    private val fillColor: Int,
    private val cornerRadiusPx: Float,
    private val seed: Int,
    private val speckleColor: Int = Color.argb(46, 243, 236, 226),
    private val borderColor: Int = Color.TRANSPARENT,
    private val borderWidthPx: Float = 0f
) : Drawable() {

    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = fillColor }
    private val specklePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = speckleColor }
    private val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = borderColor
        style = Paint.Style.STROKE
        strokeWidth = borderWidthPx
    }
    private val rect = RectF()
    private val speckles: FloatArray

    init {
        val rng = Random(seed)
        val count = 110
        speckles = FloatArray(count * 3)
        for (i in 0 until count) {
            speckles[i * 3] = rng.nextFloat()      // normalized x
            speckles[i * 3 + 1] = rng.nextFloat()  // normalized y
            speckles[i * 3 + 2] = rng.nextFloat() * 1.9f + 0.5f // radius px factor
        }
    }

    override fun draw(canvas: Canvas) {
        val b = bounds
        val inset = borderWidthPx / 2f
        rect.set(b.left + inset, b.top + inset, b.right - inset, b.bottom - inset)
        canvas.drawRoundRect(rect, cornerRadiusPx, cornerRadiusPx, fillPaint)

        canvas.save()
        val w = rect.width()
        val h = rect.height()
        for (i in speckles.indices step 3) {
            val sx = rect.left + speckles[i] * w
            val sy = rect.top + speckles[i + 1] * h
            val r = speckles[i + 2]
            canvas.drawCircle(sx, sy, r, specklePaint)
        }
        canvas.restore()

        if (borderWidthPx > 0f && borderColor != Color.TRANSPARENT) {
            canvas.drawRoundRect(rect, cornerRadiusPx, cornerRadiusPx, borderPaint)
        }
    }

    override fun setAlpha(alpha: Int) {
        fillPaint.alpha = alpha
        specklePaint.alpha = (alpha * 0.2f).toInt()
        borderPaint.alpha = alpha
        invalidateSelf()
    }

    override fun setColorFilter(colorFilter: ColorFilter?) {
        fillPaint.colorFilter = colorFilter
        invalidateSelf()
    }

    @Deprecated("Deprecated in Java")
    override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
}
