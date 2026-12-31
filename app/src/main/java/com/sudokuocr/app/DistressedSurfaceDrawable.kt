package com.sudokuocr.app

import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorFilter
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.drawable.Drawable
import kotlin.random.Random

/**
 * Classy matte vintage ink button surface:
 *  - Subtle top-to-bottom tone depth (no cheap polka-dot circles)
 *  - Ultra-fine micro-grain texture
 *  - Crisp subtle inner bevel border
 */
class DistressedSurfaceDrawable(
    private val fillColor: Int,
    private val cornerRadiusPx: Float,
    private val seed: Int,
    private val borderColor: Int = Color.TRANSPARENT,
    private val borderWidthPx: Float = 0f
) : Drawable() {

    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val innerHighlightPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.2f
        color = Color.argb(30, 255, 248, 238)
    }
    private val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = borderColor
        style = Paint.Style.STROKE
        strokeWidth = borderWidthPx
    }
    private val microGrainPaint = Paint().apply {
        color = Color.argb(12, 245, 236, 224)
    }
    private val rect = RectF()
    private val grainPoints: FloatArray

    init {
        val rng = Random(seed)
        val count = 160
        grainPoints = FloatArray(count * 2)
        for (i in 0 until count) {
            grainPoints[i * 2] = rng.nextFloat()
            grainPoints[i * 2 + 1] = rng.nextFloat()
        }
    }

    override fun onBoundsChange(bounds: Rect) {
        super.onBoundsChange(bounds)
        val h = bounds.height().toFloat().coerceAtLeast(1f)
        val lighter = shiftBrightness(fillColor, 1.12f)
        val darker = shiftBrightness(fillColor, 0.86f)
        fillPaint.shader = LinearGradient(
            0f, bounds.top.toFloat(),
            0f, bounds.top + h,
            lighter, darker,
            Shader.TileMode.CLAMP
        )
    }

    override fun draw(canvas: Canvas) {
        val b = bounds
        val inset = borderWidthPx / 2f
        rect.set(b.left + inset, b.top + inset, b.right - inset, b.bottom - inset)
        canvas.drawRoundRect(rect, cornerRadiusPx, cornerRadiusPx, fillPaint)

        // Subtle matte micro-grain (1px pixels — not visible dots)
        val w = rect.width()
        val h = rect.height()
        for (i in grainPoints.indices step 2) {
            val x = rect.left + grainPoints[i] * w
            val y = rect.top + grainPoints[i + 1] * h
            canvas.drawPoint(x, y, microGrainPaint)
        }

        // Crisp subtle top/inner highlight for tactile depth
        val hiInset = inset + 1.2f
        rect.set(b.left + hiInset, b.top + hiInset, b.right - hiInset, b.bottom - hiInset)
        canvas.drawRoundRect(rect, (cornerRadiusPx - 1f).coerceAtLeast(0f), (cornerRadiusPx - 1f).coerceAtLeast(0f), innerHighlightPaint)

        if (borderWidthPx > 0f && borderColor != Color.TRANSPARENT) {
            rect.set(b.left + inset, b.top + inset, b.right - inset, b.bottom - inset)
            canvas.drawRoundRect(rect, cornerRadiusPx, cornerRadiusPx, borderPaint)
        }
    }

    private fun shiftBrightness(color: Int, factor: Float): Int {
        val a = Color.alpha(color)
        val r = (Color.red(color) * factor).toInt().coerceIn(0, 255)
        val g = (Color.green(color) * factor).toInt().coerceIn(0, 255)
        val b = (Color.blue(color) * factor).toInt().coerceIn(0, 255)
        return Color.argb(a, r, g, b)
    }

    override fun setAlpha(alpha: Int) {
        fillPaint.alpha = alpha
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
