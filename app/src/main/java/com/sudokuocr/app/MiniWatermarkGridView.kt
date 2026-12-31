package com.sudokuocr.app

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View
import androidx.core.content.res.ResourcesCompat

/**
 * Clean decorative 3x3 miniature grid watermark anchored strictly inside the header
 * (below "REPEAT." and behind the "READY" pill) — zero bleed into status bar or board.
 */
class MiniWatermarkGridView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#2A5E5247")
        strokeWidth = 1.5f
    }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#425E5247")
        textAlign = Paint.Align.CENTER
        typeface = runCatching { ResourcesCompat.getFont(context, R.font.zilla_slab_bold) }
            .getOrNull() ?: Typeface.create(Typeface.SERIF, Typeface.BOLD)
    }
    private val digits = arrayOf("7", "3", "9", "5", "1", "6", "8", "4", "2")

    override fun onDraw(canvas: Canvas) {
        val w = width.toFloat()
        val h = height.toFloat()
        val size = minOf(w, h)
        val cell = size / 3f
        val ox = (w - size) / 2f
        val oy = (h - size) / 2f

        for (i in 0..3) {
            val p = i * cell
            canvas.drawLine(ox + p, oy, ox + p, oy + size, linePaint)
            canvas.drawLine(ox, oy + p, ox + size, oy + p, linePaint)
        }

        textPaint.textSize = cell * 0.62f
        val fm = textPaint.fontMetrics
        val baseOff = -(fm.ascent + fm.descent) / 2f
        for (i in digits.indices) {
            val r = i / 3
            val c = i % 3
            canvas.drawText(
                digits[i],
                ox + (c + 0.5f) * cell,
                oy + (r + 0.5f) * cell + baseOff,
                textPaint
            )
        }
    }
}
