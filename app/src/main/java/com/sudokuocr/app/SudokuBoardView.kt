package com.sudokuocr.app

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.os.SystemClock
import android.util.AttributeSet
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.view.animation.DecelerateInterpolator
import android.view.animation.OvershootInterpolator
import androidx.core.content.res.ResourcesCompat
import kotlin.math.abs
import kotlin.math.min
import kotlin.math.sin

/**
 * Interactive vintage newsprint 9×9 Sudoku board with tactile animations:
 *  - Crisp #231E1D grid on transparent paper surface
 *  - Ink-stamp pop animation when placing digits
 *  - Diagonal cascade wave animation when solving
 *  - Micro-shake animation on conflicts
 *  - Smooth animated zoom (1.0x - 1.45x) + drag pan
 */
class SudokuBoardView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    private var board = IntArray(81)
    private var givenMask = BooleanArray(81)
    private var solvedMask = BooleanArray(81)
    private var conflictCells = emptySet<Int>()
    private var selectedIndex = -1

    // Per-cell ink stamp pop animation start time
    private val popStartMs = LongArray(81)
    private val popDelayMs = LongArray(81)
    private val popDurationMs = 240L
    private val popInterpolator = OvershootInterpolator(2.6f)

    // Shake animation offset
    private var shakeOffsetPx = 0f
    private var shakeAnimator: ValueAnimator? = null

    // Zoom & pan state
    private var zoomScale = 1.0f
    private var panX = 0f
    private var panY = 0f
    private var zoomAnimator: ValueAnimator? = null
    private var lastTouchX = 0f
    private var lastTouchY = 0f
    private var downTouchX = 0f
    private var downTouchY = 0f
    private var dragging = false

    var onCellSelected: ((Int) -> Unit)? = null

    private val cellSelectedPaint = Paint().apply {
        color = Color.parseColor("#324E181E")
    }
    private val cellSelectedStroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#4E181E")
        style = Paint.Style.STROKE
        strokeWidth = 4f
    }
    private val peerHighlightPaint = Paint().apply {
        color = Color.parseColor("#164E181E")
    }
    private val sameDigitPaint = Paint().apply {
        color = Color.parseColor("#24231E1D")
    }
    private val conflictBgPaint = Paint().apply {
        color = Color.parseColor("#3CB03030")
    }
    private val thinLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#CC231E1D")
        strokeWidth = 2.2f
    }
    private val thickLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#231E1D")
        strokeWidth = 6.2f
    }
    private val outerBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#231E1D")
        style = Paint.Style.STROKE
        strokeWidth = 7f
    }

    private val digitTypeface: Typeface =
        runCatching { ResourcesCompat.getFont(context, R.font.zilla_slab_bold) }
            .getOrNull() ?: Typeface.create(Typeface.SERIF, Typeface.BOLD)

    private val givenTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#1F1B1A")
        textAlign = Paint.Align.CENTER
        typeface = digitTypeface
    }
    private val solvedTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#4E181E")
        textAlign = Paint.Align.CENTER
        typeface = digitTypeface
    }
    private val userTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#263D5E")
        textAlign = Paint.Align.CENTER
        typeface = digitTypeface
    }
    private val conflictTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#9B1C22")
        textAlign = Paint.Align.CENTER
        typeface = digitTypeface
    }

    private var boardSizePx = 0f
    private var startX = 0f
    private var startY = 0f
    private var cellSize = 0f

    fun setState(
        board: IntArray,
        givenMask: BooleanArray,
        solvedMask: BooleanArray,
        conflicts: Set<Int>,
        popCell: Int = -1
    ) {
        this.board = board.copyOf()
        this.givenMask = givenMask.copyOf()
        this.solvedMask = solvedMask.copyOf()
        this.conflictCells = conflicts
        if (popCell in 0..80) {
            popStartMs[popCell] = SystemClock.uptimeMillis()
            popDelayMs[popCell] = 0L
        }
        invalidate()
    }

    /** Triggers a satisfying diagonal ink-stamp wave across newly solved cells. */
    fun animateSolveWave(indices: List<Int>) {
        val now = SystemClock.uptimeMillis()
        for (i in indices) {
            val diag = (i / 9) + (i % 9) // 0..16
            popStartMs[i] = now
            popDelayMs[i] = diag * 24L
        }
        invalidate()
    }

    /** Plays a tactile horizontal micro-shake for conflicts / invalid boards. */
    fun triggerShake() {
        performHapticFeedback(HapticFeedbackConstants.REJECT)
        shakeAnimator?.cancel()
        shakeAnimator = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = 320L
            interpolator = DecelerateInterpolator()
            addUpdateListener { anim ->
                val t = anim.animatedValue as Float
                val decay = 1f - t
                shakeOffsetPx = sin(t * Math.PI * 5).toFloat() * 14f * decay
                invalidate()
            }
            start()
        }
    }

    fun zoomIn() = setZoomTarget((zoomScale + 0.18f).coerceAtMost(1.48f))

    fun zoomOut() = setZoomTarget((zoomScale - 0.18f).coerceAtLeast(1.0f))

    private fun setZoomTarget(target: Float) {
        zoomAnimator?.cancel()
        val start = zoomScale
        val startPanX = panX
        val startPanY = panY
        zoomAnimator = ValueAnimator.ofFloat(0f, 1f).apply {
            duration = 200L
            interpolator = OvershootInterpolator(1.2f)
            addUpdateListener { anim ->
                val t = anim.animatedValue as Float
                zoomScale = start + (target - start) * t
                if (target <= 1.01f) {
                    panX = startPanX * (1f - t)
                    panY = startPanY * (1f - t)
                } else {
                    clampPan()
                }
                invalidate()
            }
            start()
        }
    }

    private fun clampPan() {
        val maxPan = ((zoomScale - 1f) * boardSizePx) / 2f
        panX = panX.coerceIn(-maxPan, maxPan)
        panY = panY.coerceIn(-maxPan, maxPan)
    }

    fun getSelectedIndex(): Int = selectedIndex

    fun setSelectedIndex(idx: Int) {
        selectedIndex = idx
        invalidate()
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val w = MeasureSpec.getSize(widthMeasureSpec)
        val size = if (w > 0) w else 900
        setMeasuredDimension(size, size)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val pad = 4f * resources.displayMetrics.density
        boardSizePx = min(width, height).toFloat() - pad * 2f
        cellSize = boardSizePx / 9f
        startX = (width - boardSizePx) / 2f
        startY = (height - boardSizePx) / 2f

        val now = SystemClock.uptimeMillis()
        var keepAnimating = false

        canvas.save()
        canvas.clipRect(startX - 2f, startY - 2f, startX + boardSizePx + 2f, startY + boardSizePx + 2f)
        canvas.translate(shakeOffsetPx + panX, panY)
        canvas.scale(zoomScale, zoomScale, width / 2f, height / 2f)

        val selRow = if (selectedIndex >= 0) selectedIndex / 9 else -1
        val selCol = if (selectedIndex >= 0) selectedIndex % 9 else -1
        val selBoxR = if (selRow >= 0) selRow / 3 else -1
        val selBoxC = if (selCol >= 0) selCol / 3 else -1
        val selVal = if (selectedIndex >= 0) board[selectedIndex] else 0

        for (i in 0 until 81) {
            val r = i / 9
            val c = i % 9
            val left = startX + c * cellSize
            val top = startY + r * cellSize
            val right = left + cellSize
            val bottom = top + cellSize

            val isConflict = i in conflictCells
            val isSelected = i == selectedIndex
            val isPeer = selectedIndex >= 0 && (
                r == selRow || c == selCol || (r / 3 == selBoxR && c / 3 == selBoxC)
            )
            val isSameDigit = selVal != 0 && board[i] == selVal && !isSelected

            when {
                isConflict -> canvas.drawRect(left, top, right, bottom, conflictBgPaint)
                isSelected -> canvas.drawRect(left, top, right, bottom, cellSelectedPaint)
                isSameDigit -> canvas.drawRect(left, top, right, bottom, sameDigitPaint)
                isPeer -> canvas.drawRect(left, top, right, bottom, peerHighlightPaint)
            }
        }

        // Grid lines
        for (i in 1..8) {
            val p = if (i % 3 == 0) thickLinePaint else thinLinePaint
            val x = startX + i * cellSize
            val y = startY + i * cellSize
            canvas.drawLine(x, startY, x, startY + boardSizePx, p)
            canvas.drawLine(startX, y, startX + boardSizePx, y, p)
        }
        canvas.drawRect(startX, startY, startX + boardSizePx, startY + boardSizePx, outerBorderPaint)

        // Selected cell crisp burgundy inner frame
        if (selectedIndex in 0..80) {
            val sr = selectedIndex / 9
            val sc = selectedIndex % 9
            val sl = startX + sc * cellSize + 2f
            val st = startY + sr * cellSize + 2f
            canvas.drawRect(sl, st, sl + cellSize - 4f, st + cellSize - 4f, cellSelectedStroke)
        }

        // Digits with ink-stamp pop animation
        val textSize = cellSize * 0.62f
        givenTextPaint.textSize = textSize
        solvedTextPaint.textSize = textSize
        userTextPaint.textSize = textSize
        conflictTextPaint.textSize = textSize
        val fm = givenTextPaint.fontMetrics
        val baselineOffset = -(fm.ascent + fm.descent) / 2f

        for (i in 0 until 81) {
            val v = board[i]
            if (v == 0) continue

            var scale = 1f
            var alpha = 255
            val started = popStartMs[i]
            if (started > 0L) {
                val elapsed = now - started - popDelayMs[i]
                if (elapsed < 0L) {
                    keepAnimating = true
                    continue // wait for cascade wave
                } else if (elapsed < popDurationMs) {
                    val t = elapsed.toFloat() / popDurationMs.toFloat()
                    val eased = popInterpolator.getInterpolation(t)
                    scale = 1.42f - 0.42f * eased
                    alpha = (t * 255f).toInt().coerceIn(40, 255)
                    keepAnimating = true
                } else {
                    popStartMs[i] = 0L
                }
            }

            val r = i / 9
            val c = i % 9
            val cx = startX + (c + 0.5f) * cellSize
            val cy = startY + (r + 0.5f) * cellSize + baselineOffset
            val paint = when {
                i in conflictCells -> conflictTextPaint
                solvedMask[i] -> solvedTextPaint
                givenMask[i] -> givenTextPaint
                else -> userTextPaint
            }
            val prevAlpha = paint.alpha
            paint.alpha = alpha
            if (scale != 1f) {
                canvas.save()
                canvas.scale(scale, scale, cx, startY + (r + 0.5f) * cellSize)
                canvas.drawText(v.toString(), cx, cy, paint)
                canvas.restore()
            } else {
                canvas.drawText(v.toString(), cx, cy, paint)
            }
            paint.alpha = prevAlpha
        }

        canvas.restore()

        if (keepAnimating) postInvalidateOnAnimation()
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downTouchX = event.x
                downTouchY = event.y
                lastTouchX = event.x
                lastTouchY = event.y
                dragging = false
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                if (zoomScale > 1.02f) {
                    val dx = event.x - lastTouchX
                    val dy = event.y - lastTouchY
                    if (!dragging && (abs(event.x - downTouchX) > 12f || abs(event.y - downTouchY) > 12f)) {
                        dragging = true
                        parent?.requestDisallowInterceptTouchEvent(true)
                    }
                    if (dragging) {
                        panX += dx
                        panY += dy
                        clampPan()
                        invalidate()
                    }
                }
                lastTouchX = event.x
                lastTouchY = event.y
                return true
            }
            MotionEvent.ACTION_UP -> {
                parent?.requestDisallowInterceptTouchEvent(false)
                if (!dragging) {
                    // Convert screen tap back through pan & zoom transform
                    val ux = (event.x - panX - width / 2f) / zoomScale + width / 2f
                    val uy = (event.y - panY - height / 2f) / zoomScale + height / 2f
                    val col = ((ux - startX) / cellSize).toInt()
                    val row = ((uy - startY) / cellSize).toInt()
                    if (row in 0..8 && col in 0..8) {
                        selectedIndex = row * 9 + col
                        performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                        invalidate()
                        onCellSelected?.invoke(selectedIndex)
                        performClick()
                    }
                }
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    override fun performClick(): Boolean = super.performClick()
}
