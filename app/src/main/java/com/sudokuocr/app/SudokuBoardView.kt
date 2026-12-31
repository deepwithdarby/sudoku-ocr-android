package com.sudokuocr.app

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import kotlin.math.min

/**
 * Interactive 9×9 Sudoku board view styled with the Telegraph Edition dark palette.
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

    var onCellSelected: ((Int) -> Unit)? = null

    private val bgPaint = Paint().apply {
        color = Color.parseColor("#0D1117")
    }
    private val cellSelectedPaint = Paint().apply {
        color = Color.parseColor("#33388BFD")
    }
    private val peerHighlightPaint = Paint().apply {
        color = Color.parseColor("#18388BFD")
    }
    private val sameDigitPaint = Paint().apply {
        color = Color.parseColor("#223FB950")
    }
    private val conflictBgPaint = Paint().apply {
        color = Color.parseColor("#33F85149")
    }
    private val thinLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#33FFFFFF")
        strokeWidth = 2f
    }
    private val thickLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#99FFFFFF")
        strokeWidth = 5f
    }
    private val givenTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#E6EDF3")
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
    }
    private val solvedTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#3FB950")
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
    }
    private val userTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#388BFD")
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
    }
    private val conflictTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#F85149")
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
    }

    private var boardSizePx = 0f
    private var startX = 0f
    private var startY = 0f
    private var cellSize = 0f

    fun setState(
        board: IntArray,
        givenMask: BooleanArray,
        solvedMask: BooleanArray,
        conflicts: Set<Int>
    ) {
        this.board = board.copyOf()
        this.givenMask = givenMask.copyOf()
        this.solvedMask = solvedMask.copyOf()
        this.conflictCells = conflicts
        invalidate()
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
        val pad = 4f
        boardSizePx = min(width, height).toFloat() - pad * 2f
        cellSize = boardSizePx / 9f
        startX = (width - boardSizePx) / 2f
        startY = (height - boardSizePx) / 2f

        canvas.drawRect(startX, startY, startX + boardSizePx, startY + boardSizePx, bgPaint)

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

        // Draw digits
        val textSize = cellSize * 0.56f
        givenTextPaint.textSize = textSize
        solvedTextPaint.textSize = textSize
        userTextPaint.textSize = textSize
        conflictTextPaint.textSize = textSize
        val fm = givenTextPaint.fontMetrics
        val baselineOffset = -(fm.ascent + fm.descent) / 2f

        for (i in 0 until 81) {
            val v = board[i]
            if (v == 0) continue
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
            canvas.drawText(v.toString(), cx, cy, paint)
        }

        // Draw grid lines
        for (i in 0..9) {
            val p = if (i % 3 == 0) thickLinePaint else thinLinePaint
            val x = startX + i * cellSize
            val y = startY + i * cellSize
            canvas.drawLine(x, startY, x, startY + boardSizePx, p)
            canvas.drawLine(startX, y, startX + boardSizePx, y, p)
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (event.action == MotionEvent.ACTION_DOWN) {
            val col = ((event.x - startX) / cellSize).toInt()
            val row = ((event.y - startY) / cellSize).toInt()
            if (row in 0..8 && col in 0..8) {
                selectedIndex = row * 9 + col
                invalidate()
                onCellSelected?.invoke(selectedIndex)
                performClick()
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    override fun performClick(): Boolean {
        return super.performClick()
    }
}
