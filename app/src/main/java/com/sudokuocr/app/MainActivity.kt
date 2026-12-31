package com.sudokuocr.app

import android.Manifest
import android.animation.ObjectAnimator
import android.animation.ValueAnimator
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Typeface
import android.net.Uri
import android.os.Bundle
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.View
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.content.res.ResourcesCompat
import androidx.exifinterface.media.ExifInterface
import androidx.lifecycle.lifecycleScope
import com.sudokuocr.app.databinding.ActivityMainBinding
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.opencv.android.OpenCVLoader
import java.io.File
import java.util.ArrayDeque

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private var classifier: DigitClassifier? = null
    private var openCvReady = false

    private var board = IntArray(81)
    private var ocrSnapshot = IntArray(81)
    private var givenMask = BooleanArray(81)
    private var solvedMask = BooleanArray(81)
    private val undoStack = ArrayDeque<Triple<IntArray, BooleanArray, BooleanArray>>()

    private var cameraImageUri: Uri? = null
    private var badgePulse: ObjectAnimator? = null

    private val requestCameraPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) launchCamera()
        else setStatus("Camera permission denied. Use Gallery.", isError = true)
    }

    private val takePicture = registerForActivityResult(
        ActivityResultContracts.TakePicture()
    ) { success ->
        val uri = cameraImageUri
        if (success && uri != null) {
            processImageUri(uri)
        }
    }

    private val pickGallery = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri ->
        if (uri != null) processImageUri(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        applyVintageSurfaces()
        attachTactileFeel()
        initEngines()
        setupKeypad()
        setupListeners()
        refreshBoardUi()
    }

    private fun applyVintageSurfaces() {
        val burgundy = ContextCompat.getColor(this, R.color.burgundy)
        val radius = dp(8).toFloat()
        binding.btnCamera.background = DistressedSurfaceDrawable(burgundy, radius, seed = 101)
        binding.btnGallery.background = DistressedSurfaceDrawable(burgundy, radius, seed = 202)
        binding.btnSolve.background = DistressedSurfaceDrawable(burgundy, radius, seed = 303)
    }

    private fun attachTactileFeel() {
        TactileTouch.attach(binding.btnCamera, scaleDown = 0.95f)
        TactileTouch.attach(binding.btnGallery, scaleDown = 0.95f)
        TactileTouch.attach(binding.btnSolve, scaleDown = 0.95f)
        TactileTouch.attach(binding.btnHint, scaleDown = 0.94f)
        TactileTouch.attach(binding.btnUndo, scaleDown = 0.93f)
        TactileTouch.attach(binding.btnReset, scaleDown = 0.93f)
        TactileTouch.attach(binding.btnClear, scaleDown = 0.93f)
        TactileTouch.attach(binding.btnZoomIn, scaleDown = 0.88f, dipDp = 1f)
        TactileTouch.attach(binding.btnZoomOut, scaleDown = 0.88f, dipDp = 1f)
    }

    private fun initEngines() {
        openCvReady = OpenCVLoader.initLocal()
        if (!openCvReady) {
            binding.statusBadge.text = "ERROR"
            setStatus("Unable to initialize scanner engine.", isError = true)
            return
        }

        lifecycleScope.launch(Dispatchers.IO) {
            val loaded = runCatching { DigitClassifier(applicationContext) }
            withContext(Dispatchers.Main) {
                loaded.onSuccess {
                    classifier = it
                    binding.statusBadge.text = "READY"
                }.onFailure {
                    binding.statusBadge.text = "ERROR"
                    setStatus("Unable to load scanner model.", isError = true)
                }
            }
        }
    }

    private fun setupKeypad() {
        val row1 = listOf("1", "2", "3", "4", "5")
        val row2 = listOf("6", "7", "8", "9", "⌫")
        val charcoal = ContextCompat.getColor(this, R.color.ink)
        val cream = ContextCompat.getColor(this, R.color.cream_text)
        val radius = dp(8).toFloat()
        val font: Typeface = runCatching { ResourcesCompat.getFont(this, R.font.zilla_slab_bold) }
            .getOrNull() ?: Typeface.create(Typeface.SERIF, Typeface.BOLD)

        fun populate(container: LinearLayout, labels: List<String>, rowSeed: Int) {
            container.removeAllViews()
            labels.forEachIndexed { idx, label ->
                val key = FrameLayout(this).apply {
                    background = DistressedSurfaceDrawable(
                        fillColor = charcoal,
                        cornerRadiusPx = radius,
                        seed = rowSeed + idx * 17,
                        speckleColor = Color.argb(42, 243, 236, 226)
                    )
                    isClickable = true
                    isFocusable = true
                    if (label == "⌫") {
                        addView(
                            ImageView(this@MainActivity).apply {
                                setImageResource(R.drawable.ic_backspace)
                            },
                            FrameLayout.LayoutParams(dp(26), dp(26), Gravity.CENTER)
                        )
                    } else {
                        addView(
                            TextView(this@MainActivity).apply {
                                text = label
                                textSize = 23f
                                typeface = font
                                setTextColor(cream)
                                gravity = Gravity.CENTER
                                includeFontPadding = false
                            },
                            FrameLayout.LayoutParams(
                                FrameLayout.LayoutParams.WRAP_CONTENT,
                                FrameLayout.LayoutParams.WRAP_CONTENT,
                                Gravity.CENTER
                            )
                        )
                    }
                    setOnClickListener {
                        val value = if (label == "⌫") 0 else label.toInt()
                        enterDigit(value)
                    }
                }
                TactileTouch.attach(key, scaleDown = 0.91f, dipDp = 2.5f)
                val lp = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 1f).apply {
                    if (idx > 0) marginStart = dp(4)
                    if (idx < labels.lastIndex) marginEnd = dp(4)
                }
                container.addView(key, lp)
            }
        }

        populate(binding.keypadRow1, row1, 400)
        populate(binding.keypadRow2, row2, 500)
    }

    private fun setupListeners() {
        binding.btnCamera.setOnClickListener {
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                == PackageManager.PERMISSION_GRANTED
            ) {
                launchCamera()
            } else {
                requestCameraPermission.launch(Manifest.permission.CAMERA)
            }
        }

        binding.btnGallery.setOnClickListener { pickGallery.launch("image/*") }
        binding.btnSolve.setOnClickListener { solveCurrentBoard() }
        binding.btnHint.setOnClickListener { revealHint() }
        binding.btnUndo.setOnClickListener { undoLast() }
        binding.btnReset.setOnClickListener { resetToOcr() }
        binding.btnClear.setOnClickListener { clearBoard() }
        binding.btnZoomIn.setOnClickListener { binding.boardView.zoomIn() }
        binding.btnZoomOut.setOnClickListener { binding.boardView.zoomOut() }
    }

    private fun launchCamera() {
        val photoFile = File(cacheDir, "sudoku_capture.jpg")
        val uri = FileProvider.getUriForFile(this, "$packageName.fileprovider", photoFile)
        cameraImageUri = uri
        takePicture.launch(uri)
    }

    private fun processImageUri(uri: Uri) {
        val cnn = classifier
        if (!openCvReady || cnn == null) {
            setStatus("Preparing scanner, wait a moment.", isError = true)
            return
        }

        setBusy(true, "Scanning puzzle...")
        lifecycleScope.launch(Dispatchers.IO) {
            val result = runCatching {
                val bmp = decodeOrientedBitmap(uri)
                    ?: error("Could not read image.")
                try {
                    SudokuOcrPipeline.run(bmp, cnn)
                } finally {
                    bmp.recycle()
                }
            }

            withContext(Dispatchers.Main) {
                setBusy(false)
                result.onSuccess { ocr ->
                    pushUndo()
                    board = ocr.board.copyOf()
                    ocrSnapshot = ocr.board.copyOf()
                    givenMask = BooleanArray(81) { ocr.board[it] != 0 }
                    solvedMask = BooleanArray(81)
                    val filled = (0 until 81).filter { board[it] != 0 }
                    refreshBoardUi()
                    binding.boardView.animateSolveWave(filled)

                    val conflicts = SudokuSolver.findConflicts(board)
                    if (conflicts.isEmpty()) {
                        binding.root.performHapticFeedback(HapticFeedbackConstants.CONFIRM)
                        setStatus("Found ${ocr.digitCount} digits · Tap Solve.")
                    } else {
                        binding.boardView.triggerShake()
                        setStatus("Found ${ocr.digitCount} digits · Fix red cells.", isError = true)
                    }
                }.onFailure {
                    binding.boardView.triggerShake()
                    setStatus("No grid found. Try a clearer photo.", isError = true)
                }
            }
        }
    }

    private fun decodeOrientedBitmap(uri: Uri): Bitmap? {
        val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) }
        val maxDim = maxOf(opts.outWidth, opts.outHeight)
        var sample = 1
        while (maxDim / sample > 2200) sample *= 2

        val decodeOpts = BitmapFactory.Options().apply { inSampleSize = sample }
        val raw = contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, decodeOpts)
        } ?: return null

        val orientation = contentResolver.openInputStream(uri)?.use {
            ExifInterface(it).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL
            )
        } ?: ExifInterface.ORIENTATION_NORMAL

        val degrees = when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> 90f
            ExifInterface.ORIENTATION_ROTATE_180 -> 180f
            ExifInterface.ORIENTATION_ROTATE_270 -> 270f
            else -> 0f
        }
        if (degrees == 0f) return raw

        val matrix = Matrix().apply { postRotate(degrees) }
        val rotated = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, matrix, true)
        if (rotated !== raw) raw.recycle()
        return rotated
    }

    private fun enterDigit(value: Int) {
        val idx = binding.boardView.getSelectedIndex()
        if (idx !in 0..80) {
            setStatus("Tap any cell on the board first.")
            return
        }
        if (board[idx] == value) return
        pushUndo()
        board[idx] = value
        givenMask[idx] = false
        solvedMask[idx] = false

        val conflicts = SudokuSolver.conflictCellSet(board)
        binding.boardView.setState(board, givenMask, solvedMask, conflicts, popCell = if (value != 0) idx else -1)

        if (conflicts.isEmpty()) {
            setStatus(if (value == 0) "Cell cleared." else "Digit placed.")
        } else {
            if (idx in conflicts) binding.boardView.triggerShake()
            setStatus("Conflict detected — check red cells.", isError = true)
        }
    }

    private fun solveCurrentBoard() {
        val res = SudokuSolver.solve(board)
        if (!res.solved) {
            binding.boardView.triggerShake()
            setStatus(res.error ?: "Unable to solve.", isError = true)
            refreshBoardUi()
            return
        }
        pushUndo()
        val newlySolved = ArrayList<Int>()
        for (i in 0 until 81) {
            if (board[i] == 0) {
                board[i] = res.board[i]
                solvedMask[i] = true
                newlySolved.add(i)
            }
        }
        refreshBoardUi()
        if (newlySolved.isNotEmpty()) {
            binding.boardView.animateSolveWave(newlySolved)
            binding.root.performHapticFeedback(HapticFeedbackConstants.CONFIRM)
            setStatus("Puzzle solved!")
        } else {
            setStatus("Board is already solved.")
        }
    }

    private fun revealHint() {
        val res = SudokuSolver.solve(board)
        if (!res.solved) {
            binding.boardView.triggerShake()
            setStatus(res.error ?: "Fix conflicts for a hint.", isError = true)
            return
        }
        val sel = binding.boardView.getSelectedIndex()
        val target = if (sel in 0..80 && board[sel] == 0) {
            sel
        } else {
            (0 until 81).firstOrNull { board[it] == 0 } ?: -1
        }
        if (target == -1) {
            setStatus("Board is already complete!")
            return
        }
        pushUndo()
        board[target] = res.board[target]
        solvedMask[target] = true
        binding.boardView.setSelectedIndex(target)
        val conflicts = SudokuSolver.conflictCellSet(board)
        binding.boardView.setState(board, givenMask, solvedMask, conflicts, popCell = target)
        setStatus("Hint: ${res.board[target]} (R${target / 9 + 1} C${target % 9 + 1}).")
    }

    private fun undoLast() {
        if (undoStack.isEmpty()) {
            setStatus("Nothing to undo.")
            return
        }
        val prev = undoStack.pop()
        board = prev.first
        givenMask = prev.second
        solvedMask = prev.third
        refreshBoardUi()
        setStatus("Undid last move.")
    }

    private fun resetToOcr() {
        if (ocrSnapshot.all { it == 0 }) {
            setStatus("No scanned puzzle to reset.")
            return
        }
        pushUndo()
        board = ocrSnapshot.copyOf()
        givenMask = BooleanArray(81) { board[it] != 0 }
        solvedMask = BooleanArray(81)
        refreshBoardUi()
        binding.boardView.animateSolveWave((0 until 81).filter { board[it] != 0 })
        setStatus("Reset to last scan.")
    }

    private fun clearBoard() {
        if (board.all { it == 0 }) {
            setStatus("Board cleared.")
            return
        }
        pushUndo()
        board = IntArray(81)
        givenMask = BooleanArray(81)
        solvedMask = BooleanArray(81)
        refreshBoardUi()
        setStatus("Board cleared.")
    }

    private fun pushUndo() {
        if (undoStack.size >= 40) undoStack.removeLast()
        undoStack.push(Triple(board.copyOf(), givenMask.copyOf(), solvedMask.copyOf()))
    }

    private fun refreshBoardUi() {
        val conflicts = SudokuSolver.conflictCellSet(board)
        binding.boardView.setState(board, givenMask, solvedMask, conflicts)
    }

    private fun setBusy(busy: Boolean, message: String? = null) {
        binding.progressBar.visibility = if (busy) View.VISIBLE else View.GONE
        binding.statusIcon.visibility = if (busy) View.GONE else View.VISIBLE
        binding.btnCamera.isEnabled = !busy
        binding.btnGallery.isEnabled = !busy
        binding.btnSolve.isEnabled = !busy

        if (busy) {
            binding.statusBadge.text = "SCAN"
            badgePulse?.cancel()
            badgePulse = ObjectAnimator.ofFloat(binding.statusBadge, View.ALPHA, 1f, 0.45f).apply {
                duration = 550L
                repeatCount = ValueAnimator.INFINITE
                repeatMode = ValueAnimator.REVERSE
                start()
            }
        } else {
            badgePulse?.cancel()
            binding.statusBadge.alpha = 1f
            binding.statusBadge.text = "READY"
        }

        if (message != null) setStatus(message)
    }

    private fun setStatus(msg: String, isError: Boolean = false) {
        binding.statusText.text = msg
        binding.statusText.setTextColor(
            ContextCompat.getColor(this, if (isError) R.color.danger_red else R.color.ink)
        )
        binding.statusIcon.setImageResource(if (isError) R.drawable.ic_alert else R.drawable.ic_check)
        // Subtle pop on status update for responsive feel
        binding.statusText.animate().cancel()
        binding.statusText.alpha = 0.6f
        binding.statusText.animate().alpha(1f).setDuration(160L).start()
    }

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()

    override fun onDestroy() {
        super.onDestroy()
        badgePulse?.cancel()
        classifier?.close()
    }
}
