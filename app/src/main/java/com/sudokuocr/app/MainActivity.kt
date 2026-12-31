package com.sudokuocr.app

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.LinearLayout
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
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
    private var stageBitmaps: LinkedHashMap<String, Bitmap> = LinkedHashMap()

    private val requestCameraPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) launchCamera()
        else setStatus("Camera permission denied. Use Gallery instead.", isError = true)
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

        initEngines()
        setupKeypad()
        setupListeners()
        refreshBoardUi()
    }

    private fun initEngines() {
        openCvReady = OpenCVLoader.initLocal()
        if (!openCvReady) {
            binding.statusBadge.text = "OPENCV ERR"
            binding.statusBadge.setTextColor(ContextCompat.getColor(this, R.color.red))
            setStatus("Failed to initialize OpenCV 4.10.", isError = true)
            return
        }

        lifecycleScope.launch(Dispatchers.IO) {
            val loaded = runCatching { DigitClassifier(applicationContext) }
            withContext(Dispatchers.Main) {
                loaded.onSuccess {
                    classifier = it
                    binding.statusBadge.text = "CNN READY"
                    binding.statusBadge.setTextColor(ContextCompat.getColor(this@MainActivity, R.color.green))
                }.onFailure { err ->
                    binding.statusBadge.text = "MODEL ERR"
                    binding.statusBadge.setTextColor(ContextCompat.getColor(this@MainActivity, R.color.red))
                    setStatus("Failed to load DigitCNN ONNX: ${err.message}", isError = true)
                }
            }
        }
    }

    private fun setupKeypad() {
        val row1 = listOf("1", "2", "3", "4", "5")
        val row2 = listOf("6", "7", "8", "9", "⌫")

        fun populate(container: LinearLayout, labels: List<String>) {
            container.removeAllViews()
            labels.forEachIndexed { idx, label ->
                val btn = Button(this).apply {
                    text = label
                    textSize = 16f
                    isAllCaps = false
                    setTextColor(
                        ContextCompat.getColor(
                            this@MainActivity,
                            if (label == "⌫") R.color.red else R.color.text_primary
                        )
                    )
                    background = ContextCompat.getDrawable(this@MainActivity, R.drawable.bg_btn_secondary)
                    gravity = Gravity.CENTER
                    setOnClickListener {
                        val value = if (label == "⌫") 0 else label.toInt()
                        enterDigit(value)
                    }
                }
                val lp = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 1f).apply {
                    if (idx > 0) marginStart = dp(4)
                    if (idx < labels.lastIndex) marginEnd = dp(4)
                }
                container.addView(btn, lp)
            }
        }

        populate(binding.keypadRow1, row1)
        populate(binding.keypadRow2, row2)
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

        binding.btnGallery.setOnClickListener {
            pickGallery.launch("image/*")
        }

        binding.btnSolve.setOnClickListener { solveCurrentBoard() }
        binding.btnHint.setOnClickListener { revealHint() }
        binding.btnUndo.setOnClickListener { undoLast() }
        binding.btnReset.setOnClickListener { resetToOcr() }
        binding.btnClear.setOnClickListener { clearBoard() }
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
            setStatus("OCR engine is still loading, please wait a moment.", isError = true)
            return
        }

        setBusy(true, "Running DigitCNN OCR pipeline (8-pass TTA)...")
        lifecycleScope.launch(Dispatchers.IO) {
            val result = runCatching {
                val bmp = decodeOrientedBitmap(uri)
                    ?: error("Could not decode the selected image.")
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
                    refreshBoardUi()
                    renderStagePreviews(ocr.stages)

                    val conflicts = SudokuSolver.findConflicts(board)
                    if (conflicts.isEmpty()) {
                        setStatus("Detected ${ocr.digitCount} digits in ${ocr.elapsedMs} ms · Tap Solve!")
                    } else {
                        setStatus(
                            "Detected ${ocr.digitCount} digits (${conflicts.size} conflict(s)) · Tap cell to fix.",
                            isError = true
                        )
                    }
                }.onFailure { err ->
                    setStatus("OCR failed: ${err.message}", isError = true)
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
        refreshBoardUi()

        val conflicts = SudokuSolver.findConflicts(board)
        if (conflicts.isEmpty()) {
            setStatus("Cell updated · Board is valid.")
        } else {
            setStatus("${conflicts.size} conflict(s) detected — highlighted in red.", isError = true)
        }
    }

    private fun solveCurrentBoard() {
        val res = SudokuSolver.solve(board)
        if (!res.solved) {
            setStatus(res.error ?: "Unable to solve.", isError = true)
            refreshBoardUi()
            return
        }
        pushUndo()
        for (i in 0 until 81) {
            if (board[i] == 0) {
                board[i] = res.board[i]
                solvedMask[i] = true
            }
        }
        refreshBoardUi()
        setStatus("Solved completely offline!")
    }

    private fun revealHint() {
        val res = SudokuSolver.solve(board)
        if (!res.solved) {
            setStatus(res.error ?: "Cannot generate hint for invalid board.", isError = true)
            return
        }
        val sel = binding.boardView.getSelectedIndex()
        val target = if (sel in 0..80 && board[sel] == 0) {
            sel
        } else {
            (0 until 81).firstOrNull { board[it] == 0 } ?: -1
        }
        if (target == -1) {
            setStatus("Board is already full!")
            return
        }
        pushUndo()
        board[target] = res.board[target]
        solvedMask[target] = true
        binding.boardView.setSelectedIndex(target)
        refreshBoardUi()
        setStatus("Revealed digit ${res.board[target]} at row ${target / 9 + 1}, col ${target % 9 + 1}.")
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
        setStatus("Undid last change.")
    }

    private fun resetToOcr() {
        if (ocrSnapshot.all { it == 0 }) {
            setStatus("No OCR scan to reset to.")
            return
        }
        pushUndo()
        board = ocrSnapshot.copyOf()
        givenMask = BooleanArray(81) { board[it] != 0 }
        solvedMask = BooleanArray(81)
        refreshBoardUi()
        setStatus("Reset board to last OCR scan.")
    }

    private fun clearBoard() {
        if (board.all { it == 0 }) return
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

    private fun renderStagePreviews(stages: LinkedHashMap<String, Bitmap>) {
        // Recycle previous bitmaps
        stageBitmaps.values.forEach { if (!it.isRecycled) it.recycle() }
        stageBitmaps = stages

        binding.stageTabs.removeAllViews()
        if (stages.isEmpty()) {
            binding.previewCard.visibility = View.GONE
            return
        }
        binding.previewCard.visibility = View.VISIBLE

        val keys = stages.keys.toList()
        val tabButtons = ArrayList<Button>()
        keys.forEachIndexed { idx, name ->
            val btn = Button(this).apply {
                text = name
                textSize = 12f
                isAllCaps = false
                setPadding(dp(12), dp(4), dp(12), dp(4))
                setOnClickListener {
                    binding.stageImage.setImageBitmap(stageBitmaps[name])
                    tabButtons.forEachIndexed { bIdx, b ->
                        val active = bIdx == idx
                        b.background = ContextCompat.getDrawable(
                            this@MainActivity,
                            if (active) R.drawable.bg_btn_primary else R.drawable.bg_btn_secondary
                        )
                        b.setTextColor(
                            ContextCompat.getColor(
                                this@MainActivity,
                                if (active) android.R.color.white else R.color.text_secondary
                            )
                        )
                    }
                }
            }
            val lp = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                dp(34)
            ).apply {
                if (idx > 0) marginStart = dp(6)
            }
            binding.stageTabs.addView(btn, lp)
            tabButtons.add(btn)
        }
        // Select first tab by default
        tabButtons.firstOrNull()?.performClick()
    }

    private fun setBusy(busy: Boolean, message: String? = null) {
        binding.progressBar.visibility = if (busy) View.VISIBLE else View.GONE
        binding.btnCamera.isEnabled = !busy
        binding.btnGallery.isEnabled = !busy
        binding.btnSolve.isEnabled = !busy
        if (message != null) setStatus(message)
    }

    private fun setStatus(msg: String, isError: Boolean = false) {
        binding.statusText.text = msg
        binding.statusText.setTextColor(
            ContextCompat.getColor(this, if (isError) R.color.red else R.color.text_secondary)
        )
    }

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()

    override fun onDestroy() {
        super.onDestroy()
        stageBitmaps.values.forEach { if (!it.isRecycled) it.recycle() }
        classifier?.close()
    }
}
