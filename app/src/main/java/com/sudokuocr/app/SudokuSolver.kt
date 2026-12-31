package com.sudokuocr.app

/**
 * Exact port of backend/solver.py:
 * Backtracking + MRV (Minimum Remaining Values) heuristic + conflict validation.
 */
object SudokuSolver {

    data class SolveResult(
        val solved: Boolean,
        val board: IntArray,
        val conflicts: List<Pair<Int, Int>>,
        val error: String? = null
    )

    fun isValid(board: IntArray, idx: Int, value: Int): Boolean {
        val row = idx / 9
        val col = idx % 9
        for (c in 0 until 9) {
            if (c != col && board[row * 9 + c] == value) return false
        }
        for (r in 0 until 9) {
            if (r != row && board[r * 9 + col] == value) return false
        }
        val br = (row / 3) * 3
        val bc = (col / 3) * 3
        for (dr in 0 until 3) {
            for (dc in 0 until 3) {
                val ni = (br + dr) * 9 + (bc + dc)
                if (ni != idx && board[ni] == value) return false
            }
        }
        return true
    }

    fun candidates(board: IntArray, idx: Int): List<Int> {
        if (board[idx] != 0) return emptyList()
        val list = ArrayList<Int>(9)
        for (n in 1..9) {
            if (isValid(board, idx, n)) list.add(n)
        }
        return list
    }

    private fun pickCell(board: IntArray): Pair<Int, List<Int>> {
        var bestIdx = -1
        var bestCands: List<Int> = emptyList()
        var bestN = 10
        for (i in 0 until 81) {
            if (board[i] == 0) {
                val cands = candidates(board, i)
                if (cands.isEmpty()) return i to emptyList()
                if (cands.size < bestN) {
                    bestN = cands.size
                    bestIdx = i
                    bestCands = cands
                    if (bestN == 1) break
                }
            }
        }
        return bestIdx to bestCands
    }

    fun backtrack(board: IntArray): Boolean {
        val (idx, cands) = pickCell(board)
        if (idx == -1) return true
        for (n in cands) {
            board[idx] = n
            if (backtrack(board)) return true
            board[idx] = 0
        }
        return false
    }

    fun findConflicts(board: IntArray): List<Pair<Int, Int>> {
        val seen = HashSet<Int>()
        val conflicts = ArrayList<Pair<Int, Int>>()
        for (i in 0 until 81) {
            val v = board[i]
            if (v == 0) continue
            val row = i / 9
            val col = i % 9
            val br = (row / 3) * 3
            val bc = (col / 3) * 3

            for (c in 0 until 9) {
                val ni = row * 9 + c
                if (ni != i && board[ni] == v) addConflict(i, ni, seen, conflicts)
            }
            for (r in 0 until 9) {
                val ni = r * 9 + col
                if (ni != i && board[ni] == v) addConflict(i, ni, seen, conflicts)
            }
            for (dr in 0 until 3) {
                for (dc in 0 until 3) {
                    val ni = (br + dr) * 9 + (bc + dc)
                    if (ni != i && board[ni] == v) addConflict(i, ni, seen, conflicts)
                }
            }
        }
        return conflicts
    }

    private fun addConflict(
        a: Int,
        b: Int,
        seen: HashSet<Int>,
        out: MutableList<Pair<Int, Int>>
    ) {
        val lo = minOf(a, b)
        val hi = maxOf(a, b)
        val key = lo * 81 + hi
        if (seen.add(key)) out.add(lo to hi)
    }

    fun conflictCellSet(board: IntArray): Set<Int> {
        val set = HashSet<Int>()
        for ((a, b) in findConflicts(board)) {
            set.add(a)
            set.add(b)
        }
        return set
    }

    fun isConsistent(board: IntArray): Boolean = findConflicts(board).isEmpty()

    fun solve(flatBoard: IntArray): SolveResult {
        val conflicts = findConflicts(flatBoard)
        if (conflicts.isNotEmpty()) {
            return SolveResult(
                solved = false,
                board = flatBoard.copyOf(),
                conflicts = conflicts,
                error = "Conflicting digits detected — see highlighted cells."
            )
        }
        val copy = flatBoard.copyOf()
        val ok = backtrack(copy)
        return SolveResult(
            solved = ok,
            board = if (ok) copy else flatBoard.copyOf(),
            conflicts = emptyList(),
            error = if (ok) null else "No valid solution exists. Check given digits."
        )
    }
}
