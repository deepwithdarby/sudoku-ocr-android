package com.sudokuocr.app

import android.annotation.SuppressLint
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.view.animation.DecelerateInterpolator
import android.view.animation.OvershootInterpolator

/**
 * Adds a tactile physical press-bounce + haptic click feel to any View.
 */
object TactileTouch {

    private val pressInterpolator = DecelerateInterpolator()
    private val releaseInterpolator = OvershootInterpolator(2.4f)

    @SuppressLint("ClickableViewAccessibility")
    fun attach(view: View, scaleDown: Float = 0.94f, dipDp: Float = 2f) {
        val dipPx = dipDp * view.resources.displayMetrics.density
        view.setOnTouchListener { v, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    v.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
                    v.animate()
                        .scaleX(scaleDown)
                        .scaleY(scaleDown)
                        .translationY(dipPx)
                        .alpha(0.92f)
                        .setDuration(75)
                        .setInterpolator(pressInterpolator)
                        .start()
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    v.animate()
                        .scaleX(1f)
                        .scaleY(1f)
                        .translationY(0f)
                        .alpha(1f)
                        .setDuration(190)
                        .setInterpolator(releaseInterpolator)
                        .start()
                }
            }
            false // allow normal click listener to fire
        }
    }
}
