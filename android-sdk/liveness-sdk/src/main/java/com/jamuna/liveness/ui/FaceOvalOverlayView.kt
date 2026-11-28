package com.jamuna.liveness.ui

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.View
import androidx.core.graphics.toColorInt

/**
 * Custom overlay that draws a translucent dark mask with a clear CIRCULAR cutout.
 * The circle sizes flexibly to the device so a full face (forehead → chin) fits
 * without digital zoom cropping from the camera preview.
 */
class FaceOvalOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0,
) : View(context, attrs, defStyleAttr) {

    private val maskPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = "#B30F1419".toColorInt()
        style = Paint.Style.FILL
    }

    /**
     * ARGB color of the translucent mask covering everything outside the
     * circular cutout. Defaults to the SDK's built-in color; settable so a
     * host app can parametrize it (e.g. via LivenessRequest.maskColor).
     */
    var maskColor: Int
        get() = maskPaint.color
        set(value) {
            maskPaint.color = value
            invalidate()
        }

    private val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = "#5514B8A6".toColorInt()
        style = Paint.Style.STROKE
        strokeWidth = 3f * resources.displayMetrics.density
    }

    private val activeBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = "#FF14B8A6".toColorInt()
        style = Paint.Style.STROKE
        strokeWidth = 3.5f * resources.displayMetrics.density
    }

    private val warningBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = "#FFF59E0B".toColorInt()
        style = Paint.Style.STROKE
        strokeWidth = 3.5f * resources.displayMetrics.density
    }

    private val progressTrackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = "#33FFFFFF".toColorInt() // faint white track, always visible as a baseline
        style = Paint.Style.STROKE
        strokeWidth = 5f * resources.displayMetrics.density
    }

    private val progressGlowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        // Soft, wider halo behind the main arc — draws the eye to the moving
        // edge much more strongly than a flat stroke alone.
        color = "#5500E5FF".toColorInt()
        style = Paint.Style.STROKE
        strokeWidth = 11f * resources.displayMetrics.density
        strokeCap = Paint.Cap.ROUND
    }

    private val progressPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        // Bright, highly saturated cyan — distinct from activeBorderPaint's teal
        // and warningBorderPaint's amber, and punchy enough to read clearly as
        // "actively running" rather than blending into the border underneath it.
        color = "#FFF59E0B".toColorInt()
        style = Paint.Style.STROKE
        strokeWidth = 5.5f * resources.displayMetrics.density
        strokeCap = Paint.Cap.ROUND
    }

    /**
     * 0f..1f — how much of the circular progress ring is filled, drawn as an arc
     * starting from the top and sweeping clockwise. Only rendered when
     * [progressVisible] is true.
     */
    var progress: Float = 0f
        set(value) {
            field = value.coerceIn(0f, 1f)
            invalidate()
        }

    /** Whether to draw the circular progress ring at all (e.g. only while streaming). */
    var progressVisible: Boolean = false
        set(value) {
            field = value
            invalidate()
        }

    enum class BorderState { IDLE, ACTIVE, WARNING }

    var borderState: BorderState = BorderState.IDLE
        set(value) {
            field = value
            invalidate()
        }

    // Bar heights are no longer relevant here: this view's own bounds are now
    // constrained to exactly the preview area (between topBar and panel), so the
    // circle only needs to center within its own width/height.

    // Kept as RectF (square bounding box) so FaceGuideChecker and any other caller
    // that reads width()/height()/centerX()/centerY() keeps working unchanged.
    private val ovalRect = RectF()
    private val maskPath = Path()
    private val ovalPath = Path()

    /** Bounding box of the circle — width == height, i.e. a perfect square. */
    val ovalBounds: RectF get() = RectF(ovalRect)

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        computeCircle(w, h)
    }

    private fun computeCircle(w: Int, h: Int) {
        // Single diameter value shared by both axes -> guaranteed circle, never an ellipse.
        var diameter = w * 0.86f
        if (diameter > h * 0.92f) {
            diameter = h * 0.92f
        }
        // Never exceed ~92% of width on narrow devices
        if (diameter > w * 0.92f) {
            diameter = w * 0.92f
        }

        val radius = diameter / 2f
        val cx = w / 2f
        val cy = h / 2f

        ovalRect.set(cx - radius, cy - radius, cx + radius, cy + radius)

        maskPath.reset()
        maskPath.addRect(0f, 0f, w.toFloat(), h.toFloat(), Path.Direction.CW)

        ovalPath.reset()
        // addCircle instead of addOval — this is the actual fix.
        ovalPath.addCircle(cx, cy, radius, Path.Direction.CCW)
        maskPath.addPath(ovalPath)
        maskPath.fillType = Path.FillType.EVEN_ODD
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        canvas.drawPath(maskPath, maskPaint)
        val bp = when (borderState) {
            BorderState.IDLE -> borderPaint
            BorderState.ACTIVE -> activeBorderPaint
            BorderState.WARNING -> warningBorderPaint
        }
        val radius = ovalRect.width() / 2f
        canvas.drawCircle(ovalRect.centerX(), ovalRect.centerY(), radius, bp)

        if (progressVisible) {
            // Faint track first (the full circle) so there's always a visible
            // baseline, then a soft glow, then the sharp bright arc on top —
            // the glow is what makes the moving edge really draw the eye.
            canvas.drawCircle(ovalRect.centerX(), ovalRect.centerY(), radius, progressTrackPaint)
            canvas.drawArc(ovalRect, -90f, 360f * progress, false, progressGlowPaint)
            canvas.drawArc(ovalRect, -90f, 360f * progress, false, progressPaint)
        }
    }
}

//1

//package com.jamuna.liveness.ui
//
//import android.content.Context
//import android.graphics.*
//import android.util.AttributeSet
//import android.view.View
//import androidx.core.graphics.toColorInt
//
///**
// * Custom overlay that draws a translucent dark mask with a clear oval cutout.
// * Oval sizes flexibly to the device so a full face (forehead → chin) fits
// * without digital zoom cropping from the camera preview.
// */
//class FaceOvalOverlayView @JvmOverloads constructor(
//    context: Context,
//    attrs: AttributeSet? = null,
//    defStyleAttr: Int = 0,
//) : View(context, attrs, defStyleAttr) {
//
//    private val maskPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
//        color = "#B30F1419".toColorInt()
//        style = Paint.Style.FILL
//    }
//
//    private val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
//        color = "#5514B8A6".toColorInt()
//        style = Paint.Style.STROKE
//        strokeWidth = 3f * resources.displayMetrics.density
//    }
//
//    private val activeBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
//        color = "#FF14B8A6".toColorInt()
//        style = Paint.Style.STROKE
//        strokeWidth = 3.5f * resources.displayMetrics.density
//    }
//
//    private val warningBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
//        color = "#FFF59E0B".toColorInt()
//        style = Paint.Style.STROKE
//        strokeWidth = 3.5f * resources.displayMetrics.density
//    }
//
//    enum class BorderState { IDLE, ACTIVE, WARNING }
//
//    var borderState: BorderState = BorderState.IDLE
//        set(value) {
//            field = value
//            invalidate()
//        }
//
//    /** Extra bottom inset (px) reserved for the action panel so the oval stays clear of it. */
//    var bottomReservePx: Float = 0f
//        set(value) {
//            field = value
//            if (width > 0 && height > 0) {
//                computeOval(width, height)
//                invalidate()
//            }
//        }
//
//    private val ovalRect = RectF()
//    private val maskPath = Path()
//    private val ovalPath = Path()
//
//    val ovalBounds: RectF get() = RectF(ovalRect)
//
//    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
//        super.onSizeChanged(w, h, oldw, oldh)
//        computeOval(w, h)
//    }
//
//    private fun computeOval(w: Int, h: Int) {
//        val density = resources.displayMetrics.density
//        val topSafe = 72f * density
//        val bottomSafe = maxOf(bottomReservePx, 120f * density)
//        val availH = (h - topSafe - bottomSafe).coerceAtLeast(h * 0.45f)
//
//        // Large portrait oval — prioritize fitting a full face on any phone size
//        var ovalW = w * 0.86f
//        var ovalH = ovalW * (4f / 3f) // taller than wide (face-shaped)
//        if (ovalH > availH * 0.92f) {
//            val scale = (availH * 0.92f) / ovalH
//            ovalW *= scale
//            ovalH *= scale
//        }
//        // Never exceed ~90% width on short devices
//        if (ovalW > w * 0.92f) {
//            val scale = (w * 0.92f) / ovalW
//            ovalW *= scale
//            ovalH *= scale
//        }
//
//        val cx = w / 2f
//        val cy = topSafe + availH * 0.48f
//
//        ovalRect.set(cx - ovalW / 2f, cy - ovalH / 2f, cx + ovalW / 2f, cy + ovalH / 2f)
//
//        maskPath.reset()
//        maskPath.addRect(0f, 0f, w.toFloat(), h.toFloat(), Path.Direction.CW)
//
//        ovalPath.reset()
//        ovalPath.addOval(ovalRect, Path.Direction.CCW)
//        maskPath.addPath(ovalPath)
//        maskPath.fillType = Path.FillType.EVEN_ODD
//    }
//
//    override fun onDraw(canvas: Canvas) {
//        super.onDraw(canvas)
//        canvas.drawPath(maskPath, maskPaint)
//        val bp = when (borderState) {
//            BorderState.IDLE -> borderPaint
//            BorderState.ACTIVE -> activeBorderPaint
//            BorderState.WARNING -> warningBorderPaint
//        }
//        canvas.drawOval(ovalRect, bp)
//    }
//}

//2

//package com.jamuna.liveness.ui
//
//import android.content.Context
//import android.graphics.*
//import android.util.AttributeSet
//import android.view.View
//import androidx.core.graphics.toColorInt
//
///**
// * Custom overlay that draws a translucent dark mask with a clear CIRCULAR cutout.
// * The circle sizes flexibly to the device so a full face (forehead → chin) fits
// * without digital zoom cropping from the camera preview.
// */
//class FaceOvalOverlayView @JvmOverloads constructor(
//    context: Context,
//    attrs: AttributeSet? = null,
//    defStyleAttr: Int = 0,
//) : View(context, attrs, defStyleAttr) {
//
//    private val maskPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
//        color = "#B30F1419".toColorInt()
//        style = Paint.Style.FILL
//    }
//
//    private val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
//        color = "#5514B8A6".toColorInt()
//        style = Paint.Style.STROKE
//        strokeWidth = 3f * resources.displayMetrics.density
//    }
//
//    private val activeBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
//        color = "#FF14B8A6".toColorInt()
//        style = Paint.Style.STROKE
//        strokeWidth = 3.5f * resources.displayMetrics.density
//    }
//
//    private val warningBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
//        color = "#FFF59E0B".toColorInt()
//        style = Paint.Style.STROKE
//        strokeWidth = 3.5f * resources.displayMetrics.density
//    }
//
//    enum class BorderState { IDLE, ACTIVE, WARNING }
//
//    var borderState: BorderState = BorderState.IDLE
//        set(value) {
//            field = value
//            invalidate()
//        }
//
//    /** Extra bottom inset (px) reserved for the action panel so the circle stays clear of it. */
//    var bottomReservePx: Float = 0f
//        set(value) {
//            field = value
//            if (width > 0 && height > 0) {
//                computeCircle(width, height)
//                invalidate()
//            }
//        }
//
//    // Kept as RectF (square bounding box) so FaceGuideChecker and any other caller
//    // that reads width()/height()/centerX()/centerY() keeps working unchanged.
//    private val ovalRect = RectF()
//    private val maskPath = Path()
//    private val ovalPath = Path()
//
//    /** Bounding box of the circle — width == height, i.e. a perfect square. */
//    val ovalBounds: RectF get() = RectF(ovalRect)
//
//    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
//        super.onSizeChanged(w, h, oldw, oldh)
//        computeCircle(w, h)
//    }
//
//    private fun computeCircle(w: Int, h: Int) {
//        val density = resources.displayMetrics.density
//        val topSafe = 72f * density
//        val bottomSafe = maxOf(bottomReservePx, 120f * density)
//        val availH = (h - topSafe - bottomSafe).coerceAtLeast(h * 0.45f)
//
//        // Single diameter value shared by both axes -> guaranteed circle, never an ellipse.
//        var diameter = w * 0.86f
//        if (diameter > availH * 0.92f) {
//            diameter = availH * 0.92f
//        }
//        // Never exceed ~92% of width on narrow devices
//        if (diameter > w * 0.92f) {
//            diameter = w * 0.92f
//        }
//
//        val radius = diameter / 2f
//        val cx = w / 2f
//        val cy = topSafe + availH * 0.48f
//
//        ovalRect.set(cx - radius, cy - radius, cx + radius, cy + radius)
//
//        maskPath.reset()
//        maskPath.addRect(0f, 0f, w.toFloat(), h.toFloat(), Path.Direction.CW)
//
//        ovalPath.reset()
//        // addCircle instead of addOval — this is the actual fix.
//        ovalPath.addCircle(cx, cy, radius, Path.Direction.CCW)
//        maskPath.addPath(ovalPath)
//        maskPath.fillType = Path.FillType.EVEN_ODD
//    }
//
//    override fun onDraw(canvas: Canvas) {
//        super.onDraw(canvas)
//        canvas.drawPath(maskPath, maskPaint)
//        val bp = when (borderState) {
//            BorderState.IDLE -> borderPaint
//            BorderState.ACTIVE -> activeBorderPaint
//            BorderState.WARNING -> warningBorderPaint
//        }
//        val radius = ovalRect.width() / 2f
//        canvas.drawCircle(ovalRect.centerX(), ovalRect.centerY(), radius, bp)
//    }
//}