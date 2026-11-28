package com.jamuna.liveness.ui
import android.graphics.RectF

/**
 * Lightweight face-position checker using CameraX face detection proxy.
 * Uses the image center luminance pattern as a heuristic when ML Kit is not available.
 *
 * For production: integrate ML Kit Face Detection (`com.google.mlkit:face-detection`)
 * and replace the heuristic with proper landmarks.
 */
internal object FaceGuideChecker {

    enum class Guidance {
        OK,
        NO_FACE,
        TOO_FAR,
        TOO_CLOSE,
        FACE_NOT_STRAIGHT,
    }

    data class FaceBox(
        val centerX: Float, // 0..1 normalized
        val centerY: Float,
        val width: Float,   // fraction of image width
        val height: Float,
    )

    fun check(faceBox: FaceBox?, ovalBounds: RectF, viewWidth: Int, viewHeight: Int): Guidance {
        if (faceBox == null) return Guidance.NO_FACE

        val ovalW = ovalBounds.width() / viewWidth
        val ovalH = ovalBounds.height() / viewHeight
        println("ovalH :: $ovalH")

        if (faceBox.width < ovalW * 0.35f) return Guidance.TOO_FAR
        // Allow face to nearly fill the larger oval before asking to step back
        if (faceBox.width > ovalW * 1.55f) return Guidance.TOO_CLOSE

        val aspect = faceBox.height / (faceBox.width + 0.001f)
        if (aspect !in 0.85f..2.0f) return Guidance.FACE_NOT_STRAIGHT

        return Guidance.OK
    }

    fun guidanceMessage(g: Guidance): String? = when (g) {
        Guidance.OK -> null
        Guidance.NO_FACE -> "No face detected. Position your face inside the circle"
        Guidance.TOO_FAR -> "You're too far — move a little closer"
        Guidance.TOO_CLOSE -> "You're too close — move back a little"
        Guidance.FACE_NOT_STRAIGHT -> "Please look straight at the camera"
    }
}